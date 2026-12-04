"""study.py: the plan-driven command for The Shape of Inquiry (shape-of-inquiry/v1).

Run from testbed/swarm/. Everything except `run --provider llm` is free.

    python -m netform.runner.study calibrate                         # condition selection (about 10 minutes)
    python -m netform.runner.study plan --phase main --blocks 10     # write the proposed plan
    python -m netform.runner.study fixtures                          # synthetic four-cell blocks, fake prices
    python -m netform.runner.study status --phase fixture            # every scheduled row, started or not
    python -m netform.runner.study report --phase fixture            # outcomes, contrasts, bounds
    python -m netform.runner.study export --phase fixture            # the four-panel block replay
    python -m netform.runner.study prompts                           # exact rendered prompts for every cell
    python -m netform.runner.study run --phase fixture --block 1 --cell cell-a --provider fake --budget 5 --ledger L

A paid run names a phase, a planned block and a cell. It cannot set delta, the true state, the
reading policy, the batch size or the model settings: those come from the calibration, the plan
and, for the main phase, the study freeze (runner/config.py). Each scheduled row has ONE designated
execution, in a fixed directory:

    <out>/soi/<phase>/block-NNN/<cell>/

Starting a row that already has an execution is refused; continuing it needs --resume. A failed
main community is resumed under the existing recovery policy or kept as a failure. It is never
replaced by a fresh one.

The paid path has not been run. `--provider llm` needs --confirm-paid, a budget, the project
ledger lock and, for the main phase, a valid study freeze, which does not exist.
"""
from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path

from ..engine.community import Community
from ..engine.world import World, canonical, sha256
from . import journal
from .cells import (AMENDED, CELLS, PHASES, STUDY_ID, CalibrationError, run_root, PlanError, build_plan, cell_protocol, plan_block,
                    plan_row, registry, validate_plan)
from .config import (ConfigMismatch, ExecutionMismatch, FreezeError, STUDY_FREEZE_PATH, bind_execution, build_config,
                     check_expected, check_study_freeze, load_expected, read_execution, variant_key, write_atomic,
                     write_expected)
from .run import (SYN_FAMILIES, ResumeMismatch, _test_crash_hook, make_agents, preflight, run_provider, write_run)
from .spend import PROJECT_CAP, PROJECT_LEDGER, LedgerIntegrityError, SpendGuard, UnresolvedLiability

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "study" / "plans"
RUNS = ROOT / "runs"
FIXTURES = ROOT / "study" / "fixtures"


class StudyError(Exception):
    pass


def plan_path(phase, blocks=None, plans_dir=PLANS):
    plans_dir = Path(plans_dir)
    if blocks is not None:
        return plans_dir / f"{phase}_B{blocks}.json"
    found = sorted(plans_dir.glob(f"{phase}_B*.json"))
    if len(found) != 1:
        raise StudyError(f"expected exactly one {phase} plan in {plans_dir}, found {len(found)}: name it with --plan")
    return found[0]


def load_plan(path, reg=None):
    try:
        return validate_plan(json.loads(Path(path).read_text(encoding="utf-8")), reg)
    except (OSError, json.JSONDecodeError) as e:
        raise StudyError(f"cannot read the plan at {path}: {e}") from None


def _root_phase(plan_or_phase):
    """A plan gives its protocol's run-folder root and its phase. A bare phase name means the original protocol."""
    if isinstance(plan_or_phase, dict):
        return run_root(plan_or_phase["study_id"]), plan_or_phase["phase"]
    return "soi", plan_or_phase


def phase_dir(out, plan_or_phase):
    root, phase = _root_phase(plan_or_phase)
    return Path(out) / root / phase


def row_dir(out, plan_or_phase, block_id, cell_id):
    return phase_dir(out, plan_or_phase) / f"block-{block_id:03d}" / cell_id


def expected_path(out, plan_or_phase):
    """Where the configuration every run of a phase must match is written down before any outcome exists."""
    return STUDY_FREEZE_PATH if _root_phase(plan_or_phase)[1] == "main" else phase_dir(out, plan_or_phase) / "expected.json"


def any_execution(plan, out):
    return any((row_dir(out, plan, r["block_id"], r["cell_id"]) / "execution.json").exists() for r in plan["rows"])


def expected_variants(plan, reg, families, providers_for):
    """The eight (cell, true state) configurations these provider settings give. Built without running anything."""
    out = {}
    for cid in CELLS:
        for state in ("better", "worse"):
            w = World(cell_protocol(reg, cid, state), plan["seed_namespace"], 1, families)
            out[variant_key(cid, state)] = build_config(w, providers_for(w))
    return out


def declare_expected(plan, reg, families, providers_for, out, written_by):
    """Write the phase's expected configurations. Refused once any scheduled row has an execution."""
    return write_expected(expected_path(out, plan), plan, expected_variants(plan, reg, families, providers_for), reg,
                          written_by, any_execution_exists=any_execution(plan, out))


def study_meta(plan, row, reg):
    """Investigator metadata recorded with a run. None of it is shown to an agent."""
    return {"study_id": plan["study_id"], "plan_version": plan["plan_version"], "plan_hash": plan["plan_hash"],
            "phase": plan["phase"], "block_id": row["block_id"], "cell_id": row["cell_id"],
            "difficulty": row["difficulty"], "observer_label": CELLS[row["cell_id"]]["observer_label"],
            "reading_policy": row["policy"], "assigned_state": row["true_state"], "delta": row["delta"],
            "calibration_id": reg["calibration_id"]}


def make_world(plan, reg, block_id, cell_id, families):
    """The world of one scheduled row, built only from the registry and the plan."""
    row, block = plan_row(plan, block_id, cell_id), plan_block(plan, block_id)
    w = World(cell_protocol(reg, cell_id, row["true_state"]), plan["seed_namespace"], block_id, families,
              u_label=block["u_label"])
    got = sha256(canonical({"model_slots": w.family, "directory": w.directory, "label_mapping": {"K": w.k_label, "U": w.u_label}}))
    if w.seed != row["environmental_seed"] or got != block["assignments_sha256"]:
        raise StudyError(f"block {block_id}: the roster or assignments differ from the plan's "
                         "(was the plan built for a different roster?)")
    return w, row


def execute_row(plan, reg, block_id, cell_id, families, providers_for, guard, out, kind, resume=False, hook=None,
                workers=8, execution_id=None, gate=None, stop_after=None, expected=None):
    """Run or resume the one designated execution of a scheduled row. providers_for(world) -> {lab: provider}.
    gate(config, row): called before anything is sent (the main phase passes the freeze check)."""
    w, row = make_world(plan, reg, block_id, cell_id, families)
    d = row_dir(out, plan, block_id, cell_id)
    meta = study_meta(plan, row, reg)
    has = (d / "execution.json").exists()
    if has and not resume:
        raise StudyError(f"{plan['phase']} block {block_id} {cell_id} already has its designated execution in {d}. "
                         "Continue it with --resume. A row is not run twice.")
    if resume and not has:
        raise StudyError(f"nothing to resume: {d} has no execution")
    provs = providers_for(w)
    if gate:
        gate(build_config(w, provs), row)
    if expected is not None:        # development and fixtures: the declared configuration, checked before anything is sent
        check_expected(expected, build_config(w, provs), cell_id, row["true_state"])
    if has:
        ex = read_execution(d)
        bind_execution(d, ex.get("run_id"), w, study=meta)
    else:
        eid = execution_id or uuid.uuid4().hex
        rid = f"{run_root(plan['study_id'])}-{plan['phase']}-b{block_id:03d}-{cell_id}-{eid[:8]}"
        ex = bind_execution(d, rid, w, eid, study=meta)
    roster = [{"id": lab, "model_family": w.family[lab], "model_snapshot": provs[lab].model} for lab in w.labs]
    c = Community(w, ex["run_id"], kind, roster=roster, study=meta)
    cost = run_provider(c, provs, d, guard, workers, hook=hook, stop_after=stop_after)
    if stop_after is None:
        write_run(c, d, cost=cost, notes=SYNTHETIC_NOTE if kind == "synthetic_fixture" else None)
    return c, d, cost


SYNTHETIC_NOTE = ("SYNTHETIC FIXTURE. Scripted agents behind a fake provider with FAKE prices; no model calls and no "
                  "money spent. It shows the machinery of the four-cell design, not how model agents behave.")


def materialize(d: Path, plan, reg):
    """Rebuild an interrupted, unresumed execution's partial trajectory from its saved responses, so that
    it can be reported with bounds. Sends nothing, reserves nothing and does not touch the ledger."""
    ex = read_execution(d)
    st = ex.get("study") or {}
    cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    models = cfg["scientific"]["models"]
    families = [f for f, n in sorted(cfg["scientific"]["roster"].items()) for _ in range(n)]
    w, row = make_world(plan, reg, st["block_id"], st["cell_id"], families)
    meta = study_meta(plan, row, reg)
    roster = [{"id": lab, "model_family": w.family[lab], "model_snapshot": models[w.family[lab]]["requested_model_id"]}
              for lab in w.labs]
    kind = "synthetic_fixture" if all(m.get("provider") == "fake" for m in models.values()) else "recorded_agent_run"
    c = Community(w, ex["run_id"], kind, roster=roster, study=meta)
    cost = run_provider(c, None, d, None, replay_only=True)
    write_run(c, d, cost=cost, notes="Rebuilt from saved responses for reporting. The execution was interrupted and has "
                                     "not been resumed; where the saved responses stop is recorded as a technical failure.")
    return c


# ---------------------------------------------------------------------------------------------
# registry of scheduled rows
# ---------------------------------------------------------------------------------------------
def row_status(d: Path):
    """not_started / running / technically_incomplete / complete, and whether a provider was ever asked."""
    if not (d / "execution.json").exists():
        return {"status": "not_started", "provider_attempt_occurred": False, "execution_id": None, "run_dir": str(d)}
    raw = d / "raw_calls.jsonl"
    attempted = raw.exists() and raw.stat().st_size > 0
    try:
        ex = read_execution(d)
    except ExecutionMismatch:
        return {"status": "identity_unreadable", "provider_attempt_occurred": attempted, "execution_id": None, "run_dir": str(d)}
    out = {"provider_attempt_occurred": attempted, "execution_id": ex["execution_id"], "run_id": ex.get("run_id"), "run_dir": str(d)}
    mf = d / "manifest.json"
    if not mf.exists():
        return {"status": "running", **out}          # started, no terminal record written: in progress or interrupted
    m = json.loads(mf.read_text(encoding="utf-8"))
    out.update(audit=(m.get("audit") or {}).get("status"), outcome=m.get("outcome"), completed_rounds=m.get("completed_rounds"),
               cost_usd=m.get("cost_usd"))
    return {"status": "complete" if m.get("status") == "complete" else "technically_incomplete", **out}


def schedule_status(plan, out):
    """Every scheduled row, in execution order, whether or not anything exists on disk for it."""
    rows = []
    for r in sorted(plan["rows"], key=lambda r: r["execution_order"]):
        rows.append({**r, **row_status(row_dir(out, plan, r["block_id"], r["cell_id"]))})
    return rows


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------
def build_fixtures(out=FIXTURES, reg=None, log=print):
    """A four-block synthetic fixture plan (two blocks per true state) run through the real provider path
    with the fake provider. The two lowest-numbered blocks of each state are complete. The others show:
    a failure in the final publication phase (all 160 research choices observed), a failure in a research
    phase (a partial trajectory), an interruption that was not resumed, and a cell that was never started."""
    from ..agents.fake import FakeProvider
    import shutil
    reg = reg or registry()
    out = Path(out)
    if (out / "soi").exists():
        shutil.rmtree(out / "soi")
    for f in out.glob("fixture_ledger.jsonl*"):
        f.unlink()
    out.mkdir(parents=True, exist_ok=True)
    plan = build_plan("fixture", 4, reg, SYN_FAMILIES)
    write_atomic(out / "plan.json", json.dumps(plan, indent=1))

    def plain(w):
        agents = make_agents("synthetic", w)
        return {lab: FakeProvider(agents[lab]) for lab in w.labs}
    # the configuration every fixture run must have, written down before any of them runs
    expected = declare_expected(plan, reg, SYN_FAMILIES, plain, out, "fixture builder, before any fixture run")
    by_state = {s: sorted(b["block_id"] for b in plan["block_table"] if b["true_state"] == s) for s in ("better", "worse")}
    whole = {by_state["better"][0], by_state["worse"][0]}
    b_better, b_worse = by_state["better"][1], by_state["worse"][1]
    faults = {(b_better, "cell-b"): {(20, "publication", "lab-02"): ["schema", "schema"]},
              (b_worse, "cell-a"): {(8, "research", "lab-05"): ["timeout_accepted"] * 3},
              (b_worse, "cell-c"): {(3, "publication", "lab-06"): ["schema"]}}
    interrupted, never = (b_worse, "cell-b"), (b_better, "cell-d")
    made = []
    with SpendGuard(50.0, "fixture", out / "fixture_ledger.jsonl") as guard:
        for r in sorted(plan["rows"], key=lambda r: r["execution_order"]):
            key = (r["block_id"], r["cell_id"])
            if key == never:
                continue

            def providers_for(w, key=key):
                agents = make_agents("synthetic", w)
                return {lab: FakeProvider(agents[lab], faults.get(key)) for lab in w.labs}
            eid = f"fixture-execution-soi-b{r['block_id']:03d}-{r['cell_id']}"
            c, d, cost = execute_row(plan, reg, r["block_id"], r["cell_id"], SYN_FAMILIES, providers_for, guard, out,
                                     "synthetic_fixture", execution_id=eid, stop_after=6 if key == interrupted else None,
                                     expected=expected)
            made.append((r["block_id"], r["cell_id"], r["true_state"], c.status if key != interrupted else "interrupted"))
    for m in made:
        log("  block %d %s (%s-U): %s" % m)
    log(f"  block {never[0]} {never[1]}: never started")
    return plan, whole


# ---------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate", add_help=False)
    p = sub.add_parser("plan")
    p.add_argument("--phase", required=True, choices=sorted(PHASES))
    p.add_argument("--blocks", type=int, required=True)
    p.add_argument("--roster", default="terra:4,sonnet:4")
    sub.add_parser("fixtures")
    sub.add_parser("prompts")
    PROTO = dict(default="v1", choices=["v1"] + sorted(v["amendment"] for v in AMENDED.values()),
                 help="v1 = the original protocol (default); a1 = Amendment 1, with its own plans, run folders and seeds")
    x = sub.add_parser("expect", help="declare the configuration every run of a development phase must have, before any run")
    x.add_argument("--phase", required=True, choices=["dev"])
    x.add_argument("--plan", default=None)
    x.add_argument("--roster", default="terra:4,sonnet:4")
    x.add_argument("--effort", default="low")
    x.add_argument("--max-output-tokens", type=int, default=16000)
    x.add_argument("--out", default=None)
    for name in ("status", "report", "export"):
        s = sub.add_parser(name)
        s.add_argument("--phase", required=True, choices=sorted(PHASES))
        s.add_argument("--plan", default=None)
        s.add_argument("--out", default=None)
    r = sub.add_parser("run")
    r.add_argument("--phase", required=True, choices=sorted(PHASES))
    r.add_argument("--block", type=int, required=True)
    r.add_argument("--cell", required=True, choices=sorted(CELLS))
    r.add_argument("--plan", default=None)
    r.add_argument("--provider", default="llm", choices=["llm", "fake"])
    r.add_argument("--roster", default="terra:4,sonnet:4")
    r.add_argument("--effort", default="low")
    r.add_argument("--max-output-tokens", type=int, default=16000)
    r.add_argument("--budget", type=float, required=True)
    r.add_argument("--allocation", default=None)
    r.add_argument("--ledger", default=None)
    r.add_argument("--project-cap", type=float, default=None)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--confirm-paid", action="store_true")
    r.add_argument("--out", default=None)
    r.add_argument("--workers", type=int, default=8)
    for name, sp in sub.choices.items():
        if name not in ("calibrate", "fixtures"):
            sp.add_argument("--protocol", **PROTO)
    a, rest = ap.parse_known_args(argv)
    protocol = getattr(a, "protocol", "v1")

    if a.cmd == "calibrate":
        import sys
        from . import soi_calibration
        sys.argv = ["soi_calibration", *rest]
        return soi_calibration.main()
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    def the_registry(check_sources=False):
        if protocol == "v1":
            return registry(check_sources=check_sources)
        from . import amendment
        return amendment.registry(protocol, check_sources=check_sources)
    try:
        reg = the_registry()
    except CalibrationError as e:
        raise SystemExit(f"refusing: {e}")
    plans_dir = PLANS if protocol == "v1" else ROOT / "study" / f"plans_{protocol}"
    if a.cmd == "fixtures":
        build_fixtures()
        return
    if a.cmd == "prompts":
        from ..agents import prompts
        print(prompts.dump_study(ROOT / "study" / ("prompts.md" if protocol == "v1" else f"prompts_{protocol}.md"), reg))
        return
    if a.cmd == "plan":
        from ..agents.llm import roster_families
        plan = build_plan(a.phase, a.blocks, reg, roster_families(a.roster))
        f = plan_path(a.phase, a.blocks, plans_dir)
        if f.exists() and json.loads(f.read_text(encoding="utf-8")).get("plan_hash") != plan["plan_hash"]:
            raise SystemExit(f"refusing: {f} exists and differs. A plan is not overwritten; move it aside deliberately.")
        f.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(f, json.dumps(plan, indent=1))
        print(f"{f}\nplan_hash {plan['plan_hash']}  ({a.blocks} blocks, {len(plan['rows'])} communities, "
              f"{plan['requests_before_retries']} requests before retries). PROPOSED: not frozen.")
        return
    fixture = a.phase == "fixture"
    default_out = FIXTURES if fixture else RUNS
    out = Path(a.out) if a.out else default_out
    try:
        plan = load_plan(a.plan or (FIXTURES / "plan.json" if fixture and protocol == "v1" else plan_path(a.phase, None, plans_dir)), reg)
    except (StudyError, PlanError) as e:
        raise SystemExit(f"refusing: {e}")
    if plan["phase"] != a.phase:
        raise SystemExit(f"refusing: that plan is for the {plan['phase']} phase")
    if a.cmd == "expect":
        # builds the provider adapters (needs the provider keys in the environment) but sends nothing
        from ..agents.llm import LLMProvider, roster_families
        fams = roster_families(a.roster)
        try:
            doc = declare_expected(plan, reg, fams, lambda w: {lab: LLMProvider(w.family[lab], a.effort, a.max_output_tokens) for lab in w.labs},
                                   out, f"study expect --roster {a.roster} --effort {a.effort} --max-output-tokens {a.max_output_tokens}")
        except FreezeError as e:
            raise SystemExit(f"refusing: {e}")
        print(f"{expected_path(out, plan)}: eight expected variants written (family {doc['study_family_id'][:16]})")
        return
    if a.cmd == "status":
        for row in schedule_status(plan, out):
            print(f"block {row['block_id']:>2} {row['cell_id']} {row['true_state']:6s} delta {row['delta']:<5} {row['policy']:17s} "
                  f"{row['status']:22s} attempted={row['provider_attempt_occurred']}")
        return
    if a.cmd == "report":
        from ..analysis import study_report
        print(study_report.write_report(plan, out, reg))
        return
    if a.cmd == "export":
        from ..export.build_replay import build_study
        dest = phase_dir(out, plan) / "replay.html" if not (fixture and protocol == "v1") else out / "replay.html"
        (out / "export").mkdir(parents=True, exist_ok=True)
        b = build_study(plan, out, dest, reg, out / "export" / "bundle.json")
        print(f"{dest}: {dest.stat().st_size / 1e6:.1f} MB, {len(b['runs'])} recorded communities of {b['study']['scheduled_communities']} "
              f"scheduled, {len(b['blocks'])} blocks, featured block {b['blocks'][b['default_block']]['block_id']}")
        return

    # ---- run: the only path that can spend ----
    fake = a.provider == "fake"
    if fake != fixture:
        raise SystemExit("refusing: the fake provider runs the fixture phase, and only the fixture phase.")
    if not fake and not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. Re-run with --confirm-paid after review.")
    try:
        plan_row(plan, a.block, a.cell)
    except PlanError as e:
        raise SystemExit(f"refusing: {e}")
    gate = None
    if fake:
        from ..agents.fake import FakeProvider
        families, kind = SYN_FAMILIES, "synthetic_fixture"

        def providers_for(w):
            agents = make_agents("synthetic", w)
            return {lab: FakeProvider(agents[lab], effort=a.effort, max_output_tokens=a.max_output_tokens) for lab in w.labs}
    else:
        from ..agents.llm import LLMProvider, roster_families
        families, kind = roster_families(a.roster), "recorded_agent_run"

        def providers_for(w):
            return {lab: LLMProvider(w.family[lab], a.effort, a.max_output_tokens) for lab in w.labs}
        if a.phase == "main":       # the held-out blocks open only for exactly the frozen plan and variant
            try:
                strict = the_registry(check_sources=True)
            except CalibrationError as e:
                raise SystemExit(f"refusing: {e}")

            def gate(config, row):
                doc, frozen_row = check_study_freeze(config, a.block, a.cell, strict)
                if doc["plan"]["plan_hash"] != plan["plan_hash"]:
                    raise FreezeError("the plan in use is not the frozen plan")
    expected = None
    if a.phase != "main":           # development and fixture runs must match the configuration declared beforehand
        try:
            expected = load_expected(expected_path(out, plan), reg, plan)
        except FreezeError as e:
            raise SystemExit(f"refusing: {e}. Declare it first (python -m netform.runner.study expect --phase {a.phase} ...).")
    hook = _test_crash_hook() if fake else None
    journal.FULL_SYNC = not fake
    allocation = a.allocation or {"dev": "soi-development", "main": "soi-main", "fixture": "fixture"}[a.phase]
    try:
        guard = SpendGuard(a.budget, allocation, a.ledger or PROJECT_LEDGER, a.project_cap or PROJECT_CAP)
    except journal.JournalCorrupt as e:
        raise SystemExit(f"refusing: the spending ledger is damaged. {e}")
    with guard:
        preflight(guard)
        try:
            c, d, cost = execute_row(plan, reg, a.block, a.cell, families, providers_for, guard, out, kind,
                                     resume=a.resume, hook=hook, workers=a.workers, gate=gate, expected=expected)
        except FreezeError as e:
            raise SystemExit(f"refusing: {e}")
        except (StudyError, PlanError, ConfigMismatch) as e:
            raise SystemExit(f"refusing: {e}")
        except (ExecutionMismatch, ResumeMismatch, LedgerIntegrityError, journal.JournalCorrupt) as e:
            raise SystemExit(f"refusing (identity or integrity problem: investigate, do not reconcile): {e}")
        except UnresolvedLiability as e:
            raise SystemExit(f"refusing (unknown provider outcome: reconcile): {e}")
    print(f"{c.run_id} {c.status} ${cost:.4f}\nrun directory: {d}")


if __name__ == "__main__":
    main()
