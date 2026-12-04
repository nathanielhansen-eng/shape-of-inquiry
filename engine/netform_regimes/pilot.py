"""pilot.py: plan, fixtures, prompt dump and the (locked) launcher of the three-regimes pilot.

    P=../../.venv/bin/python                       # run from testbed/swarm/
    $P -m netform_regimes.pilot plan               # write study/plan.DRAFT.json           free, sends nothing
    $P -m netform_regimes.pilot prompts            # write PROMPTS.md from a fixture world  free, sends nothing
    $P -m netform_regimes.pilot fixture            # scripted agents, fake provider, fake prices, fixture seeds
    $P -m netform_regimes.pilot report --phase fixture --out netform_regimes/fixtures
    $P -m netform_regimes.pilot freeze  ...        # NOT RUN. Needs provider keys and --approved-by
    $P -m netform_regimes.pilot smoke   ...        # NOT RUN. One paid request per model on a fixture seed
    $P -m netform_regimes.pilot launch  ...        # NOT RUN. Refuses without a freeze and --confirm-paid

Design (pilot spec of 19 November 2026 as revised by the handover of 20 November 2026):
    4 matched worlds x 3 arms = 12 communities. Eight labs, batch 10, 40 rounds, round 20 an intermediate
    checkpoint. K succeeds with probability 0.5; U is 0.475 or 0.525 to the agents and actually 0.525.
    Mixed roster: four sonnet and four terra labs, the parent study's settings. Forwarding kept in every arm.

A world is one environmental seed. Its archives and potential outcomes are functions of (seed, lab, round or
archive, method, trial) alone, so the three arms of a world share them by construction; so are the model slots,
directory orders, label and ring order. Nothing in this module computes a pilot world's outcomes: `plan` records
assignments only, and prompts and fixtures use the fixture namespace.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

from netform.engine.world import Protocol, canonical, sha256, stream
from netform.runner.config import bind_execution, build_config, read_execution, source_hashes, write_atomic
from netform.runner.run import run_provider, write_run

from . import regimes as R
from .audit import audit_run

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "study"
PLAN_VERSION = "regimes-plan/1"
PROTOCOL = {"delta": 0.025, "state": "better", "batch": 10, "rounds": 40}
CHECKPOINT_ROUNDS = (20, 40)
ROSTER = ["sonnet"] * 4 + ["terra"] * 4
SETTINGS = {"effort": "low", "max_output_tokens": 16000}
WORLDS = {"pilot": [(501, "Method A"), (502, "Method B"), (503, "Method A"), (504, "Method B")],
          "fixture": [(901, "Method A"), (902, "Method B")]}
NAMESPACE = {"pilot": R.PILOT_NAMESPACE, "fixture": R.FIXTURE_NAMESPACE}
ALLOCATION = {"pilot": "soi-regimes-pilot", "fixture": "regimes-fixture"}
OWN_SOURCES = ["../netform_regimes/regimes.py", "../netform_regimes/audit.py", "../netform_regimes/pilot.py"]


class RowError(Exception):
    pass


def make_world(phase, index, arm, u_label, families=None, rounds=None):
    P = Protocol(**{**PROTOCOL, "rounds": rounds or PROTOCOL["rounds"], "condition": R.ARMS[arm]})
    return R.RegimeWorld(P, NAMESPACE[phase], index, families or ROSTER, u_label=u_label)


def arm_order(seed):
    """The order in which a world's three arms are run: a keyed shuffle, so no arm is always first."""
    arms = sorted(R.ARMS)
    stream(R.REGIME_VERSION, "arm-order", seed).shuffle(arms)
    return arms


def build_plan(phase, rounds=None):
    worlds = []
    for index, label in WORLDS[phase]:
        w = make_world(phase, index, "ring", label, rounds=rounds)
        worlds.append({
            "world_index": index, "seed_namespace": w.namespace, "environmental_seed": w.seed, "u_label": w.u_label,
            "k_label": w.k_label, "model_slots": w.family, "directory_orders": w.directory, "ring_order": w.ring_order,
            "ring_sources": w.sources, "arm_order": arm_order(w.seed),
            "assignments_sha256": sha256(canonical({"model_slots": w.family, "directory": w.directory,
                                                    "label_mapping": {"K": w.k_label, "U": w.u_label},
                                                    "ring_order": w.ring_order}))})
    rows = [{"position": i + 1, "world_index": wd["world_index"], "arm": arm, "condition": R.ARMS[arm]}
            for i, (wd, arm) in enumerate((wd, arm) for wd in worlds for arm in wd["arm_order"])]
    body = {
        "plan_version": PLAN_VERSION, "study_id": R.STUDY_ID, "phase": phase, "regime_version": R.REGIME_VERSION,
        "protocol": {**Protocol(**{**PROTOCOL, "rounds": rounds or PROTOCOL["rounds"]}).as_dict(), "condition": "varies by arm"},
        "checkpoint_rounds": [r for r in CHECKPOINT_ROUNDS if r <= (rounds or PROTOCOL["rounds"])],
        "arms": R.ARMS, "roster": {f: ROSTER.count(f) for f in sorted(set(ROSTER))}, "settings": SETTINGS,
        "rules": {
            "outcomes": "parent engine: sha256 key (engine version, stream tag, seed, lab, round or archive, method, trial)",
            "model_slots": "parent engine: keyed shuffle of the sorted roster over lab-01..lab-08, per seed",
            "directory_order": "parent engine: keyed shuffle per lab, per seed",
            "label": "set explicitly per world (A, B, A, B); the parent's keyed label shuffle is not used",
            "ring_order": "keyed shuffle of lab-01..lab-08, key (regimes-engine/1, ring-position, seed); "
                          "each lab's sources are the labs before and after it in that order",
            "arm_order": "keyed shuffle of the three arms, key (regimes-engine/1, arm-order, seed); worlds in index order",
            "forwarding": "unchanged parent rule in every arm: up to four attachments from the writer's ledger",
            "first_round": "no post exists before round 1; every lab's first research decision uses its private archive only",
            "exposure_measure": "source schedules made in rounds 1..T-1 (deliveries in rounds 2..T); the final round's is excluded"},
        "worlds": worlds, "rows": rows,
        "source_sha256": source_hashes(["engine/world.py", "engine/community.py", "agents/prompts.py", "runner/run.py",
                                        "runner/config.py", "runner/spend.py", "analysis/audit.py"] + OWN_SOURCES),
        "prompt_templates_sha256": __import__("netform.agents.prompts", fromlist=["x"]).templates_hash()}
    return {**body, "plan_hash": sha256(canonical(body))}


def study_meta(plan, wd, arm, w):
    """Investigator metadata recorded with a run. The parent community keeps it out of every agent input."""
    return {"study_id": plan["study_id"], "phase": plan["phase"], "plan_hash": plan["plan_hash"],
            "world_index": wd["world_index"], "arm": arm, "regime_condition": w.protocol.condition,
            "reading_policy": w.protocol.condition, "assigned_state": w.protocol.state, "delta": w.protocol.delta,
            "ring_order": w.ring_order, "assigned_sources": w.sources}


def row_dir(out, phase, index, arm):
    return Path(out) / phase / f"world-{index:04d}" / arm


def execute(plan, index, arm, make, guard, out, kind, resume=False, gate=None, workers=8, stop_after=None):
    """Run or resume the one execution of (world, arm). make(world) -> {lab: provider}. gate(config, arm) must raise
    unless the configuration is the frozen one; it is called before anything is reserved or sent."""
    wd = next((x for x in plan["worlds"] if x["world_index"] == index), None)
    if wd is None or arm not in R.ARMS:
        raise RowError(f"world {index} arm {arm!r} is not in the plan")
    w = make_world(plan["phase"], index, arm, wd["u_label"], rounds=plan["protocol"]["rounds"])
    if (w.seed, w.family, w.directory, w.ring_order) != (wd["environmental_seed"], wd["model_slots"],
                                                         wd["directory_orders"], wd["ring_order"]):
        raise RowError(f"world {index}: the generated assignments differ from the plan's")
    d = row_dir(out, plan["phase"], index, arm)
    meta = study_meta(plan, wd, arm, w)
    has = (d / "execution.json").exists()
    if has and not resume:
        raise RowError(f"world {index} {arm} already has its execution in {d}. A row is not run twice; continue it with resume.")
    if resume and not has:
        raise RowError(f"nothing to resume in {d}")
    provs = make(w)
    if gate:
        gate(build_config(w, provs), arm)
    if has:
        ex = read_execution(d)
        bind_execution(d, ex.get("run_id"), w, study=meta)
    else:
        eid = uuid.uuid4().hex
        ex = bind_execution(d, f"regimes-{plan['phase']}-w{index:04d}-{arm}-{eid[:8]}", w, eid, study=meta)
    roster = [{"id": lab, "model_family": w.family[lab], "model_snapshot": provs[lab].model} for lab in w.labs]
    c = R.RegimeCommunity(w, ex["run_id"], kind, roster=roster, study=meta)
    cost = run_provider(c, provs, d, guard, workers, stop_after=stop_after)
    if stop_after is not None:
        return c, d, cost, None
    write_run(c, d, cost=cost, notes="SYNTHETIC FIXTURE. Scripted agents behind a fake provider with FAKE prices; no model "
                                     "calls and no money spent." if kind == "synthetic_fixture" else None)
    return c, d, cost, audit_run(d)


# ---------------------------------------------------------------------------------------------
# scripted agents for fixtures and offline checks (no language, no model)
# ---------------------------------------------------------------------------------------------
class ScriptedAgent:
    """Greedy on its ledger (ties to U), switched to the other method with probability 0.15 each round so that
    arms diverge. Posts a long, unique marker text and forwards records, so leakage checks have something to find."""

    def __init__(self, seed, lab):
        self.seed, self.lab = seed, lab

    def marker(self, kind, t):
        return f"{kind} of {self.lab} in round {t}: marker {sha256(f'{self.seed}:{self.lab}:{kind}:{t}')[:40]}"

    def research(self, st):
        u, k = st["task"]["uncertain_method"], st["task"]["known_method"]
        tot = st["ledger_totals"][u]
        pick_u = 2 * tot["successes"] - tot["trials"] >= 0
        if stream("scripted", "flip", self.seed, self.lab, st["round"]).random() < 0.15:
            pick_u = not pick_u
        return {"experiment": u if pick_u else k}

    def publication(self, st):
        t, cur = st["round"], st["new_result"]["record_id"]
        others = sorted((r for r in st["ledger"] if r[0] != cur), key=lambda r: (-r[2], r[0]))
        out = {"post": {"body": self.marker("post", t), "attachment_ids": [cur] + [r[0] for r in others[:3]]},
               "notebook": self.marker("notebook", t)}
        if st["condition"] == "chosen_sources":
            rng = stream("scripted", "read", self.seed, self.lab, t)
            out["read_next"] = [] if st["experiments_remaining"] == 0 else [x for x in sorted(st["directory"]) if rng.random() < 0.6]
        return out


def fake_providers(w, faults=None):
    from netform.agents.fake import FakeProvider
    return {lab: FakeProvider(ScriptedAgent(w.seed, lab), faults, effort=SETTINGS["effort"],
                              max_output_tokens=SETTINGS["max_output_tokens"]) for lab in w.labs}


def llm_providers(w):
    from netform.agents.llm import LLMProvider

    class RegimeLLMProvider(LLMProvider):
        adapter_sources = LLMProvider.adapter_sources + OWN_SOURCES
    return {lab: RegimeLLMProvider(w.family[lab], SETTINGS["effort"], SETTINGS["max_output_tokens"]) for lab in w.labs}


# ---------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------
def cmd_plan(a):
    STUDY.mkdir(exist_ok=True)
    plan = build_plan("pilot")
    (STUDY / "plan.DRAFT.json").write_text(json.dumps(plan, indent=1))
    print("DRAFT plan", plan["plan_hash"])
    for wd in plan["worlds"]:
        print(f"  world {wd['world_index']} seed {wd['environmental_seed']} U = {wd['u_label']} arms {wd['arm_order']} ring {' - '.join(wd['ring_order'])}")
    print("This is a draft. It unlocks nothing.")


def cmd_prompts(a):
    """The exact text of every request kind, rendered from a fixture world run by scripted agents."""
    from netform.agents import prompts as PR
    from netform.runner.run import run_direct
    md = ["# Three-regimes pilot: exact prompts", "",
          "**Model-facing text. The two imposed-arm paragraphs are new and need Nat's read. Everything else is the parent "
          "study's text, unchanged.** Rendered from fixture world 901 (fixture seeds, scripted agents); no pilot world was used.", "",
          f"Template hash with the imposed texts registered: `{PR.templates_hash()}`", "",
          "## The one paragraph that differs between arms", ""]
    for arm, cond in R.ARMS.items():
        md += [f"**{arm}** (`{cond}`)" + ("  — parent text, unchanged" if cond == "chosen_sources" else "  — NEW"), "",
               "> " + PR.COMMUNICATION[cond].format(max_sources=7), ""]
    for arm in ("universal", "ring", "chosen"):
        w = make_world("fixture", 901, arm, "Method A", rounds=4)
        c = R.RegimeCommunity(w, "prompt-dump", "synthetic_fixture", log=False)
        agents = {lab: ScriptedAgent(w.seed, lab) for lab in w.labs}
        shots = {}

        def tap(st):
            key = (st["phase"], st["round"])
            if st["lab"] == "lab-01" and key in (("research", 1), ("publication", 2), ("research", 3), ("publication", 4)):
                shots[key] = st
        run_direct(c, agents, tap=tap)
        md += [f"## Arm: {arm}", ""]
        for (phase, t), st in sorted(shots.items(), key=lambda kv: (kv[0][1], kv[0][0] == "publication")):
            md += [f"### {phase}, round {t} of 4 (lab-01)", "", "System:", "", "```", PR.system_prompt(st), "```", "",
                   "User:", "", "```", PR.user_prompt(st), "```", ""]
    md += ["## Repair request (all arms)", "", "```", PR.REPAIR, "```", ""]
    (ROOT / "PROMPTS.md").write_text("\n".join(md))
    print("wrote", ROOT / "PROMPTS.md")


def cmd_fixture(a):
    from netform.runner.spend import SpendGuard
    out = Path(a.out)
    plan = build_plan("fixture", rounds=a.rounds)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fixture_plan.json").write_text(json.dumps(plan, indent=1))
    bad = 0
    with SpendGuard(1000.0, ALLOCATION["fixture"], out / "fixture_spend_ledger.jsonl", project_cap=10000.0) as guard:
        for row in plan["rows"]:
            faults = {(2, "publication", "lab-03"): ["schema"]} if row["position"] == 1 else None
            c, d, cost, res = execute(plan, row["world_index"], row["arm"], lambda w: fake_providers(w, faults), guard, out,
                                      "synthetic_fixture")
            n = sum(x["ok"] for x in res["checks"])
            dens = R.realized_density(c.events)
            print(f"{row['position']:2d} world {row['world_index']} {row['arm']:9s} {c.status:10s} {c.endpoint():6s} "
                  f"density {dens:.3f}  audit {res['status']} {n}/{len(res['checks'])}  fake cost {cost:.4f}", flush=True)
            bad += res["status"] != "audited" or c.status != "complete"
    print("FIXTURES", "ALL AUDITED" if not bad else f"{bad} PROBLEM(S)")
    return 1 if bad else 0


def load_schedule(phase, out):
    """The schedule results are reported against. Paid results use the FROZEN plan, never one rebuilt from the
    code as it now stands; fixtures use the plan saved beside them."""
    if phase == "fixture":
        return json.loads((Path(out) / "fixture_plan.json").read_text())
    f = STUDY / "regimes_frozen.json"
    if not f.exists():
        raise SystemExit("there is no frozen plan (study/regimes_frozen.json); paid results are reported against the frozen schedule")
    return json.loads(f.read_text())["plan"]


def checkpoints(rounds):
    """The declared checkpoint rounds that the horizon reaches, and always the final round."""
    return sorted({t for t in CHECKPOINT_ROUNDS if t <= rounds} | {rounds})


def row_state(out, phase, row):
    """(status, audit status) of one scheduled row, from what is on disk."""
    d = row_dir(out, phase, row["world_index"], row["arm"])
    if (d / "manifest.json").exists():
        m = json.loads((d / "manifest.json").read_text())
        return m.get("status"), (m.get("audit") or {}).get("status")
    return ("started, not finished" if (d / "execution.json").exists() else "not started"), None


def community_summary(out, phase, row, rounds):
    """What the pilot reports for one scheduled community. Every scheduled row gets one, started or not; what is
    not known is written as not ascertained. Outcomes are choices, not beliefs."""
    status, audit = row_state(out, phase, row)
    cps = checkpoints(rounds)
    s = {"position": row["position"], "world_index": row["world_index"], "arm": row["arm"], "condition": row["condition"],
         "status": status, "audit": audit, "completed_rounds": 0, "cost_usd": None,
         "class_at": {str(t): "not ascertained" for t in cps}, "better_method_share": {str(t): None for t in cps},
         "u_labs_by_round": [], "source_density": None}
    d = row_dir(out, phase, row["world_index"], row["arm"])
    if not (d / "manifest.json").exists():
        return s
    m = json.loads((d / "manifest.json").read_text())
    events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
    done = m["completed_rounds"]
    u = {e["round"]: e["payload"]["u_investigators"] for e in events if e["type"] == "round_completed"}
    for t in cps:
        if t <= done:
            s["class_at"][str(t)] = "all better (U)" if u[t] == 8 else "all inferior (K)" if u[t] == 0 else "divided"
            s["better_method_share"][str(t)] = sum(u[r] for r in range(1, t + 1)) / (8 * t)
    s.update(completed_rounds=done, cost_usd=m["cost_usd"], u_labs_by_round=[u[r] for r in range(1, done + 1)],
             source_density=R.realized_density(events) if done >= 2 else None)
    return s


def cmd_report(a):
    plan = load_schedule(a.phase, a.out)
    T = plan["protocol"]["rounds"]
    rows = [community_summary(a.out, a.phase, r, T) for r in
            sorted(plan["rows"], key=lambda r: (r["world_index"], ["universal", "chosen", "ring"].index(r["arm"])))]
    cps = [str(t) for t in checkpoints(T)]
    f3 = lambda x: "" if x is None else f"{x:.3f}"
    lines = ["| World | Arm | Status | Audit | " + " | ".join(f"Round {t}" for t in cps) + f" | Better-method share, {cps[-1]} rounds | Source density | Cost |",
             "|---:|---|---|---|" + "---|" * len(cps) + "---:|---:|---:|"]
    for s in rows:
        lines.append(f"| {s['world_index']} | {s['arm']} | {s['status']} | {s['audit'] or ''} | "
                     + " | ".join(s["class_at"][t] for t in cps)
                     + f" | {f3(s['better_method_share'][cps[-1]])} | {f3(s['source_density'])} | "
                     + ("" if s["cost_usd"] is None else f"{s['cost_usd']:.4f}") + " |")
    text = "\n".join(lines) + "\n"
    dest = Path(a.out) / a.phase
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "report.md").write_text(text)
    (dest / "report.json").write_text(json.dumps({"plan_hash": plan["plan_hash"], "scheduled": len(plan["rows"]),
                                                  "communities": rows}, indent=1))
    print(text)
    return rows


def frozen_gate(freeze):
    def gate(config, arm):
        want = freeze["configs"].get(arm, {}).get("scientific_id")
        if config["scientific_id"] != want:
            raise RowError(f"arm {arm}: this configuration is not the frozen one. Nothing was sent.")
    return gate


def cmd_freeze(a):
    """NOT RUN. Records the reviewed plan and the three live configurations. Needs provider keys (it builds the
    clients and sends nothing) and the name of the person approving."""
    plan = build_plan("pilot")
    draft = json.loads((STUDY / "plan.DRAFT.json").read_text())
    if draft["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("the reviewed draft plan differs from what the code now generates; nothing written")
    f = STUDY / "regimes_frozen.json"
    if f.exists():
        raise SystemExit(f"{f} already exists; a freeze is written once")
    configs = {}
    for arm in R.ARMS:
        w = make_world("pilot", plan["worlds"][0]["world_index"], arm, plan["worlds"][0]["u_label"])
        cfg = build_config(w, llm_providers(w))
        configs[arm] = {"scientific_id": cfg["scientific_id"], "scientific": cfg["scientific"]}
    write_atomic(f, json.dumps({"freeze_version": "regimes-freeze/1", "study_id": R.STUDY_ID, "plan": plan,
                                "configs": configs, "approved_by": a.approved_by,
                                "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    print("frozen", plan["plan_hash"])


def predecessor_problem(plan, out, position):
    """Why the row at `position` may not start, or None. Every earlier row must be BOTH complete and audited: an
    incomplete community that passed its audit is still a stop that needs a decision."""
    for r in plan["rows"]:
        if r["position"] >= position:
            break
        status, audit = row_state(out, plan["phase"], r)
        if status != "complete" or audit != "audited":
            return (f"position {r['position']} (world {r['world_index']}, {r['arm']}) is {status}, audit {audit or 'none'}. "
                    "Rows run in order, and every earlier row must be complete and audited")
    return None


def run_stage(freeze, lo, hi, out, open_guard, make, cap, project_cap, headroom, kind, log=print):
    """Rows lo..hi of the FROZEN plan, in its order. Everything that can refuse does so before open_guard() is
    called, so a refusal reserves nothing and sends nothing. Stops at the first row that is not complete and audited."""
    plan = freeze["plan"]
    if build_plan(plan["phase"], rounds=plan["protocol"]["rounds"])["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("the code no longer generates the frozen plan. Nothing was sent.")
    rows = [r for r in plan["rows"] if lo <= r["position"] <= hi]
    if not rows or lo < 1 or hi > len(plan["rows"]):
        raise SystemExit(f"positions {lo}-{hi} are not rows of the plan. Nothing was sent.")
    why = predecessor_problem(plan, out, lo)
    if why:
        raise SystemExit(f"{why}. Nothing was sent.")
    with open_guard() as guard:
        if guard.unresolved():
            raise SystemExit(f"the ledger has {len(guard.unresolved())} unresolved reservation(s). Nothing was sent.")
        for r in rows:
            room = min(cap - guard.allocation_liability, project_cap - guard.project_liability)
            if room < headroom:
                log(f"STOP before position {r['position']}: ${room:.2f} of room is under the ${headroom:.2f} headroom", flush=True)
                return 3
            c, d, cost, res = execute(plan, r["world_index"], r["arm"], make, guard, out, kind, gate=frozen_gate(freeze))
            log(f"position {r['position']} world {r['world_index']} {r['arm']}: {c.status}, audit {res['status']}, ${cost:.4f}", flush=True)
            if c.status != "complete" or res["status"] != "audited" or guard.unresolved():
                log("STOP: this row needs a decision before anything further is started", flush=True)
                return 5
    log("STAGE DONE")
    return 0


def cmd_launch(a):
    """NOT RUN."""
    from netform.runner.spend import SpendGuard
    f = STUDY / "regimes_frozen.json"
    if not f.exists():
        raise SystemExit("LOCKED: there is no reviewed freeze (study/regimes_frozen.json). Nothing was sent.")
    if not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. It needs --confirm-paid.")
    lo, hi = (int(x) for x in a.positions.split("-"))
    return run_stage(json.loads(f.read_text()), lo, hi, a.out,
                     lambda: SpendGuard(a.cap, ALLOCATION["pilot"], a.ledger, project_cap=a.project_cap),
                     llm_providers, a.cap, a.project_cap, a.headroom, "recorded_agent_run")


SMOKE_WORLD = (903, "Method A")      # a fixture seed: a smoke request never touches a pilot world


def smoke_stage(make, guard, out, kind, families=None):
    """One research request per model family, through the parent's smoke path: reserve, send, save, settle, then
    print the RAW reply and the output-token headroom. The request is lab-01's round-1 research input of the ring
    arm of a fixture world, so it carries the new imposed paragraph. Repeating it on the same folder never sends
    a second request."""
    from netform.runner.run import smoke
    w = make_world("fixture", SMOKE_WORLD[0], "ring", SMOKE_WORLD[1])
    provs = make(w)
    for fam in families or sorted(set(w.family.values())):
        lab = next(x for x in w.labs if w.family[x] == fam)
        c = R.RegimeCommunity(make_world("fixture", SMOKE_WORLD[0], "ring", SMOKE_WORLD[1]), f"regimes-smoke-{fam}", kind)
        print(f"--- smoke: {fam} ({provs[lab].model}) ---", flush=True)
        smoke(c, provs[lab], guard, Path(out) / "smoke" / fam)


def cmd_smoke(a):
    """NOT RUN. Two paid requests (one per model). Needs --confirm-paid and its own spending authorization."""
    from netform.runner.spend import SpendGuard
    if not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. It needs --confirm-paid.")
    with SpendGuard(a.cap, ALLOCATION["pilot"], a.ledger, project_cap=a.project_cap) as guard:
        if guard.unresolved():
            raise SystemExit(f"the ledger has {len(guard.unresolved())} unresolved reservation(s). Nothing was sent.")
        smoke_stage(llm_providers, guard, a.out, "recorded_agent_run")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("prompts")
    x = sub.add_parser("fixture")
    x.add_argument("--out", default=str(ROOT / "fixtures"))
    x.add_argument("--rounds", type=int, default=PROTOCOL["rounds"])
    x = sub.add_parser("report")
    x.add_argument("--phase", default="pilot", choices=["pilot", "fixture"])
    x.add_argument("--out", default=str(ROOT / "runs"))
    x = sub.add_parser("freeze")
    x.add_argument("--approved-by", required=True)
    for name in ("smoke", "launch"):
        x = sub.add_parser(name)
        if name == "launch":
            x.add_argument("--positions", required=True)
            x.add_argument("--headroom", type=float, default=5.0)
        x.add_argument("--cap", type=float, required=True)
        x.add_argument("--project-cap", type=float, required=True)
        x.add_argument("--ledger", default=str(ROOT.parent / "netform" / "spend_ledger.jsonl"))
        x.add_argument("--out", default=str(ROOT / "runs"))
        x.add_argument("--confirm-paid", action="store_true")
    a = ap.parse_args()
    r = {"plan": cmd_plan, "prompts": cmd_prompts, "fixture": cmd_fixture, "report": cmd_report, "freeze": cmd_freeze,
         "smoke": cmd_smoke, "launch": cmd_launch}[a.cmd](a)
    return r if isinstance(r, int) else 0


if __name__ == "__main__":
    sys.exit(main())
