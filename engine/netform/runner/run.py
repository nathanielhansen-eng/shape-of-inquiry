"""run.py: drive one community, with phase barriers, retries, repair, checkpoints and the spend guard.

Run from testbed/swarm/ (the directory that contains netform/):

    python -m netform.runner.run fixtures                      # rebuild every synthetic fixture (free)
    python -m netform.runner.run baseline --reading all --index 3
    python -m netform.runner.run llm --roster terra:4,sonnet:4 --index 1 --budget 5 --confirm-paid

The `llm` command is the only thing in this package that can spend money. It refuses to start
without --confirm-paid and a budget, takes an exclusive lock on the project spending ledger, and
refuses the held-out core namespace unless netform/protocol_frozen.json validly freezes exactly
the configuration being run (runner/config.py). It has not been run.

Two ways to drive the same engine:
  run_direct    rule-based or scripted agents called in-process (baselines, fixtures, feasibility)
  run_provider  anything that answers in text: real models, or the fake provider used in tests.
                Requests of a phase run concurrently; nothing is committed until all have returned.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..agents import prompts
from ..agents.rule_based import BaselineAgent
from ..agents.synthetic import SyntheticAgent
from ..engine.community import Community
from ..engine.world import SCHEMA_VERSION, Protocol, World, canonical, sha256
from .base import MAX_REPAIRS, MAX_TRANSPORT_RETRIES, PreSubmitError, ProviderResult, TransportError  # noqa: F401
from . import journal
from .config import (ConfigMismatch, ExecutionMismatch, FreezeError, bind_execution, bind_run, build_config, check_freeze, read_execution,
                     write_atomic)
from .spend import PROJECT_LEDGER, BudgetStop, LedgerIntegrityError, SpendGuard, UnresolvedLiability

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------
# in-process agents
# ---------------------------------------------------------------------------------------------
def make_agents(kind, world, share_archive=False):
    if kind == "synthetic":
        return {lab: SyntheticAgent(world.seed, lab) for lab in world.labs}
    if kind.startswith("baseline-"):
        return {lab: BaselineAgent(kind.split("-", 1)[1], world.seed, lab, share_archive) for lab in world.labs}
    raise ValueError(kind)


def run_direct(c: Community, agents, until=None, tap=None):
    T = c.P.rounds
    for t in range(1, (until or T) + 1):
        c.deliver(t)
        sts = c.inputs(t, "research")
        if tap:
            for st in sts.values():
                tap(json.loads(canonical(st)))
        c.commit_research(t, {lab: agents[lab].research(sts[lab]) for lab in c.world.labs})
        sts = c.inputs(t, "publication")
        if tap:
            for st in sts.values():
                tap(json.loads(canonical(st)))
        c.commit_publication(t, {lab: agents[lab].publication(sts[lab]) for lab in c.world.labs})
    if c.round == T:
        c.finish()
    return c


# ---------------------------------------------------------------------------------------------
# text-answering providers
# ---------------------------------------------------------------------------------------------
class ResumeMismatch(Exception):
    """A logged provider response does not belong to the request now being built."""


class _NotRun(Exception):
    pass


class _Failure:
    def __init__(self, category, detail):
        self.category, self.detail = category, detail


def _journal(path: Path, rec: dict, lock):
    """Append one provider attempt and force it to disk before anything is settled."""
    with lock:
        journal.append(path, rec)


def _load_journal(path: Path):
    """Committed attempts by request key. Repairs a torn tail first (runner/journal.py); an
    unreadable committed record stops the run."""
    logged = {}
    for rec in journal.open_journal(path):
        if not journal.is_recovery(rec):
            logged.setdefault(rec.get("key"), []).append(rec)
    return logged


def run_provider(c: Community, providers, run_dir: Path, guard: SpendGuard, workers=8, stop_after=None, hook=None,
                 execution_id=None, replay_only=False):
    """Run (or resume) a community whose labs answer in text. Returns the known billed cost.

    Order of operations for every provider attempt (see runner/spend.py for the policy):
        1. reserve the attempt's upper-bound cost in the ledger, on disk;
        2. send the request;
        3. write the outcome to raw_calls.jsonl, on disk;
        4. settle the reservation.
    On resume the engine is replayed from the start and each saved attempt is consumed in place
    of a new request, so nothing already answered is sent or billed again and the event log comes
    out identical. hook(point, key) is a test seam for simulating a crash between the steps.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    # identity first: which execution is this directory? (a fresh directory is given a new one)
    # replay_only: rebuild the trajectory from saved responses and stop where they run out. Nothing is
    # reserved, sent or settled, and the ledger is not consulted (guard may be None). Used to report on an
    # execution that was interrupted and not resumed; the stop is recorded as a technical failure.
    execution = bind_execution(run_dir, c.run_id, c.world, execution_id, c.study)
    eid = execution["execution_id"]
    c.execution = execution
    if replay_only:                              # reporting only: the recorded configuration, no providers needed
        try:
            config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise ResumeMismatch(f"{run_dir} has no readable run_config.json ({e})") from None
    else:
        config = build_config(c.world, providers)
        bind_run(run_dir, config)                # refuses a resume under a different configuration
    cid = config["scientific_id"]
    c.config = {k: config.get(k) for k in ("scientific_id", "pairing_id", "study_family_id", "accounting_id")}
    raw_path = run_dir / "raw_calls.jsonl"
    logged = _load_journal(raw_path)
    for recs in logged.values():                 # all checked before any request can be sent
        for rec in recs:
            if rec.get("execution_id") != eid:
                raise ResumeMismatch(f"{rec.get('key')}: a saved attempt belongs to execution {rec.get('execution_id')}, "
                                     f"not to this directory's execution {eid}. Investigate; nothing was sent.")
            if rec.get("config_id") != cid:
                raise ResumeMismatch(f"{rec['key']} attempt {rec['attempt']} was made under another configuration")
    ck_path = run_dir / "checkpoint.json"
    try:
        checkpoints = json.loads(ck_path.read_text()) if ck_path.exists() else {}
    except json.JSONDecodeError:
        raise ResumeMismatch(f"{ck_path} is unreadable. Investigate; nothing was sent.") from None
    for t, ck in checkpoints.items():
        if ck.get("execution_id") != eid:
            raise ResumeMismatch(f"the checkpoint at round {t} belongs to another execution. Investigate; nothing was sent.")
        if ck.get("config_id") != cid:
            raise ResumeMismatch(f"the checkpoint at round {t} was written under another configuration")
    lock = threading.Lock()
    total = {"known": 0.0, "ambiguous": 0.0}     # summed in lab order at each barrier, never in arrival order
    hook = hook or (lambda point, key: None)

    def ask(lab, phase, st, system, user, validate):
        key = f"r{c.round:02d}:{phase}:{lab}"
        replay = list(logged.get(key, []))
        attempts = []

        def one(kind, purpose, user_text):
            n = len(attempts)
            rid = f"{eid}/{c.run_id}:{key}:a{n}"          # execution identity first: never shared between executions
            psha = sha256(system + "\x1f" + user_text)
            if replay_only and not replay:
                raise _NotRun()
            state = None if replay_only else guard.state(rid)
            if replay:
                rec = replay.pop(0)
                if rec["prompt_sha256"] != psha or rec["attempt"] != n:
                    raise ResumeMismatch(f"{key}: logged attempt {rec['attempt']} was made with a different input")
                if rec.get("reservation_id") != rid:
                    raise ResumeMismatch(f"{key}: the saved attempt carries reservation {rec.get('reservation_id')}, "
                                         f"expected {rid}. Investigate; nothing was sent.")
                if replay_only:
                    pass
                elif state is None:
                    raise LedgerIntegrityError(
                        f"{rid}: this execution has a saved response, but the ledger in use has no reservation for it. "
                        "It was paid for under another ledger. Use that ledger; nothing was sent.")
                if state == "open":                  # answered and saved, but the settlement was interrupted
                    guard.settle(rid, rec["charge_status"], rec["cost"], {"recovered_from": str(raw_path)})
                elif state == "charged" and abs(guard.entries[rid]["usd"] - (rec["cost"] or 0.0)) > 1e-12:
                    raise LedgerIntegrityError(f"{rid}: the ledger and the saved response disagree about the charge.")
            else:
                prov = providers[lab]
                if state == "open":
                    raise UnresolvedLiability(
                        f"{rid}: a request was reserved but no response was saved, so its charge is unknown. "
                        f"Reconcile it (python -m netform.runner.spend reconcile <ledger> '{rid}' <usd>), then resume.")
                if state not in (None, "reconciled"):
                    # settled in the ledger, yet nothing saved here. A response is always saved before its
                    # reservation is settled, so this is not a recovery case: it is an integrity error.
                    raise LedgerIntegrityError(
                        f"{rid}: the ledger says this request was settled ({state}) but this execution has no saved "
                        "record of it. The response journal is missing records. Investigate; nothing was sent.")
                rec = {"key": key, "attempt": n, "kind": kind, "purpose": purpose, "lab": lab, "round": c.round,
                       "phase": phase, "reservation_id": rid, "execution_id": eid, "config_id": cid,
                       "prompt_sha256": psha, "system": system, "user": user_text, "model": prov.label,
                       "pricing": prov.pricing}
                if state == "reconciled":
                    # the one supported case: an operator reconciled an unknown outcome of THIS execution.
                    # It counts as a failed attempt at its true cost; the retry policy continues from here.
                    e = guard.entries[rid]
                    rec.update(ok=False, error="provider outcome unknown after an interruption; reconciled by operator",
                               charge_status="reconciled", cost=e["usd"], reserved_usd=e["reserved"], usage={},
                               request_id=None, response_id=None)
                    _journal(raw_path, rec, lock)
                else:
                    bound = prov.worst_case_usd(system, user_text)
                    guard.reserve(rid, bound, ref=c.run_id, pricing=prov.pricing, execution_id=eid, journal=raw_path,
                                  config_id=cid)
                    rec["reserved_usd"] = bound
                    hook("after_reserve", key)
                    try:
                        res = prov.complete(system, user_text, {"lab": lab, "round": c.round, "phase": phase,
                                                                "state": st, "attempt": n, "kind": kind})
                        text = res.text.encode("utf-8", "replace").decode("utf-8")   # never a lone surrogate
                        rec.update(ok=True, text=text, cost=res.cost, charge_status="charged", usage=res.usage,
                                   request_id=res.request_id, response_id=res.response_id)
                    except PreSubmitError as e:
                        rec.update(ok=False, error=str(e)[:500], cost=0.0, charge_status="zero", usage={},
                                   request_id=None, response_id=None)
                    except TransportError as e:      # anything not known to be free is treated as possibly billed
                        rec.update(ok=False, error=str(e)[:500], cost=None, charge_status="ambiguous", usage={},
                                   request_id=None, response_id=None)
                    hook("after_return", key)
                    _journal(raw_path, rec, lock)
                    hook("after_journal", key)
                    guard.settle(rid, rec["charge_status"], rec["cost"])
            attempts.append(rec)
            return rec

        def call(kind, user_text):
            for i in range(1 + MAX_TRANSPORT_RETRIES):
                rec = one(kind if i == 0 else "retry", kind, user_text)
                if rec["ok"]:
                    return rec
            return None

        def check(rec):
            obj = prompts.parse_json(rec["text"])
            ok, errs = validate(obj) if obj is not None else (None, ["no JSON object found in the response"])
            rec["schema_errors"] = errs
            return ok, errs

        try:
            rec = call("call", user)
            if rec is None:
                return _Failure("transport", "no response after the permitted retries"), attempts
            ok, errs = check(rec)
            for _ in range(MAX_REPAIRS if errs else 0):
                rec = call("repair", prompts.repair_prompt(user, rec["text"], errs))
                if rec is None:
                    return _Failure("transport", "no response to the repair request"), attempts
                ok, errs = check(rec)
            if errs:
                return _Failure("schema", "; ".join(errs)[:500]), attempts
            return ok, attempts
        except BudgetStop as e:
            return _Failure("budget_stop", str(e)), attempts
        except _NotRun:
            return _Failure("interrupted_not_resumed", "no saved response: the execution stopped here and was not resumed"), attempts

    def phase(t, name):
        sts = c.inputs(t, name)
        jobs = {}
        for lab in c.world.labs:        # every prompt is rendered before any request is submitted
            st = sts[lab]
            validate = c.validate_research if name == "research" else (lambda o, lab=lab: c.validate_publication(lab, o))
            jobs[lab] = (lab, name, json.loads(canonical(st)), prompts.system_prompt(st), prompts.user_prompt(st), validate)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {lab: ex.submit(ask, *jobs[lab]) for lab in c.world.labs}
            results = {lab: futs[lab].result() for lab in c.world.labs}     # the barrier
        failed = {}
        for lab in c.world.labs:        # logged in lab order: not an order of influence
            res, attempts = results[lab]
            for a in attempts:
                ref = f"{c.run_id}:r{t:02d}:{name}:{lab}:a{a['attempt']}"
                if a["cost"] is None:
                    total["ambiguous"] += a["reserved_usd"]
                else:
                    total["known"] += a["cost"]
                if not a["ok"]:
                    c.emit(t, name, "request_failed", {
                        "lab": lab, "request_phase": name, "error_category": "transport", "attempt": a["attempt"],
                        "request_ref": ref, "charge_status": a["charge_status"], "billed_usd": a["cost"],
                        "liability_held_usd": a["reserved_usd"] if a["cost"] is None else None}, lab)
                    continue
                c.emit(t, name, "usage_recorded", {
                    "lab": lab, "request_phase": name, "attempt": a["attempt"], "attempt_kind": a["kind"],
                    "request_ref": ref, "provider_request_id": a.get("request_id"),
                    "provider_response_id": a.get("response_id"), "usage": a.get("usage", {}),
                    "pricing_snapshot": a.get("pricing"), "billed_estimate_usd": a["cost"]}, lab)
                if a.get("schema_errors"):
                    c.emit(t, name, "request_failed", {"lab": lab, "request_phase": name, "error_category": "schema",
                                                       "attempt": a["attempt"], "request_ref": ref,
                                                       "charge_status": "charged", "billed_usd": a["cost"],
                                                       "validation_errors": a["schema_errors"]}, lab)
                elif a["purpose"] == "repair":
                    c.emit(t, name, "request_repaired", {"lab": lab, "request_phase": name, "error_category": "schema",
                                                         "attempt": a["attempt"], "request_ref": ref}, lab)
            if isinstance(res, _Failure):
                failed[lab] = res
        if failed:
            cats = sorted({f.category for f in failed.values()})
            c.fail(name, sorted(failed), "+".join(cats), {lab: f.detail for lab, f in failed.items()}, total["known"])
            return None
        return {lab: results[lab][0] for lab in c.world.labs}

    for t in range(1, c.P.rounds + 1):
        c.deliver(t)
        choices = phase(t, "research")
        if choices is None:
            break
        c.commit_research(t, choices, {lab: f"{c.run_id}:r{t:02d}:research:{lab}" for lab in c.world.labs})
        pubs = phase(t, "publication")
        if pubs is None:
            break
        c.commit_publication(t, pubs)
        h = sha256("\n".join(canonical(e) for e in c.events))
        if str(t) in checkpoints and checkpoints[str(t)]["events_sha256"] != h:
            raise ResumeMismatch(f"replayed events differ from the checkpoint at round {t}")
        checkpoints[str(t)] = {"events": len(c.events), "events_sha256": h, "cost_usd": total["known"], "config_id": cid,
                               "execution_id": eid}
        write_atomic(ck_path, json.dumps(checkpoints, indent=1))
        if stop_after == t:           # test hook: simulate the process dying after a checkpoint
            return total["known"]
    if c.status == "running":
        c.finish(total["known"])
    c.accounting = {"known_charges_usd": total["known"], "ambiguous_liability_usd": total["ambiguous"],
                    "reconciliation_required": total["ambiguous"] > 0,
                    "note": "ambiguous = requests that may have been billed; held at their full reserved amount"}
    return total["known"]


# ---------------------------------------------------------------------------------------------
# writing a run to disk
# ---------------------------------------------------------------------------------------------
def events_text(events):
    return "".join(canonical(e) + "\n" for e in events)


def write_run(c: Community, run_dir: Path, cost=None, notes=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    text = events_text(c.events)
    (run_dir / "events.jsonl").write_text(text, encoding="utf-8")
    with (run_dir / "inputs.jsonl").open("w", encoding="utf-8") as f:
        for row in c.inputs_log:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    w, P = c.world, c.P
    last = c.events[-1]
    manifest = {
        "schema_version": SCHEMA_VERSION, "run_id": c.run_id, "data_kind": c.data_kind,
        "condition": P.condition, "status": c.status, "rounds": P.rounds,
        "completed_rounds": last["payload"].get("completed_rounds", 0),
        "seed_namespace": w.namespace, "seed_index": w.index, "environmental_seed": w.seed,
        "labs": c.roster,
        "task": {"batch_size": P.batch, "actual_state": P.state, "delta": P.delta,
                 "known_method": w.k_label, "uncertain_method": w.u_label},
        "protocol": P.as_dict(), "protocol_hash": "sha256:" + P.hash(),
        "events_path": "events.jsonl", "events_sha256": sha256(text), "event_count": len(c.events),
        "timing": "synchronous_two_phase",
        "outcome": last["payload"].get("final_round_choice_class", "incomplete: " + str(last["payload"].get("category"))),
        "cost_usd": cost, "audit": {"status": "pending"},
        "execution_id": (c.execution or {}).get("execution_id"), "study": c.study,
        "config": c.config, "accounting": c.accounting,
        "assignments_sha256": sha256(canonical({"model_slots": w.family, "directory": w.directory,
                                                "label_mapping": {"K": w.k_label, "U": w.u_label}})),
        "observer_metadata_not_visible_to_agents": ["model_family", "model_snapshot", "actual_state",
                                                    "known_method", "uncertain_method"],
    }
    if notes:
        manifest["notes"] = notes
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def run_id_for(prefix, world):
    cond = "chosen" if world.protocol.condition == "chosen_sources" else "random"
    return f"{prefix}-{cond}-{world.namespace}-{world.index:04d}"


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------
SYN_FAMILIES = ["synthetic-A"] * 4 + ["synthetic-B"] * 4
BASE_FAMILIES = ["baseline-A"] * 4 + ["baseline-B"] * 4


def fixture_coverage(c: Community):
    """What a showcase fixture must contain so the replay exercises every path."""
    ev = c.events
    by = lambda t: [e for e in ev if e["type"] == t]
    u = [e["payload"]["u_investigators"] for e in by("round_completed")]
    zero = [i for i, x in enumerate(u) if x == 0]
    return {
        "forwarded_attachment": any("forwarded" in e["payload"]["attachment_kinds"].values() for e in by("post_published")),
        "repeated_arrival": any(e["payload"]["arrival"] == "repeated" for e in by("record_delivered")),
        "tied_first_arrival": any(e["payload"]["tied_first_arrivals"] > 1 for e in by("record_delivered")),
        "empty_delivery": any(e["payload"]["empty"] for e in by("post_delivered")),
        "text_only_post": any(e["payload"]["body"] and not e["payload"]["attachment_ids"] for e in by("post_published")),
        "zero_U_round_then_resumption": bool(zero) and any(x > 0 for x in u[zero[0]:]),
        "final_round_has_reading_edges": any(by("round_completed")[-1]["payload"]["reading_adjacency"].values()),
    }


def pick_fixture_index(limit=400):
    """Selection rule for the showcase fixture: the first fixture-namespace index whose scripted
    run covers every item in fixture_coverage. Selected for coverage, and labelled as such."""
    for i in range(1, limit + 1):
        w = World(Protocol(), "fixture", i, SYN_FAMILIES)
        c = run_direct(Community(w, "probe", "synthetic_fixture"), make_agents("synthetic", w))
        if all(fixture_coverage(c).values()):
            return i
    raise SystemExit("no fixture index with full coverage")


def build_fixtures(out: Path):
    from ..agents.fake import FakeProvider
    idx = pick_fixture_index()
    note = ("SYNTHETIC FIXTURE. Scripted agents, no model calls. Seed index chosen as the first one whose run "
            "contains forwarding, duplicate and tied arrivals, empty deliveries, a text-only post, a round "
            "with no lab on the uncertain method followed by a return to it, and a non-empty final network.")
    made = []
    for cond in ("chosen_sources", "random_sources"):
        w = World(Protocol(condition=cond), "fixture", idx, SYN_FAMILIES)
        c = run_direct(Community(w, run_id_for("fixture", w), "synthetic_fixture"), make_agents("synthetic", w))
        made.append(write_run(c, out / c.run_id, notes=note))
    for reading in ("none", "all", "random"):
        w = World(Protocol(), "fixture", idx, BASE_FAMILIES)
        c = run_direct(Community(w, f"baseline-{reading}-fixture-{idx:04d}", "computational_baseline"),
                       make_agents(f"baseline-{reading}", w))
        made.append(write_run(c, out / c.run_id, notes=(
            f"COMPUTATIONAL BASELINE. Rule-based myopic Bayesian labs, reading policy '{reading}', no language "
            "and no model calls. Same environmental seed as the synthetic fixture.")))
    # two technically incomplete runs through the full provider path, with FAKE prices
    ledger = out / "fixture_spend_ledger.jsonl"
    for f in (ledger, Path(str(ledger) + ".lock")):
        f.unlink(missing_ok=True)
    specs = [
        (idx + 1, "fixture-incomplete-publication",
         {(2, "research", "lab-03"): ["presubmit"], (4, "publication", "lab-06"): ["schema"],
          (9, "publication", "lab-02"): ["schema", "schema"]},
         "A refused request is retried in round 2, a schema error is repaired in round 4, and the run stops in "
         "round 9, publication phase, because one lab's response was still invalid after the single permitted repair."),
        (idx + 2, "fixture-incomplete-research",
         {(3, "publication", "lab-04"): ["timeout_billed"], (6, "research", "lab-07"): ["timeout_accepted"] * 3},
         "One request times out after the fake provider billed it (round 3; retried; liability kept as ambiguous). "
         "The run stops in round 6, research phase, after three timeouts for one lab: choices were never "
         "committed for that round, so no experiment ran."),
    ]
    for i, name, faults, story in specs:
        w = World(Protocol(), "fixture", i, SYN_FAMILIES)
        rid = f"{name}-{i:04d}"
        agents = make_agents("synthetic", w)
        provs = {lab: FakeProvider(agents[lab], faults) for lab in w.labs}
        c = Community(w, rid, "synthetic_fixture")
        d = out / rid
        if d.exists():
            for f in d.iterdir():           # a fixture is rebuilt from nothing every time
                f.unlink()
        with SpendGuard(10.0, "fixture", ledger) as guard:
            # a fixed, obviously synthetic execution identity keeps the fixture reproducible
            cost = run_provider(c, provs, d, guard, execution_id=f"fixture-execution-{rid}")
        made.append(write_run(c, d, cost=cost, notes=(
            "SYNTHETIC FIXTURE of a technical failure. Scripted agents behind a fake provider with injected "
            "faults and FAKE prices; no model calls and no money spent. " + story)))
    return idx, made


# ---------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fixtures")
    b = sub.add_parser("baseline")
    b.add_argument("--reading", choices=["none", "all", "random"], required=True)
    b.add_argument("--namespace", default="dev")
    b.add_argument("--index", type=int, default=1)
    b.add_argument("--state", default="better")
    b.add_argument("--delta", type=float, default=Protocol.delta)
    b.add_argument("--out", default=str(ROOT / "runs"))
    m = sub.add_parser("llm")
    m.add_argument("--roster", default="terra:4,sonnet:4")
    m.add_argument("--namespace", default="dev", choices=["dev", "core", "fixture"])
    m.add_argument("--provider", default="llm", choices=["llm", "fake"],
                   help="fake = scripted agents behind the fake provider (FAKE prices, no network): for testing this entry point")
    m.add_argument("--ledger", default=None, help="spending ledger (default: the project ledger)")
    m.add_argument("--project-cap", type=float, default=None)
    m.add_argument("--resume", default=None, metavar="RUN_DIR",
                   help="continue the execution in this directory; without it every start is a new execution")
    m.add_argument("--index", type=int, required=True)
    m.add_argument("--condition", default="chosen_sources", choices=["chosen_sources", "random_sources"])
    m.add_argument("--effort", default="low")
    m.add_argument("--max-output-tokens", type=int, default=16000)
    m.add_argument("--budget", type=float, required=True, help="hard cap in USD for this allocation")
    m.add_argument("--allocation", default="development")
    m.add_argument("--workers", type=int, default=8)
    m.add_argument("--smoke", action="store_true", help="one research request for lab-01; print the RAW payload")
    m.add_argument("--confirm-paid", action="store_true", help="required: this command spends money")
    m.add_argument("--out", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)

    if a.cmd == "fixtures":
        idx, made = build_fixtures(ROOT / "fixtures" / "runs")
        print(f"fixture seed index {idx}")
        for mf in made:
            print(f"  {mf['run_id']:42s} {mf['data_kind']:22s} {mf['status']:10s} {mf['event_count']:5d} events  {mf['outcome']}")
        return
    if a.cmd == "baseline":
        w = World(Protocol(state=a.state, delta=a.delta), a.namespace, a.index, BASE_FAMILIES)
        c = run_direct(Community(w, f"baseline-{a.reading}-{a.namespace}-{a.index:04d}", "computational_baseline"),
                       make_agents(f"baseline-{a.reading}", w))
        mf = write_run(c, Path(a.out) / c.run_id)
        print(mf["run_id"], mf["outcome"])
        return
    # ---- provider path (the only one that can spend) ----
    import uuid
    from .spend import PROJECT_CAP
    fake = a.provider == "fake"
    if not fake and not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. Re-run with --confirm-paid after review.")
    if fake and a.namespace != "fixture":
        raise SystemExit("refusing: the fake provider runs only on fixture seeds (--namespace fixture).")
    if not fake and a.namespace == "fixture":
        raise SystemExit("refusing: fixture seeds are for scripted agents, not models.")
    if fake:
        from ..agents.fake import FakeProvider
        w = World(Protocol(condition=a.condition), a.namespace, a.index, SYN_FAMILIES)
        agents = make_agents("synthetic", w)
        provs = {lab: FakeProvider(agents[lab], effort=a.effort, max_output_tokens=a.max_output_tokens) for lab in w.labs}
        kind, prefix = "synthetic_fixture", "fake"
    else:
        from ..agents.llm import LLMProvider, roster_families
        w = World(Protocol(condition=a.condition), a.namespace, a.index, roster_families(a.roster))
        provs = {lab: LLMProvider(w.family[lab], a.effort, a.max_output_tokens) for lab in w.labs}
        kind, prefix = "recorded_agent_run", "llm"
    if a.namespace == "core":       # the held-out seeds open only for exactly the frozen configuration
        try:
            check_freeze(build_config(w, provs), a.condition, a.index)
        except FreezeError as e:
            raise SystemExit(f"refusing: {e}")
    roster = [{"id": lab, "model_family": w.family[lab], "model_snapshot": provs[lab].model} for lab in w.labs]
    hook = _test_crash_hook() if fake else None
    journal.FULL_SYNC = not fake        # real money: make every journal write reach the disk itself
    # One accounting authority: the ledger is locked for as long as this process runs. Opening it
    # validates it and repairs a torn tail, or refuses.
    try:
        guard = SpendGuard(a.budget, a.allocation, a.ledger or PROJECT_LEDGER, a.project_cap or PROJECT_CAP)
    except journal.JournalCorrupt as e:
        raise SystemExit(f"refusing: the spending ledger is damaged. {e}")
    with guard:
        preflight(guard)
        try:
            if a.resume:
                d = Path(a.resume)
                ex = read_execution(d)          # the identity comes from the directory, never from the arguments
                bind_execution(d, ex.get("run_id"), w)
            else:                               # every start without --resume is a new execution
                eid = uuid.uuid4().hex
                rid = f"{run_id_for(prefix, w)}{'-smoke' if a.smoke else ''}-{eid[:8]}"
                d = Path(a.out) / rid
                ex = bind_execution(d, rid, w, eid)
            c = Community(w, ex["run_id"], kind, roster=roster)
            if a.smoke:
                smoke(c, provs["lab-01"], guard, d, hook)
                return
            cost = run_provider(c, provs, d, guard, a.workers, hook=hook)
        except (ExecutionMismatch, ResumeMismatch, LedgerIntegrityError, journal.JournalCorrupt) as e:
            raise SystemExit(f"refusing (identity or integrity problem: investigate, do not reconcile): {e}")
        except ConfigMismatch as e:
            raise SystemExit(f"refusing: {e}")
        except UnresolvedLiability as e:
            raise SystemExit(f"refusing (unknown provider outcome: reconcile): {e}")
    mf = write_run(c, d, cost=cost)
    print(f"{mf['run_id']} execution {mf['execution_id']} {mf['status']} {mf['outcome']} ${cost:.4f}\nrun directory: {d}")


def preflight(guard):
    """Recovery order before anything may be sent (policy step 7 in runner/spend.py):
    saved responses settle their own reservations; identity mismatches stop for investigation;
    whatever is still open has an unknown outcome and stops for reconciliation."""
    try:
        rep = guard.recover()
    except LedgerIntegrityError as e:
        raise SystemExit(f"refusing (identity or integrity problem: investigate, do not reconcile): {e}")
    except journal.JournalCorrupt as e:
        raise SystemExit(f"refusing: a response journal is damaged. {e}")
    if rep["recovered"]:
        print(f"recovered {len(rep['recovered'])} reservation(s) from saved responses; no operator action needed:")
        for r in rep["recovered"]:
            print(f"  settled {r}")
    if rep["unknown"]:
        raise SystemExit("refusing (unknown provider outcome: reconcile): these requests were reserved but no response "
                         "was saved, so their charges are unknown. Look each one up with the provider, then\n  "
                         + "\n  ".join(f"python -m netform.runner.spend reconcile {guard.path} '{r}' <usd>" for r in rep["unknown"]))
    held = guard.ambiguous_ids()
    if held:
        print(f"note: {len(held)} request(s) with a recorded timeout are held as liability "
              f"(${guard.ambiguous:.4f} in this allocation) until reconciled. They do not block this start.")
    return rep


def _test_crash_hook():
    """Fake-provider runs only: NETFORM_TEST_CRASH='point|key[|seconds]' kills the process at that point,
    so the real entry point can be tested across a crash. Ignored for real providers."""
    spec = os.environ.get("NETFORM_TEST_CRASH")
    if not spec:
        return None
    point, key, *rest = spec.split("|")
    wait = float(rest[0]) if rest else 0.0     # optional: let the other labs' requests in the phase finish first

    def hook(p, k):
        if p == point and k == key:
            import time as _t
            _t.sleep(wait)
            os._exit(70)        # no cleanup, no flush: as close to a kill as a test can get
    return hook


def smoke(c, prov, guard, run_dir, hook=None):
    """One research request for lab-01, as its own execution, through the same steps as a run:
    reserve, send, save to smoke_calls.jsonl, settle. Prints the RAW payload and the output-token
    headroom (institute_sim rule 3). If it is interrupted after the response was saved, the next
    start of any paid command settles it from the saved response (preflight); if before, the
    reservation stays open and blocks until reconciled. Calling smoke() again on the same directory
    never sends a second request: it reports the saved one, or stops."""
    hook = hook or (lambda point, key: None)
    ex = bind_execution(run_dir, c.run_id, c.world)
    eid = ex["execution_id"]
    path = run_dir / "smoke_calls.jsonl"
    rid = f"{eid}/{c.run_id}:smoke:a0"
    saved = next((r for r in journal.open_journal(path) if not journal.is_recovery(r) and r.get("reservation_id") == rid), None)
    state = guard.state(rid)
    if saved is not None:
        if saved.get("execution_id") != eid:
            raise LedgerIntegrityError(f"{rid}: the saved smoke record belongs to another execution")
        if state == "open":
            guard.settle(rid, saved["charge_status"], saved["cost"], {"recovered_from": str(path)})
        rec = saved
    elif state == "open":
        raise UnresolvedLiability(f"{rid}: the smoke request was reserved but no response was saved. Reconcile it first.")
    elif state is not None:
        raise LedgerIntegrityError(f"{rid}: settled in the ledger ({state}) but no saved smoke record. Investigate.")
    else:
        c.deliver(1)
        st = c.inputs(1, "research")["lab-01"]
        sy, us = prompts.system_prompt(st), prompts.user_prompt(st)
        bound = prov.worst_case_usd(sy, us)
        guard.reserve(rid, bound, ref=c.run_id, pricing=prov.pricing, execution_id=eid, journal=path)
        rec = {"key": "smoke", "attempt": 0, "reservation_id": rid, "execution_id": eid, "reserved_usd": bound,
               "system": sy, "user": us, "model": prov.label, "pricing": prov.pricing}
        hook("smoke_after_reserve", "smoke")
        try:
            res = prov.complete(sy, us, {"lab": "lab-01", "round": 1, "phase": "research", "state": json.loads(canonical(st)),
                                         "attempt": 0, "kind": "call"})
            rec.update(ok=True, text=res.text, cost=res.cost, charge_status="charged", usage=res.usage,
                       request_id=res.request_id, response_id=res.response_id)
        except PreSubmitError as e:
            rec.update(ok=False, error=str(e)[:500], cost=0.0, charge_status="zero")
        except TransportError as e:
            rec.update(ok=False, error=str(e)[:500], cost=None, charge_status="ambiguous")
        journal.append(path, rec)
        hook("smoke_after_journal", "smoke")
        guard.settle(rid, rec["charge_status"], rec["cost"])
    if rec["ok"]:
        print("RAW PAYLOAD:\n" + str(rec["usage"].get("raw", rec["text"])))
        print(f"\noutput tokens {rec['usage'].get('output_tokens')} of cap {prov.max_output_tokens}; cost ${rec['cost']:.5f}")
    else:
        print(f"smoke request failed ({rec['charge_status']}): {rec['error']}")
    return rec


if __name__ == "__main__":
    main()
