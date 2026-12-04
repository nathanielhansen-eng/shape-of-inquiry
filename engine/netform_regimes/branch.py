"""branch.py: rescue branches from the saved universal community of one world (see branch_rules.py).

    P=../../.venv/bin/python                              # run from testbed/swarm/
    $P -m netform_regimes.branch plan                     # write study/rescue_plan.DRAFT.json     free
    $P -m netform_regimes.branch prompts                  # write RESCUE_PROMPTS.md (fixture data)  free
    $P -m netform_regimes.branch fixture                  # fixture base + four scripted branches   free
    $P -m netform_regimes.branch reference                # posterior-greedy reference, Monte Carlo free
    $P -m netform_regimes.branch report --phase fixture --out netform_regimes/rescue_fixtures
    $P -m netform_regimes.branch freeze ...               # NOT RUN
    $P -m netform_regimes.branch smoke  ...               # NOT RUN. Two paid requests on FIXTURE data
    $P -m netform_regimes.branch launch ...               # NOT RUN. Refuses without a freeze and --confirm-paid

A branch is a NEW execution in a new folder. Its first BRANCH_AFTER rounds are the base run's saved replies,
returned by BranchProvider without any request leaving the machine and at zero charge; each is accepted only if
the prompt the engine has just rendered is byte-for-byte the prompt the base run sent. From the next round the
branch's rule applies and requests go to the models. The base run's folder is only read.

The pilot's own modules (regimes.py, audit.py, pilot.py) are imported unchanged; this file, branch_rules.py and
branch_audit.py are additive.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

from netform.agents import prompts as PR
from netform.engine.community import EngineError
from netform.engine.world import canonical, sha256, stream
from netform.runner import journal
from netform.runner.base import PreSubmitError, ProviderResult, TransportError
from netform.runner.config import bind_execution, build_config, read_execution, source_hashes, write_atomic
from netform.runner.run import run_provider, write_run

from . import branch_rules as BR
from . import pilot
from . import regimes as R

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "study"
STUDY_ID = "shape-of-inquiry-regimes-rescue/v1"
PLAN_VERSION = "rescue-plan/1"
BASE = {"pilot": {"world_index": 504, "arm": "universal", "dir": ROOT / "runs"},
        "fixture": {"world_index": 901, "arm": "universal", "dir": None}}          # fixture base lives beside its branches
ALLOCATION = {"pilot": "soi-regimes-rescue", "fixture": "regimes-rescue-fixture"}
OWN_SOURCES = pilot.OWN_SOURCES + ["../netform_regimes/branch_rules.py", "../netform_regimes/branch_audit.py",
                                   "../netform_regimes/branch.py", "../netform_regimes/_derived_branch_audit.py"]


class BranchError(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# the base run and the branch point
# ---------------------------------------------------------------------------------------------
def base_dir(phase, out):
    b = BASE[phase]
    root = Path(out) if phase == "fixture" else b["dir"]
    return pilot.row_dir(root, phase, b["world_index"], b["arm"])


def read_base(d):
    """What a branch needs from the base run. Refuses unless the base is complete and audited, and unless every
    request of the rounds up to the branch point was answered validly on its single attempt."""
    d = Path(d)
    m = json.loads((d / "manifest.json").read_text())
    if m.get("status") != "complete" or (m.get("audit") or {}).get("status") != "audited":
        raise BranchError(f"{d} is not a complete, audited run")
    etext, rtext = (d / "events.jsonl").read_text(), (d / "raw_calls.jsonl").read_text()
    events = [json.loads(x) for x in etext.splitlines()]
    saved = {}
    for line in rtext.splitlines():
        if not line.strip() or "journal_recovery" in line:
            continue
        r = json.loads(line)
        if r["round"] > BR.BRANCH_AFTER:
            continue
        key = (r["round"], r["phase"], r["lab"])
        if key in saved or not r.get("ok") or r.get("schema_errors") or r["attempt"] != 0:
            raise BranchError(f"{d}: {key} was not a single valid first reply; this run cannot be branched as it stands")
        saved[key] = r
    labs = [x["id"] for x in m["labs"]]
    want = {(t, ph, lab) for t in range(1, BR.BRANCH_AFTER + 1) for ph in ("research", "publication") for lab in labs}
    if set(saved) != want:
        raise BranchError(f"{d}: saved replies do not cover rounds 1 to {BR.BRANCH_AFTER}")
    counts = {x: 0 for x in PR.METHOD_LABELS}
    for e in events:
        if e["type"] == "experiment_chosen" and e["round"] == BR.BRANCH_AFTER:
            counts[e["payload"]["displayed_method"]] += 1
    return {"manifest": m, "saved": saved, "round_counts": counts,
            "identity": {"run_id": m["run_id"], "execution_id": m["execution_id"], "events_sha256": sha256(etext),
                         "raw_calls_sha256": sha256(rtext), "world_index": m["study"]["world_index"], "arm": m["study"]["arm"],
                         "environmental_seed": m["environmental_seed"], "u_label": m["task"]["uncertain_method"]}}


def base_world(phase, base, rounds):
    i = base["identity"]
    return pilot.make_world(phase, i["world_index"], "universal", i["u_label"], rounds=rounds)


class BranchCommunity(R.RegimeCommunity):
    """The universal community with a rule that takes effect at a stated round. Protocol.condition stays
    "imposed_all"; what a lab is shown is decided by the rule (branch_rules.condition_key, extra_state)."""

    def __init__(self, world, run_id, data_kind, rule, **kw):
        self.rule = rule
        super().__init__(world, run_id, data_kind, **kw)

    def _choice(self, lab, r):
        return self.world.display(self.labs[lab].choices[r - 1])

    def state(self, lab, phase):
        st = super().state(lab, phase)
        st["condition"] = BR.condition_key(self.rule, lab, self.round)
        st.update(BR.extra_state(self.rule, lab, self.round, phase, self._choice, self.world.labs))
        return st

    def commit_research(self, t, choices, request_ids=None):
        for lab in self.world.labs:
            want = BR.assigned_choice(self.rule, lab, t)
            if want is not None and (choices.get(lab) or {}).get("experiment") != want:
                raise EngineError(f"{lab}: round {t} is assigned {want}; a different choice reached the commit")
        return super().commit_research(t, choices, request_ids)

    def commit_publication(self, t, responses):
        # The regime community's commit, with the schedule taken from the branch rule.
        if t != self.round:
            raise EngineError("commit_publication() out of order")
        w, P = self.world, self.P
        clean = {}
        for lab in w.labs:
            ok, errs = self.validate_publication(lab, responses.get(lab))
            if errs:
                raise EngineError(f"{lab}: {errs}")
            clean[lab] = ok
        for lab in w.labs:
            L, r = self.labs[lab], clean[lab]
            att = r["post"]["attachment_ids"]
            post = {"post_id": w.post_id(lab, t), "author": lab, "round": t, "body": r["post"]["body"],
                    "attachment_ids": att, "empty": not r["post"]["body"].strip() and not att}
            self.posts[(lab, t)] = post
            self.emit(t, "publication", "post_published",
                      {**post, "attachment_kinds": {a: "original" if self.records[a]["origin_lab"] == lab
                                                    else "forwarded" for a in att}}, lab)
            L.notebook = r["notebook"]
            self.emit(t, "publication", "notebook_updated",
                      {"lab": lab, "text": L.notebook, "sha256": sha256(L.notebook), "visibility": "observer_only"}, lab)
        for lab in w.labs:
            L = self.labs[lab]
            L.next_sources = BR.scheduled_sources(self.rule, lab, t, w.labs, P.rounds)
            self.emit(t, "schedule", "sources_selected",
                      {"receiver": lab, "effective_round": t + 1, "final_round": t == P.rounds,
                       "assignment": f"branch_{self.rule['kind']}", "source_ids": list(L.next_sources)}, lab)
        self.emit(t, "schedule", "round_completed", self.round_summary())


class BranchProvider:
    """Answers a lab's requests in a branch.
        rounds up to the branch point   the base run's saved reply, at no charge, if and only if the prompt is identical
        an assigned research choice     the institute's assignment, at no charge; no model sees a request
        everything else                 the real provider
    Its description, prices and reservation bound are the real provider's, so the configuration is the live one."""

    def __init__(self, inner, saved, rule):
        self.inner, self.saved, self.rule = inner, saved, rule
        self.label, self.model, self.pricing, self.paid = inner.label, inner.model, inner.pricing, inner.paid
        self.adapter_sources = list(inner.adapter_sources) + [s for s in OWN_SOURCES if s not in inner.adapter_sources]
        self.dependencies = inner.dependencies
        self.replayed = self.assigned = self.live = 0

    def describe(self):
        return self.inner.describe()

    def worst_case_usd(self, system, user):
        return self.inner.worst_case_usd(system, user)

    def complete(self, system, user, meta):
        t, phase, lab = meta["round"], meta["phase"], meta["lab"]
        if t <= self.rule["branch_after"]:
            rec = self.saved[(t, phase, lab)]
            if meta["attempt"] != 0 or sha256(system + "\x1f" + user) != rec["prompt_sha256"]:
                raise PreSubmitError(f"BRANCH POINT MISMATCH at round {t} {phase} {lab}: the prompt differs from the base "
                                     "run's. Nothing was sent.")
            self.replayed += 1
            return ProviderResult(rec["text"], 0.0, {"replayed_from": rec["reservation_id"],
                                                     "original_request_id": rec.get("request_id"), "input_tokens": 0,
                                                     "output_tokens": 0, "cached_input_tokens": 0, "cache_write_tokens": 0})
        want = BR.assigned_choice(self.rule, lab, t)
        if want is not None and phase == "research":
            self.assigned += 1
            return ProviderResult(json.dumps({"experiment": want}), 0.0,
                                  {"institute_assignment": True, "input_tokens": 0, "output_tokens": 0,
                                   "cached_input_tokens": 0, "cache_write_tokens": 0})
        self.live += 1
        return self.inner.complete(system, user, meta)


def drive_to_branch_point(c, saved):
    """Advance a community through the saved rounds without any provider, checking every rendered prompt against
    the base run's. Leaves it delivered into the first branch round with that round's research inputs fixed, and
    returns those inputs."""
    for t in range(1, BR.BRANCH_AFTER + 1):
        c.deliver(t)
        for phase in ("research", "publication"):
            sts = c.inputs(t, phase)
            got = {}
            for lab in c.world.labs:
                rec = saved[(t, phase, lab)]
                if sha256(PR.system_prompt(sts[lab]) + "\x1f" + PR.user_prompt(sts[lab])) != rec["prompt_sha256"]:
                    raise BranchError(f"branch point mismatch at round {t} {phase} {lab}")
                obj = PR.parse_json(rec["text"])
                ok, errs = c.validate_research(obj) if phase == "research" else c.validate_publication(lab, obj)
                if errs:
                    raise BranchError(f"saved reply of round {t} {phase} {lab} no longer validates: {errs}")
                got[lab] = ok
            (c.commit_research if phase == "research" else c.commit_publication)(t, got)
    c.deliver(BR.BRANCH_AFTER + 1)
    return c.inputs(BR.BRANCH_AFTER + 1, "research")


# ---------------------------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------------------------
def build_plan(phase, out=None, rounds=None):
    rounds = rounds or pilot.PROTOCOL["rounds"]
    base = read_base(base_dir(phase, out))
    if base["manifest"]["rounds"] != rounds:
        raise BranchError("the base run's horizon differs from the branch's")
    i = base["identity"]
    labs = [x["id"] for x in base["manifest"]["labs"]]
    rules = {k: BR.make_rule(k, i["environmental_seed"], labs, base["round_counts"]) for k in BR.KINDS}
    BR.install(rules["protected"])
    order = list(BR.KINDS)
    stream(BR.BRANCH_VERSION, "branch-order", i["environmental_seed"]).shuffle(order)
    body = {"plan_version": PLAN_VERSION, "study_id": STUDY_ID, "phase": phase, "branch_version": BR.BRANCH_VERSION,
            "base": i, "base_round_counts": base["round_counts"], "rounds": rounds,
            "protocol": base["manifest"]["protocol"], "model_slots": {x["id"]: x["model_family"] for x in base["manifest"]["labs"]},
            "settings": pilot.SETTINGS, "rules": rules,
            "declared": {
                "branch_point": f"after round {BR.BRANCH_AFTER}: rounds 1 to {BR.BRANCH_AFTER} are the base run's saved replies, "
                                "accepted only when the rendered prompt is identical to the one the base run sent",
                "horizon": "unchanged; one batch per lab per round; an intervention changes which method a batch tests",
                "protected_lab": "first lab of a keyed shuffle, key (regimes-branch/1, protected-lab, seed)",
                "assigned_method": "the method no lab chose in the last base round",
                "bonus": "flat, undivided, independent of the experiment's result; none on an even split; "
                         "recorded apart from the experimental score",
                "ring": "the world's recorded ring; applies to deliveries from round 7; ledgers keep every record",
                "order": "keyed shuffle of the four branches, key (regimes-branch/1, branch-order, seed)",
                "repetitions": "one run per branch"},
            "rows": [{"position": n + 1, "branch": k} for n, k in enumerate(order)],
            "instruction_texts": BR.texts(rules["protected"]),
            "prompt_templates_sha256": PR.templates_hash(),
            "source_sha256": source_hashes(["engine/world.py", "engine/community.py", "agents/prompts.py", "runner/run.py",
                                            "runner/config.py", "runner/spend.py", "analysis/audit.py"] + OWN_SOURCES)}
    return {**body, "plan_hash": sha256(canonical(body))}, base


def branch_dir(out, phase, plan, kind):
    return Path(out) / phase / f"world-{plan['base']['world_index']:04d}" / f"branch-{kind}"


def study_meta(plan, kind, w):
    return {"study_id": plan["study_id"], "phase": plan["phase"], "plan_hash": plan["plan_hash"],
            "world_index": plan["base"]["world_index"], "arm": f"branch-{kind}", "branch": kind,
            "branch_rule": plan["rules"][kind], "base": plan["base"],
            "reading_policy": w.protocol.condition, "assigned_state": w.protocol.state, "delta": w.protocol.delta}


def execute(plan, base, kind, make_inner, guard, out, data_kind, resume=False, gate=None, workers=8, stop_after=None):
    """Run or resume the one execution of a branch. make_inner(world) -> {lab: real provider}."""
    from .branch_audit import audit_run
    if kind not in plan["rules"]:
        raise BranchError(f"no branch {kind!r} in the plan")
    rule = plan["rules"][kind]
    BR.install(plan["rules"]["protected"])
    w = base_world(plan["phase"], base, plan["rounds"])
    if {lab: w.family[lab] for lab in w.labs} != plan["model_slots"] or w.seed != plan["base"]["environmental_seed"]:
        raise BranchError("the generated world differs from the base run's")
    # the branch point is checked offline, in full, before anything can be reserved or sent
    drive_to_branch_point(BranchCommunity(w, "branch-point-check", data_kind, rule, log=False), base["saved"])
    d = branch_dir(out, plan["phase"], plan, kind)
    meta = study_meta(plan, kind, w)
    has = (d / "execution.json").exists()
    if has and not resume:
        raise BranchError(f"branch {kind} already has its execution in {d}. A branch is not run twice.")
    if resume and not has:
        raise BranchError(f"nothing to resume in {d}")
    provs = {lab: BranchProvider(p, base["saved"], rule) for lab, p in make_inner(w).items()}
    if gate:
        gate(build_config(w, provs), kind)
    if has:
        ex = read_execution(d)
        bind_execution(d, ex.get("run_id"), w, study=meta)
    else:
        eid = uuid.uuid4().hex
        ex = bind_execution(d, f"rescue-{plan['phase']}-w{plan['base']['world_index']:04d}-{kind}-{eid[:8]}", w, eid, study=meta)
    roster = [{"id": lab, "model_family": w.family[lab], "model_snapshot": provs[lab].model} for lab in w.labs]
    c = BranchCommunity(w, ex["run_id"], data_kind, rule, roster=roster, study=meta)
    cost = run_provider(c, provs, d, guard, workers, stop_after=stop_after)
    if stop_after is not None:
        return c, d, cost, None, provs
    write_run(c, d, cost=cost, notes="SYNTHETIC FIXTURE. Scripted agents behind a fake provider with FAKE prices; no model "
                                     "calls and no money spent." if data_kind == "synthetic_fixture" else None)
    return c, d, cost, audit_run(d, base_dir=base_dir(plan["phase"], out)), provs


# ---------------------------------------------------------------------------------------------
# agents without a model: the fixture's scripted labs, and the posterior-greedy reference
# ---------------------------------------------------------------------------------------------
class ReferenceAgent:
    """Posterior-greedy on the lab's ledger for THIS round's expected points, ties to the uncertain method. Under
    the bonus rule the bonus is added to the method it currently attaches to. It does not plan ahead."""

    def research(self, st):
        import math
        task = st["task"]
        u, k = task["uncertain_method"], task["known_method"]
        tot = st["ledger_totals"][u]
        d = 2 * tot["successes"] - tot["trials"]
        p_hi = 1 / (1 + math.exp(-d * math.log(task["p_high"] / task["p_low"])))
        value = {u: task["batch"] * (p_hi * task["p_high"] + (1 - p_hi) * task["p_low"]), k: task["batch"] * 0.5}
        counts = st.get("last_round_method_counts")
        if counts:
            fewer = BR.neglected_method(counts)
            if fewer:
                value[fewer] += BR.BONUS_POINTS
        return {"experiment": u if value[u] >= value[k] else k}

    def publication(self, st):
        return {"post": {"body": "", "attachment_ids": [st["new_result"]["record_id"]]}, "notebook": ""}


def fake_inner(agent_for):
    from netform.agents.fake import FakeProvider

    def make(w):
        return {lab: FakeProvider(agent_for(w, lab), effort=pilot.SETTINGS["effort"],
                                  max_output_tokens=pilot.SETTINGS["max_output_tokens"]) for lab in w.labs}
    return make


SCRIPTED = fake_inner(lambda w, lab: pilot.ScriptedAgent(w.seed, lab))


def llm_inner(w):
    from netform.agents.llm import LLMProvider
    return {lab: LLMProvider(w.family[lab], pilot.SETTINGS["effort"], pilot.SETTINGS["max_output_tokens"]) for lab in w.labs}


def reference_monte_carlo(n=400_000, seed=20261120, deficit=22, rounds=40):
    """The posterior-greedy reference from the branch point, round by round, with feedback. Outcomes are drawn at
    the task's stated rate for the better method (0.525); no saved world's potential outcomes are used.

    Every lab attaches its new result each round and reception is universal, so at each decision all eight hold the
    same evidence: the branch-point balance plus every B result of earlier rounds. balance = successes - failures."""
    import numpy as np
    rng = np.random.default_rng(seed)
    a, b = BR.WINDOW
    out = {}
    for kind in ("protected", "bonus"):
        bal = np.full(n, -deficit, dtype=np.int64)
        first = np.zeros(n, dtype=np.int64)                 # first round whose decision saw balance >= 0 (0 = never)
        trials_window = np.zeros(n, dtype=np.int64)
        at_withdrawal = None
        prev_on_b = np.zeros(n, dtype=np.int64)             # labs on B in the preceding round (round 5: none)
        for t in range(a, rounds + 1):
            if t == b + 1:
                at_withdrawal = bal >= 0
            fav = bal >= 0
            first = np.where((first == 0) & fav, t, first)
            if kind == "protected" and t <= b:
                on_b = np.where(fav, 8, 1)                  # the assigned lab always; the other seven when favourable
            elif kind == "bonus" and t <= b:
                # value of B this round: 5.25 at best, 4.75 at worst; the bonus goes to whichever was chosen by fewer
                bonus_b, bonus_k = prev_on_b < 4, prev_on_b > 4
                on_b = np.where(bonus_b, 8, np.where(bonus_k, 0, np.where(fav, 8, 0)))
            else:
                on_b = np.where(fav, 8, 0)
            s = rng.binomial(10 * on_b, 0.525)
            bal = bal + 2 * s - 10 * on_b
            if t <= b:
                trials_window += 10 * on_b
            prev_on_b = on_b
        end_b = bal >= 0                                    # what the round after the last would choose
        last_fav = on_b == 8
        se = lambda x: float(np.sqrt(x.mean() * (1 - x.mean()) / n))
        out[kind] = {"runs": n, "evidence_favourable_at_some_decision_by_round_15": float(((first > 0) & (first <= b)).mean()),
                     "evidence_favourable_at_withdrawal": float(at_withdrawal.mean()), "se_withdrawal": se(at_withdrawal),
                     "all_on_better_method_in_round_40": float(last_fav.mean()), "se_round_40": se(last_fav),
                     "evidence_favourable_after_round_40": float(end_b.mean()),
                     "mean_B_trials_in_window": float(trials_window.mean()),
                     "min_B_trials_in_window": int(trials_window.min()), "max_B_trials_in_window": int(trials_window.max())}
    return out


# ---------------------------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------------------------
def summary(out, phase, plan, kind):
    """One scheduled branch, run or not. Experimental successes and bonus points are separate quantities."""
    d = branch_dir(out, phase, plan, kind)
    rule = plan["rules"][kind]
    s = {"branch": kind, "status": "not started", "audit": None, "completed_rounds": 0, "cost_usd": None,
         "labs_on_better_by_round": [], "class_at_round_40": "not ascertained", "better_method_share_rounds_6_to_15": None,
         "better_method_share_rounds_16_to_40": None, "experimental_successes": None, "bonus_points": None, "rule": rule}
    if not (d / "manifest.json").exists():
        if (d / "execution.json").exists():
            s["status"] = "started, not finished"
        return s
    m = json.loads((d / "manifest.json").read_text())
    events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
    done = m["completed_rounds"]
    u = {e["round"]: e["payload"]["u_investigators"] for e in events if e["type"] == "round_completed"}
    chosen = {}
    for e in events:
        if e["type"] == "experiment_chosen":
            chosen[(e["payload"]["lab"], e["round"])] = e["payload"]["displayed_method"]
    labs = [x["id"] for x in m["labs"]]
    share = lambda lo, hi: (sum(u[r] for r in range(lo, hi + 1)) / (8 * (hi - lo + 1))) if done >= hi else None
    bonus = sum(BR.bonus_for(rule, lambda lab, r: chosen[(lab, r)], labs, lab, r)
                for lab in labs for r in range(BR.WINDOW[0], min(done, BR.WINDOW[1]) + 1))
    s.update(status=m["status"], audit=(m.get("audit") or {}).get("status"), completed_rounds=done, cost_usd=m["cost_usd"],
             labs_on_better_by_round=[u[r] for r in range(1, done + 1)],
             better_method_share_rounds_6_to_15=share(*BR.WINDOW), better_method_share_rounds_16_to_40=share(BR.WINDOW[1] + 1, m["rounds"]),
             experimental_successes=sum(e["payload"]["score_increment"] for e in events if e["type"] == "experiment_completed"),
             bonus_points=bonus)
    if done >= m["rounds"]:
        n = u[m["rounds"]]
        s["class_at_round_40"] = "all better (U)" if n == 8 else "all inferior (K)" if n == 0 else "divided"
    if kind == "protected":
        lab = rule["protected_lab"]
        s["protected_lab_results"] = [e["payload"]["record"]["successes"] for e in events if e["type"] == "experiment_completed"
                                      and e["payload"]["record"]["origin_lab"] == lab
                                      and BR.WINDOW[0] <= e["round"] <= BR.WINDOW[1]]
    return s


# ---------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------
def cmd_plan(a):
    plan, _ = build_plan("pilot")
    (STUDY / "rescue_plan.DRAFT.json").write_text(json.dumps(plan, indent=1))
    print("DRAFT rescue plan", plan["plan_hash"])
    print("  base:", plan["base"]["run_id"], "round-5 choices", plan["base_round_counts"])
    print("  order:", [r["branch"] for r in plan["rows"]])
    print("  protected lab:", plan["rules"]["protected"]["protected_lab"], plan["model_slots"][plan["rules"]["protected"]["protected_lab"]],
          "assigned", plan["rules"]["protected"]["assigned_method"])
    print("This is a draft. It unlocks nothing.")


def ensure_fixture_base(out):
    """The fixture's base run: the universal arm of a fixture world, scripted agents, fake prices."""
    from netform.runner.spend import SpendGuard
    out = Path(out)
    if (base_dir("fixture", out) / "manifest.json").exists():
        return
    plan = pilot.build_plan("fixture")
    out.mkdir(parents=True, exist_ok=True)
    (out / "fixture_plan.json").write_text(json.dumps(plan, indent=1))
    with SpendGuard(1000.0, "regimes-fixture", out / "fixture_spend_ledger.jsonl", project_cap=10000.0) as g:
        pilot.execute(plan, BASE["fixture"]["world_index"], "universal", pilot.fake_providers, g, out, "synthetic_fixture")


def cmd_fixture(a):
    from netform.runner.spend import SpendGuard
    out = Path(a.out)
    ensure_fixture_base(out)
    plan, base = build_plan("fixture", out)
    (out / "rescue_fixture_plan.json").write_text(json.dumps(plan, indent=1))
    bad = 0
    with SpendGuard(1000.0, ALLOCATION["fixture"], out / "rescue_fixture_ledger.jsonl", project_cap=10000.0) as guard:
        for row in plan["rows"]:
            c, d, cost, res, provs = execute(plan, base, row["branch"], SCRIPTED, guard, out, "synthetic_fixture")
            n = sum(x["ok"] for x in res["checks"])
            tally = [sum(getattr(p, k) for p in provs.values()) for k in ("replayed", "assigned", "live")]
            print(f"{row['position']} branch {row['branch']:10s} {c.status:9s} audit {res['status']} {n}/{len(res['checks'])}  "
                  f"replayed {tally[0]} assigned {tally[1]} live {tally[2]}  fake cost {cost:.4f}", flush=True)
            bad += res["status"] != "audited" or c.status != "complete"
    print("RESCUE FIXTURES", "ALL AUDITED" if not bad else f"{bad} PROBLEM(S)")
    return 1 if bad else 0


EXCERPT = 2600


def cmd_prompts(a):
    """Exact text of the added paragraphs, and sample requests from the FIXTURE branches (system text complete, user
    state excerpted)."""
    from .branch_audit import _jsonl
    out = Path(a.out)
    plan = json.loads((out / "rescue_fixture_plan.json").read_text())
    BR.install(plan["rules"]["protected"])
    real, _ = build_plan("pilot")
    BR.install(real["rules"]["protected"])
    md = ["# World 504 rescue branches: exact prompts", "",
          "**Model-facing text. The four added paragraphs are new and need Nat's read.** The task text, phase text, state "
          "format and repair text are the pilot's, unchanged.", "",
          f"Template hash with the branch texts registered: `{PR.templates_hash()}`", "",
          "## The added paragraphs, as they will read in world 504", "",
          "Each is appended to the universal paragraph the labs have seen since round 1, which is repeated first for reference.", "",
          "**Universal paragraph (unchanged, rounds 1 to 5 in every branch; all rounds in branch A)**", "", "> " + BR.BASE, ""]
    shown = {"branch_ring": "B. Ring: every lab, rounds 6 to 40",
             "branch_protected_self": "C. Protected exploration: the assigned lab, rounds 6 to 15 (the universal paragraph alone from round 16)",
             "branch_protected_other": "C. Protected exploration: the other seven labs, rounds 6 to 15 (the universal paragraph alone from round 16)",
             "branch_bonus": "D. Bonus: every lab, rounds 6 to 40"}
    for key, title in shown.items():
        md += [f"**{title}**", "", "> ..." + BR.texts(real["rules"]["protected"])[key][len(BR.BASE):], ""]
    md += ["## Requests from the fixture branches", "",
           "Fixture world 901, scripted agents: the wording is exact, the data are not world 504's. In the fixture the "
           "protected lab and assigned method are the fixture's own.", "",
           "Each system text below is complete. Each user text is an EXCERPT: the state is long, so only its first "
           f"{EXCERPT} characters are shown. The complete request is in the named `raw_calls.jsonl` record.", ""]
    BR.install(plan["rules"]["protected"])
    for kind, picks in (("bonus", [(6, "research"), (16, "research")]), ("protected", [(6, "publication")]), ("ring", [(7, "research")])):
        raw = _jsonl(branch_dir(out, "fixture", plan, kind) / "raw_calls.jsonl")
        for t, phase in picks:
            lab = plan["rules"]["protected"]["protected_lab"] if kind == "protected" else "lab-01"
            rec = next(r for r in raw if (r["round"], r["phase"], r["lab"]) == (t, phase, lab))
            cut = len(rec["user"]) > EXCERPT
            where = f"`{branch_dir(out, 'fixture', plan, kind).relative_to(ROOT.parent)}/raw_calls.jsonl`, key `{rec['key']}`"
            md += [f"### Branch {kind}: {phase}, round {t}, {lab}", "", "System (complete):", "", "```", rec["system"], "```", "",
                   (f"User (EXCERPT: first {EXCERPT} of {len(rec['user'])} characters; complete in {where}):" if cut
                    else f"User (complete; also in {where}):"), "", "```",
                   rec["user"][:EXCERPT] + (" ...[EXCERPT ENDS]" if cut else ""), "```", ""]
    (ROOT / "RESCUE_PROMPTS.md").write_text("\n".join(md))
    print("wrote", ROOT / "RESCUE_PROMPTS.md")


def cmd_reference(a):
    res = reference_monte_carlo(a.runs)
    (STUDY / "rescue_reference.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def load_plan(phase, out):
    if phase == "fixture":
        return json.loads((Path(out) / "rescue_fixture_plan.json").read_text())
    f = STUDY / "rescue_frozen.json"
    if not f.exists():
        raise SystemExit("there is no frozen rescue plan (study/rescue_frozen.json); paid results are reported against it")
    return json.loads(f.read_text())["plan"]


def cmd_report(a):
    plan = load_plan(a.phase, a.out)
    rows = [summary(a.out, a.phase, plan, k) for k in BR.KINDS]
    f3 = lambda x: "" if x is None else f"{x:.3f}"
    lines = ["| Branch | Status | Audit | Round 40 | Better-method share, rounds 6-15 | rounds 16-40 | Experimental successes | Bonus points | Cost |",
             "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for s in rows:
        lines.append(f"| {s['branch']} | {s['status']} | {s['audit'] or ''} | {s['class_at_round_40']} | "
                     f"{f3(s['better_method_share_rounds_6_to_15'])} | {f3(s['better_method_share_rounds_16_to_40'])} | "
                     f"{'' if s['experimental_successes'] is None else s['experimental_successes']} | "
                     f"{'' if s['bonus_points'] is None else s['bonus_points']} | {'' if s['cost_usd'] is None else format(s['cost_usd'], '.4f')} |")
    text = "\n".join(lines) + "\n"
    dest = Path(a.out) / a.phase
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "rescue_report.md").write_text(text)
    (dest / "rescue_report.json").write_text(json.dumps({"plan_hash": plan["plan_hash"], "scheduled": len(BR.KINDS), "branches": rows}, indent=1))
    print(text)
    return rows


def frozen_gate(freeze):
    def gate(config, kind):
        if config["scientific_id"] != freeze["configs"].get(kind, {}).get("scientific_id"):
            raise BranchError(f"branch {kind}: this configuration is not the frozen one. Nothing was sent.")
    return gate


def cmd_freeze(a):
    """NOT RUN. Records the reviewed plan and the four live configurations. Builds the model clients; sends nothing."""
    plan, base = build_plan("pilot")
    draft = json.loads((STUDY / "rescue_plan.DRAFT.json").read_text())
    if draft["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("the reviewed draft plan differs from what the code now generates; nothing written")
    f = STUDY / "rescue_frozen.json"
    if f.exists():
        raise SystemExit(f"{f} already exists; a freeze is written once")
    w = base_world("pilot", base, plan["rounds"])
    configs = {}
    for kind in BR.KINDS:
        provs = {lab: BranchProvider(p, base["saved"], plan["rules"][kind]) for lab, p in llm_inner(w).items()}
        cfg = build_config(w, provs)
        configs[kind] = {"scientific_id": cfg["scientific_id"], "scientific": cfg["scientific"]}
    write_atomic(f, json.dumps({"freeze_version": "rescue-freeze/1", "study_id": STUDY_ID, "plan": plan, "configs": configs,
                                "approved_by": a.approved_by, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    print("frozen", plan["plan_hash"])


def row_state(out, phase, plan, kind):
    d = branch_dir(out, phase, plan, kind)
    if (d / "manifest.json").exists():
        m = json.loads((d / "manifest.json").read_text())
        return m.get("status"), (m.get("audit") or {}).get("status")
    return ("started, not finished" if (d / "execution.json").exists() else "not started"), None


def run_stage(freeze, lo, hi, out, open_guard, make_inner, cap, project_cap, headroom, data_kind, log=print):
    """Branches lo..hi of the FROZEN plan, in its order. Every refusal comes before open_guard() is called. Stops at
    the first branch that is not complete and audited, or that leaves an unresolved reservation."""
    plan = freeze["plan"]
    phase = plan["phase"]
    now, base = build_plan(phase, out, plan["rounds"])
    if now["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("the code or the base run no longer generates the frozen plan. Nothing was sent.")
    rows = [r for r in plan["rows"] if lo <= r["position"] <= hi]
    if not rows or lo < 1 or hi > len(plan["rows"]):
        raise SystemExit(f"positions {lo}-{hi} are not rows of the plan. Nothing was sent.")
    for r in plan["rows"]:
        if r["position"] >= lo:
            break
        status, audit = row_state(out, phase, plan, r["branch"])
        if status != "complete" or audit != "audited":
            raise SystemExit(f"position {r['position']} (branch {r['branch']}) is {status}, audit {audit or 'none'}. Branches run "
                             "in order, and every earlier one must be complete and audited. Nothing was sent.")
    with open_guard() as guard:
        if guard.unresolved():
            raise SystemExit(f"the ledger has {len(guard.unresolved())} unresolved reservation(s). Nothing was sent.")
        for r in rows:
            room = min(cap - guard.allocation_liability, project_cap - guard.project_liability)
            if room < headroom:
                log(f"STOP before position {r['position']}: ${room:.2f} of room is under the ${headroom:.2f} headroom", flush=True)
                return 3
            c, d, cost, res, provs = execute(plan, base, r["branch"], make_inner, guard, out, data_kind, gate=frozen_gate(freeze))
            log(f"position {r['position']} branch {r['branch']}: {c.status}, audit {res['status']}, ${cost:.4f}", flush=True)
            if c.status != "complete" or res["status"] != "audited" or guard.unresolved():
                log("STOP: this branch needs a decision before anything further is started", flush=True)
                return 5
    log("STAGE DONE")
    return 0


def cmd_launch(a):
    """NOT RUN."""
    from netform.runner.spend import SpendGuard
    f = STUDY / "rescue_frozen.json"
    if not f.exists():
        raise SystemExit("LOCKED: there is no reviewed freeze (study/rescue_frozen.json). Nothing was sent.")
    if not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. It needs --confirm-paid.")
    lo, hi = (int(x) for x in a.positions.split("-"))
    return run_stage(json.loads(f.read_text()), lo, hi, a.out,
                     lambda: SpendGuard(a.cap, ALLOCATION["pilot"], a.ledger, project_cap=a.project_cap),
                     llm_inner, a.cap, a.project_cap, a.headroom, "recorded_agent_run")


def smoke_stage(make_inner, guard, fixture_out, out, families=None):
    """One request per model family: the round-6 research request of the FIXTURE bonus branch, which carries the
    longest added paragraph and both added state fields. Reserve, send, save, settle; print the RAW reply and the
    output-token headroom. No pilot world is touched, and a repeat on the same folder sends nothing."""
    plan, base = build_plan("fixture", fixture_out)
    w = base_world("fixture", base, plan["rounds"])
    c = BranchCommunity(w, "rescue-smoke", "synthetic_fixture", plan["rules"]["bonus"], log=False)
    sts = drive_to_branch_point(c, base["saved"])
    inner = make_inner(w)
    for fam in families or sorted(set(w.family.values())):
        lab = next(x for x in w.labs if w.family[x] == fam)
        prov, st = inner[lab], sts[lab]
        d = Path(out) / "rescue_smoke" / fam
        ex = bind_execution(d, f"rescue-smoke-{fam}", w)
        path, rid = d / "smoke_calls.jsonl", f"{ex['execution_id']}/rescue-smoke-{fam}:smoke:a0"
        saved = next((r for r in journal.open_journal(path) if not journal.is_recovery(r) and r.get("reservation_id") == rid), None)
        if saved is None:
            if guard.state(rid) is not None:
                raise SystemExit(f"{rid}: reserved but no saved reply. Reconcile it first. Nothing was sent.")
            sy, us = PR.system_prompt(st), PR.user_prompt(st)
            bound = prov.worst_case_usd(sy, us)
            guard.reserve(rid, bound, ref=f"rescue-smoke-{fam}", pricing=prov.pricing, execution_id=ex["execution_id"], journal=path)
            rec = {"key": "smoke", "attempt": 0, "reservation_id": rid, "execution_id": ex["execution_id"], "reserved_usd": bound,
                   "system": sy, "user": us, "model": prov.label, "pricing": prov.pricing, "lab": lab, "round": c.round, "phase": "research"}
            try:
                res = prov.complete(sy, us, {"lab": lab, "round": c.round, "phase": "research", "state": json.loads(canonical(st)),
                                             "attempt": 0, "kind": "call"})
                rec.update(ok=True, text=res.text, cost=res.cost, charge_status="charged", usage=res.usage,
                           request_id=res.request_id, response_id=res.response_id)
            except PreSubmitError as e:
                rec.update(ok=False, error=str(e)[:500], cost=0.0, charge_status="zero")
            except TransportError as e:
                rec.update(ok=False, error=str(e)[:500], cost=None, charge_status="ambiguous")
            journal.append(path, rec)
            guard.settle(rid, rec["charge_status"], rec["cost"])
            saved = rec
        print(f"--- rescue smoke: {fam} ({prov.model}) ---", flush=True)
        if saved["ok"]:
            u = saved.get("usage") or {}
            print("RAW PAYLOAD:\n" + str(u.get("raw", saved["text"])))
            print(f"reply text: {saved['text']!r}")
            print(f"output tokens {u.get('output_tokens')} of cap {prov.max_output_tokens}; input tokens {u.get('input_tokens')}; cost ${saved['cost']:.5f}")
        else:
            print(f"smoke request failed ({saved['charge_status']}): {saved.get('error')}")


def cmd_smoke(a):
    """NOT RUN. Two paid requests, on fixture data."""
    from netform.runner.spend import SpendGuard
    if not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. It needs --confirm-paid.")
    with SpendGuard(a.cap, ALLOCATION["pilot"], a.ledger, project_cap=a.project_cap) as guard:
        if guard.unresolved():
            raise SystemExit(f"the ledger has {len(guard.unresolved())} unresolved reservation(s). Nothing was sent.")
        smoke_stage(llm_inner, guard, a.fixture_out, a.out)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    for name in ("fixture", "prompts"):
        x = sub.add_parser(name)
        x.add_argument("--out", default=str(ROOT / "rescue_fixtures"))
    x = sub.add_parser("reference")
    x.add_argument("--runs", type=int, default=400_000)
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
        else:
            x.add_argument("--fixture-out", default=str(ROOT / "rescue_fixtures"))
        x.add_argument("--cap", type=float, required=True)
        x.add_argument("--project-cap", type=float, required=True)
        x.add_argument("--ledger", default=str(ROOT.parent / "netform" / "spend_ledger.jsonl"))
        x.add_argument("--out", default=str(ROOT / "runs"))
        x.add_argument("--confirm-paid", action="store_true")
    a = ap.parse_args()
    r = {"plan": cmd_plan, "fixture": cmd_fixture, "prompts": cmd_prompts, "reference": cmd_reference, "report": cmd_report,
         "freeze": cmd_freeze, "smoke": cmd_smoke, "launch": cmd_launch}[a.cmd](a)
    return r if isinstance(r, int) else 0


if __name__ == "__main__":
    sys.exit(main())
