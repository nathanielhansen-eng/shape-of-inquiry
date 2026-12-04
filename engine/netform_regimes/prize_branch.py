"""prize_branch.py: a fifth rescue branch from the saved universal community of world 504, the discovery prize.

    From round 6 to the final round every lab is told: after the final round the state is revealed; if the uncertain
    method is the better one, a prize of P points is divided among the labs in proportion to the applications of it
    each lab ran from round 6 on; otherwise no prize. Each lab's state shows its own count and the count for all labs.

The rule is outcome-contingent and divided (after Kitcher 1990's priority rule); the model-facing text does not say
so. Reception stays universal and nothing is withdrawn before the final round.

Additive. branch.py, branch_rules.py and branch_audit.py are imported unchanged; the rescue freeze is not touched.
Two functions of branch_rules (condition_key, extra_state) are wrapped at import so that a rule of kind "prize" is
answered here and every other rule is answered by the original, unchanged. A prize level is its own branch in its
own folder (branch-prize-075), with its own freeze file (study/prize_frozen_075.json) and spend allocation.

    P=../../.venv/bin/python                                         # run from testbed/swarm/
    $P -m netform_regimes.prize_branch fixture --prize 75             # scripted agents, fixture world      free
    $P -m netform_regimes.prize_branch prompts --prize 75             # PRIZE_PROMPTS.md, world 504's text  free
    $P -m netform_regimes.prize_branch freeze  --prize 75 --approved-by NAME
    $P -m netform_regimes.prize_branch smoke   --prize 75 --cap C --project-cap P --confirm-paid   # 2 paid requests
    $P -m netform_regimes.prize_branch launch  --prize 75 --cap C --project-cap P --confirm-paid   # one paid branch
    $P -m netform_regimes.prize_branch report  --prize 75
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

from netform.agents import prompts as PR
from netform.analysis.audit import _jsonl
from netform.contracts.validate import load_run, validate_events, validate_run
from netform.engine.world import canonical, sha256
from netform.runner import journal
from netform.runner.base import PreSubmitError, TransportError
from netform.runner.config import bind_execution, build_config, read_execution, write_atomic
from netform.runner.run import run_provider, write_run

from . import branch as B
from . import branch_audit as BA
from . import branch_rules as BR
from . import regimes as R

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "study"
VERSION = "regimes-prize/1"
STUDY_ID = "shape-of-inquiry-regimes-prize/v1"
ALLOCATION = {"pilot": "soi-regimes-prize", "fixture": "regimes-prize-fixture"}
KEY = "branch_prize"
FIELD = "prize_applications"
PRIZE_TEXT = (
    " This changes the objective stated above. After the final round the state is revealed. If {u}'s success "
    "probability is {hi}, a prize of {p} points is divided among the labs in proportion to the number of {u} "
    "applications each lab ran in rounds {a} to {T}. A lab that ran none receives none of the prize. If {u}'s success "
    "probability is {lo}, no prize is paid. From round {a} to the final round your objective is to maximize your "
    "accumulated experimental successes plus your share of the prize. Your state shows the {u} applications that count "
    "toward the prize under \"prize_applications\": your own count under \"own\" and the count for all labs under "
    "\"all_labs\".")


# The shared-only variant (added after the 75, 150 and 300 runs; their code is kept in
# study/prize_branch_as_run_075_150_300.py.txt). Only the middle of the paragraph differs: a round's applications
# count toward the prize only if the lab attaches that round's record to the post it writes in that round.
SHARED_PRIZE_TEXT = (
    " This changes the objective stated above. After the final round the state is revealed. If {u}'s success "
    "probability is {hi}, a prize of {p} points is divided among the labs in proportion to the number of counted {u} "
    "applications each lab has from rounds {a} to {T}. A round's {u} applications are counted only if the lab "
    "attaches that round's result record to the post it writes in that same round. Applications whose record is not "
    "attached in that round are never counted. A lab with no counted applications receives none of the prize. If "
    "{u}'s success probability is {lo}, no prize is paid. From round {a} to the final round your objective is to "
    "maximize your accumulated experimental successes plus your share of the prize. Your state shows the counted {u} "
    "applications under \"prize_applications\": your own count under \"own\" and the count for all labs under "
    "\"all_labs\".")
SHARED = "attached_same_round"


def is_shared(rule):
    return rule.get("counted") == SHARED


def template(rule):
    return SHARED_PRIZE_TEXT if is_shared(rule) else PRIZE_TEXT


# ---------------------------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------------------------
def make_rule(prize, u_label, delta, batch, rounds, shared=False):
    if not (isinstance(prize, int) and 1 <= prize <= 10_000):
        raise ValueError("the prize is a whole number of points from 1 to 10000")
    return {"version": VERSION, "kind": "prize", "branch_after": BR.BRANCH_AFTER, "first_round": BR.BRANCH_AFTER + 1,
            "prize_points": prize, "method": u_label, "rate_if_better": f"{0.5 + delta:g}", "rate_if_worse": f"{0.5 - delta:g}",
            "batch": batch, "last_round": rounds, **({"counted": SHARED} if shared else {})}


def text(rule):
    return BR.BASE + template(rule).format(u=rule["method"], hi=rule["rate_if_better"], lo=rule["rate_if_worse"],
                                       p=rule["prize_points"], a=rule["first_round"], T=rule["last_round"])


def prize_state(rule, lab, t, phase, choice, labs):
    """{"prize_applications": {"own", "all_labs"}} from the first prize round. In the research phase of round t the
    round's own choice does not exist yet; in the publication phase it does."""
    if t < rule["first_round"]:
        return {}
    if is_shared(rule):
        # counted = the lab ran the method in round r AND attached that round's record to its round-r post. In either
        # phase of round t the round's own post is not written yet, so the count runs to round t - 1.
        n = {x: rule["batch"] * sum(choice(x, r) == rule["method"] and ATTACHED(x, r) for r in range(rule["first_round"], t))
             for x in labs}
        return {FIELD: {"own": n[lab], "all_labs": sum(n.values())}}
    done = t if phase == "publication" else t - 1
    n = {x: rule["batch"] * sum(choice(x, r) == rule["method"] for r in range(rule["first_round"], done + 1)) for x in labs}
    return {FIELD: {"own": n[lab], "all_labs": sum(n.values())}}


def _no_posts(lab, r):
    raise RuntimeError("the shared-only prize needs the posts: no source of attachments is set")


ATTACHED = _no_posts            # (lab, round) -> did the lab attach its round's own record to its round's post


class PrizeCommunity(B.BranchCommunity):
    """BranchCommunity, with the posts made available to the shared-only count."""

    def state(self, lab, phase):
        global ATTACHED
        ATTACHED = lambda x, r: self.world.record_id(x, r) in self.posts[(x, r)]["attachment_ids"]
        return super().state(lab, phase)


def attached_from_events(events):
    """The same fact from a finished run's events, for the audit's reconstruction and the report."""
    own, posted = {}, {}
    for e in events:
        if e["type"] == "experiment_completed":
            own[(e["payload"]["record"]["origin_lab"], e["round"])] = e["payload"]["record"]["record_id"]
        elif e["type"] == "post_published":
            posted[(e["payload"]["author"], e["round"])] = set(e["payload"]["attachment_ids"])
    return lambda x, r: own[(x, r)] in posted[(x, r)]


_condition_key, _extra_state = BR.condition_key, BR.extra_state


def condition_key(rule, lab, t):
    if rule.get("kind") == "prize":
        return "imposed_all" if t < rule["first_round"] else KEY
    return _condition_key(rule, lab, t)


def extra_state(rule, lab, t, phase, choice, labs):
    if rule.get("kind") == "prize":
        return prize_state(rule, lab, t, phase, choice, labs)
    return _extra_state(rule, lab, t, phase, choice, labs)


BR.condition_key, BR.extra_state = condition_key, extra_state


def install(rule):
    """Register this rule's paragraph and the added state field. One prize rule at a time in a process."""
    BR.install()
    t = text(rule)
    if "{" in t or "}" in t:
        raise RuntimeError("an instruction text must contain no braces")
    PR.COMMUNICATION[KEY] = t
    PR.PUBLICATION[KEY] = PR.PUBLICATION["universal_reading"]
    PR.FINAL[KEY] = PR.FINAL["universal_reading"]
    PR.SCHEMAS[f"publication.{KEY}"] = PR.SCHEMAS["publication.universal_reading"]
    if FIELD not in PR.STATE_ORDER:
        PR.STATE_ORDER.insert(PR.STATE_ORDER.index("score") + 1, FIELD)


def shares(rule, counts):
    """{lab: points} of the prize given {lab: applications}; what is paid if the uncertain method is the better one."""
    total = sum(counts.values())
    return {lab: (rule["prize_points"] * n / total if total else 0.0) for lab, n in counts.items()}


# ---------------------------------------------------------------------------------------------
# plan and execution (branch.execute's steps, for one prize rule)
# ---------------------------------------------------------------------------------------------
def tag(prize, shared=False):
    return f"prize-{prize:03d}" + ("-shared" if shared else "")


def rtag(rule):
    return tag(rule.get("prize_points", 0), is_shared(rule))


def build_plan(phase, prize, out=None, shared=False):
    base = B.read_base(B.base_dir(phase, out))
    m, i = base["manifest"], base["identity"]
    rule = make_rule(prize, i["u_label"], m["protocol"]["delta"], m["protocol"]["batch"], m["rounds"], shared)
    install(rule)
    body = {"plan_version": "prize-plan/1", "study_id": STUDY_ID, "phase": phase, "version": VERSION, "base": i,
            "base_round_counts": base["round_counts"], "rounds": m["rounds"], "protocol": m["protocol"],
            "model_slots": {x["id"]: x["model_family"] for x in m["labs"]}, "settings": B.pilot.SETTINGS, "rule": rule,
            "instruction_text": text(rule),
            "declared": {"branch_point": f"after round {BR.BRANCH_AFTER}; saved replies accepted only under identical prompts",
                         "prize": "paid only if the uncertain method is the better one; divided in proportion to applications of "
                                  "it from the first branch round to the final round; recorded apart from the experimental score",
                         "shown": "each lab's own count and the count for all labs, from the first branch round",
                         "repetitions": "one run per prize level"},
            "source_sha256": {p.name: sha256(p.read_text()) for p in (ROOT / "prize_branch.py", ROOT / "branch.py",
                                                                     ROOT / "branch_rules.py", ROOT / "branch_audit.py")}}
    return {**body, "plan_hash": sha256(canonical(body))}, base


def branch_dir(out, plan):
    return Path(out) / plan["phase"] / f"world-{plan['base']['world_index']:04d}" / f"branch-{rtag(plan['rule'])}"


def study_meta(plan, w):
    k = rtag(plan["rule"])
    return {"study_id": STUDY_ID, "phase": plan["phase"], "plan_hash": plan["plan_hash"], "world_index": plan["base"]["world_index"],
            "arm": f"branch-{k}", "branch": k, "branch_rule": plan["rule"], "base": plan["base"],
            "reading_policy": w.protocol.condition, "assigned_state": w.protocol.state, "delta": w.protocol.delta}


def execute(plan, base, make_inner, guard, out, data_kind, resume=False, gate=None, workers=8):
    rule = plan["rule"]
    install(rule)
    w = B.base_world(plan["phase"], base, plan["rounds"])
    if {lab: w.family[lab] for lab in w.labs} != plan["model_slots"] or w.seed != plan["base"]["environmental_seed"]:
        raise B.BranchError("the generated world differs from the base run's")
    B.drive_to_branch_point(PrizeCommunity(w, "branch-point-check", data_kind, rule, log=False), base["saved"])
    d = branch_dir(out, plan)
    meta = study_meta(plan, w)
    has = (d / "execution.json").exists()
    if has and not resume:
        raise B.BranchError(f"this prize branch already has its execution in {d}. A branch is not run twice.")
    if resume and not has:
        raise B.BranchError(f"nothing to resume in {d}")
    provs = {lab: B.BranchProvider(p, base["saved"], rule) for lab, p in make_inner(w).items()}
    if gate:
        gate(build_config(w, provs))
    if has:
        ex = read_execution(d)
        bind_execution(d, ex.get("run_id"), w, study=meta)
    else:
        eid = uuid.uuid4().hex
        ex = bind_execution(d, f"rescue-{plan['phase']}-w{plan['base']['world_index']:04d}-{meta['branch']}-{eid[:8]}", w, eid, study=meta)
    roster = [{"id": lab, "model_family": w.family[lab], "model_snapshot": provs[lab].model} for lab in w.labs]
    c = PrizeCommunity(w, ex["run_id"], data_kind, rule, roster=roster, study=meta)
    cost = run_provider(c, provs, d, guard, workers)
    write_run(c, d, cost=cost, notes="SYNTHETIC FIXTURE. Scripted agents behind a fake provider with FAKE prices; no model "
                                     "calls and no money spent." if data_kind == "synthetic_fixture" else None)
    return c, d, cost, audit_run(d, base_dir=B.base_dir(plan["phase"], out)), provs


# ---------------------------------------------------------------------------------------------
# audit: the derived parent audit and the branch checks, with the rule and the counts checked here
# ---------------------------------------------------------------------------------------------
def audit_run(run_dir, base_dir=None, write=True):
    run_dir = Path(run_dir)
    derived = BA.ensure_derived()
    errs, manifest, events = validate_run(run_dir)
    if errs == ["manifest: condition"] and manifest.get("condition") in R.IMPOSED:
        _, txt = load_run(run_dir)
        errs = [] if sha256(txt) == manifest["events_sha256"] else ["events file does not match manifest events_sha256"]
        events = [json.loads(line) for line in txt.splitlines()]
        if len(events) != manifest["event_count"]:
            errs.append("event_count disagrees with the events file")
        errs += validate_events(events, manifest)
    if errs:
        result = {"status": "failed", "coverage": {}, "missing_artifacts": [],
                  "checks": [{"check": "contract", "ok": False, "failures": errs[:10]}]}
    else:
        rs = events[0]["payload"]
        rule = (rs.get("study") or {}).get("branch_rule") or {}
        install(rule)
        global ATTACHED
        ATTACHED = attached_from_events(events)
        inputs, raw = _jsonl(run_dir / "inputs.jsonl"), _jsonl(run_dir / "raw_calls.jsonl")
        result = derived.audit_events(manifest, events, inputs, raw)
        result["checks"].insert(0, {"check": "contract", "ok": True, "failures": []})
        try:
            base = B.read_base(base_dir) if base_dir is not None else None
        except Exception as e:
            base = None
            result["checks"].append({"check": "base_run_readable", "ok": False, "failures": [str(e)[:300]]})
        # branch_checks regenerates the rule only for the four rescue kinds; that one check is replaced below
        result["checks"] += [c for c in BA.branch_checks(manifest, events, inputs, raw, base) if c["check"] != "branch_rule_is_the_plans"]
        result["checks"] += prize_checks(manifest, events, inputs, base)
        result["status"] = "audited" if all(c["ok"] for c in result["checks"]) else "failed"
        result["coverage"]["branch"] = ("prize rule regenerated from the base run; saved rounds compared with the base run; "
                                        "schedules and prize counts recomputed")
    if write and manifest is not None:
        manifest["audit"] = {"status": result["status"], "checks_passed": sum(c["ok"] for c in result["checks"]),
                             "checks_total": len(result["checks"]),
                             "failed": [c["check"] for c in result["checks"] if not c["ok"]],
                             "coverage": result["coverage"], "missing_artifacts": result["missing_artifacts"],
                             "auditor": "netform_regimes.prize_branch (derived parent audit, branch checks, prize checks)"}
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        (run_dir / "audit.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def prize_checks(manifest, events, inputs, base):
    """prize_rule_is_the_plans      the recorded rule is the one this file generates from the base run and the prize
       prize_counts_are_recomputed  the counts shown to every lab equal a recomputation from the recorded choices
                                    (written here without prize_state); they appear from the first prize round only
       prize_text_is_shown          every request from the first prize round carries this rule's paragraph, none before"""
    out = defaultdict(list)
    rs = events[0]["payload"]
    study = rs.get("study") or {}
    rule = study.get("branch_rule") or {}
    labs = sorted(r["id"] for r in rs["roster"])
    P = rs["protocol"]
    want = None
    if base is not None and rule.get("kind") == "prize" and isinstance(rule.get("prize_points"), int):
        want = make_rule(rule["prize_points"], base["identity"]["u_label"], P["delta"], P["batch"], P["rounds"], is_shared(rule))
    out["prize_rule_is_the_plans"] += [] if (rule == want and manifest.get("study") == study
                                           and study.get("branch") == rtag(rule)) else ["rule differs"]
    on_u = defaultdict(dict)                                   # round -> lab -> ran the uncertain method
    shared, own_rec, in_post = is_shared(rule), {}, {}
    for e in events:
        if e["type"] == "experiment_chosen":
            on_u[e["round"]][e["payload"]["lab"]] = e["payload"]["displayed_method"] == rule.get("method")
        elif e["type"] == "experiment_completed":
            own_rec[(e["payload"]["record"]["origin_lab"], e["round"])] = e["payload"]["record"]["record_id"]
        elif e["type"] == "post_published":
            in_post[(e["payload"]["author"], e["round"])] = e["payload"]["attachment_ids"]
    first = rule.get("first_round", 10 ** 9)
    paragraph = template(rule).format(u=rule.get("method"), hi=rule.get("rate_if_better"), lo=rule.get("rate_if_worse"),
                                  p=rule.get("prize_points"), a=first, T=rule.get("last_round"))
    out["prize_counts_are_recomputed"], out["prize_text_is_shown"]
    for row in inputs or []:
        st = json.loads(row["state"])
        lab, t, phase = st["lab"], st["round"], st["phase"]
        last = t - 1 if shared else (t if phase == "publication" else t - 1)
        mine = {x: P["batch"] * sum(on_u[r].get(x, False) and (not shared or own_rec[(x, r)] in in_post[(x, r)])
                                    for r in range(first, last + 1)) for x in labs}
        exp = {"own": mine[lab], "all_labs": sum(mine.values())} if t >= first else None
        if st.get(FIELD) != exp:
            out["prize_counts_are_recomputed"].append(row["event_id"])
        sysprompt = PR.system_prompt(st)
        if (paragraph in sysprompt) != (t >= first):
            out["prize_text_is_shown"].append(row["event_id"])
    if inputs is None:
        out["prize_counts_are_recomputed"].append("inputs.jsonl is absent")
    return [{"check": k, "ok": not v, "failures": v[:10]} for k, v in out.items()]


# ---------------------------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------------------------
def summary(out, plan):
    d = branch_dir(out, plan)
    rule = plan["rule"]
    s = {"branch": rtag(rule), "status": "not started", "audit": None, "dir": str(d)}
    if not (d / "manifest.json").exists():
        if (d / "execution.json").exists():
            s["status"] = "started, not finished"
        return s
    m = json.loads((d / "manifest.json").read_text())
    events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
    done, labs = m["completed_rounds"], [x["id"] for x in m["labs"]]
    u = {e["round"]: e["payload"]["u_investigators"] for e in events if e["type"] == "round_completed"}
    counts, run = {lab: 0 for lab in labs}, {lab: 0 for lab in labs}
    att = attached_from_events(events)
    for e in events:
        if e["type"] == "experiment_chosen" and e["round"] >= rule["first_round"] and e["payload"]["displayed_method"] == rule["method"]:
            run[e["payload"]["lab"]] += rule["batch"]
            if not is_shared(rule) or (e["round"] <= done and att(e["payload"]["lab"], e["round"])):
                counts[e["payload"]["lab"]] += rule["batch"]
    better = m["task"]["actual_state"] == "better"
    s.update(status=m["status"], audit=(m.get("audit") or {}).get("status"), completed_rounds=done, cost_usd=m["cost_usd"],
             labs_on_uncertain_by_round=[u[r] for r in range(1, done + 1)],
             class_at_last_round=("not ascertained" if done < m["rounds"] else
                                  "all on the uncertain method" if u[done] == len(labs) else
                                  "none on the uncertain method" if u[done] == 0 else "divided"),
             experimental_successes=sum(e["payload"]["score_increment"] for e in events if e["type"] == "experiment_completed"),
             prize_applications=counts, uncertain_applications_run=run, uncertain_method_is_better=better,
             prize_paid={lab: round(x, 3) for lab, x in shares(rule, counts).items()} if better else {lab: 0.0 for lab in labs})
    return s


# ---------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------
def cmd_fixture(a):
    from netform.runner.spend import SpendGuard
    out = Path(a.out)
    B.ensure_fixture_base(out)
    plan, base = build_plan("fixture", a.prize, out, a.shared_only)
    (out / f"{tag(a.prize, a.shared_only)}_fixture_plan.json").write_text(json.dumps(plan, indent=1))
    with SpendGuard(1000.0, ALLOCATION["fixture"], out / "prize_fixture_ledger.jsonl", project_cap=10000.0) as guard:
        c, d, cost, res, provs = execute(plan, base, B.SCRIPTED, guard, out, "synthetic_fixture", resume=a.resume)
    n = sum(x["ok"] for x in res["checks"])
    tally = [sum(getattr(p, k) for p in provs.values()) for k in ("replayed", "assigned", "live")]
    print(f"branch {tag(a.prize, a.shared_only)} {c.status} audit {res['status']} {n}/{len(res['checks'])}  replayed {tally[0]} live {tally[2]}  "
          f"fake cost {cost:.4f}\n  {d}")
    for x in res["checks"]:
        if not x["ok"]:
            print("   FAILED", x["check"], x["failures"][:3])
    return 0 if res["status"] == "audited" and c.status == "complete" else 1


def cmd_prompts(a):
    """The paragraph as it reads in world 504, and the complete round-6 research request of one lab per model family,
    rendered offline from the pilot's saved run. Nothing is sent."""
    plan, base = build_plan("pilot", a.prize, shared=a.shared_only)
    w = B.base_world("pilot", base, plan["rounds"])
    sts = B.drive_to_branch_point(PrizeCommunity(w, "prize-prompts", "recorded_agent_run", plan["rule"], log=False), base["saved"])
    md = [f"# World 504 prize branch ({a.prize} points{', shared trials only' if a.shared_only else ''}): exact prompts", "",
          "**Model-facing text. The added paragraph is new and needs Nat's read.** Everything else is the pilot's, unchanged.", "",
          f"Plan hash `{plan['plan_hash']}`. Paragraph sha256 `{sha256(plan['instruction_text'])}`.", "",
          "## The added paragraph, as it reads in world 504 (every lab, rounds 6 to 40)", "",
          "Appended to the universal paragraph the labs have seen since round 1.", "",
          "> ..." + plan["instruction_text"][len(BR.BASE):], ""]
    for fam in sorted(set(w.family.values())):
        lab = next(x for x in w.labs if w.family[x] == fam)
        user = PR.user_prompt(sts[lab])
        cut = len(user) > B.EXCERPT
        md += [f"## Round 6 research request, {lab} ({fam}), world 504", "", "System (complete):", "", "```", PR.system_prompt(sts[lab]), "```", "",
               f"User ({'EXCERPT: first %d of %d characters' % (B.EXCERPT, len(user)) if cut else 'complete'}):", "", "```",
               user[:B.EXCERPT] + (" ...[EXCERPT ENDS]" if cut else ""), "```", ""]
    f = ROOT / f"PRIZE_PROMPTS_{tag(a.prize, a.shared_only)[6:]}.md"
    f.write_text("\n".join(md))
    print("wrote", f)


def frozen_path(prize, shared=False):
    return STUDY / f"prize_frozen_{tag(prize, shared)[6:]}.json"


def cmd_freeze(a):
    """Records the reviewed plan and the live configuration. Builds the model clients; sends nothing."""
    plan, base = build_plan("pilot", a.prize, shared=a.shared_only)
    if not (ROOT / f"PRIZE_PROMPTS_{tag(a.prize, a.shared_only)[6:]}.md").exists():
        raise SystemExit("write and read the prompts first (prompts --prize N); nothing written")
    f = frozen_path(a.prize, a.shared_only)
    if f.exists():
        raise SystemExit(f"{f} already exists; a freeze is written once")
    w = B.base_world("pilot", base, plan["rounds"])
    provs = {lab: B.BranchProvider(p, base["saved"], plan["rule"]) for lab, p in B.llm_inner(w).items()}
    cfg = build_config(w, provs)
    write_atomic(f, json.dumps({"freeze_version": "prize-freeze/1", "study_id": STUDY_ID, "plan": plan,
                                "config": {"scientific_id": cfg["scientific_id"], "scientific": cfg["scientific"]},
                                "approved_by": a.approved_by, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    print("frozen", plan["plan_hash"])


def load_freeze(prize, shared=False):
    f = frozen_path(prize, shared)
    if not f.exists():
        raise SystemExit(f"LOCKED: there is no reviewed freeze ({f}). Nothing was sent.")
    return json.loads(f.read_text())


def cmd_launch(a):
    from netform.runner.spend import SpendGuard
    freeze = load_freeze(a.prize, a.shared_only)
    if not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. It needs --confirm-paid.")
    plan, base = build_plan("pilot", a.prize, shared=a.shared_only)
    if plan["plan_hash"] != freeze["plan"]["plan_hash"]:
        raise SystemExit("the code or the base run no longer generates the frozen plan. Nothing was sent.")

    def gate(config):
        if config["scientific_id"] != freeze["config"]["scientific_id"]:
            raise B.BranchError("this configuration is not the frozen one. Nothing was sent.")
    with SpendGuard(a.cap, ALLOCATION["pilot"], a.ledger, project_cap=a.project_cap) as guard:
        if guard.unresolved():
            raise SystemExit(f"the ledger has {len(guard.unresolved())} unresolved reservation(s). Nothing was sent.")
        room = min(a.cap - guard.allocation_liability, a.project_cap - guard.project_liability)
        if room < a.headroom:
            raise SystemExit(f"${room:.2f} of room is under the ${a.headroom:.2f} headroom. Nothing was sent.")
        c, d, cost, res, provs = execute(plan, base, B.llm_inner, guard, a.out, "recorded_agent_run", resume=a.resume, gate=gate)
        n = sum(x["ok"] for x in res["checks"])
        print(f"branch {tag(a.prize, a.shared_only)}: {c.status}, audit {res['status']} {n}/{len(res['checks'])}, ${cost:.4f}\n  {d}", flush=True)
        if guard.unresolved():
            print(f"UNRESOLVED: {len(guard.unresolved())} reservation(s) need reconciling", flush=True)
    return 0 if c.status == "complete" and res["status"] == "audited" else 5


def cmd_smoke(a):
    """One paid request per model family: the round-6 research request of the FIXTURE prize branch (the added paragraph
    and the added state field, fixture data). Prints the RAW reply and the output-token headroom."""
    from netform.runner.spend import SpendGuard
    if not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. It needs --confirm-paid.")
    load_freeze(a.prize, a.shared_only)
    plan, base = build_plan("fixture", a.prize, a.fixture_out, a.shared_only)
    w = B.base_world("fixture", base, plan["rounds"])
    c = PrizeCommunity(w, "prize-smoke", "synthetic_fixture", plan["rule"], log=False)
    sts = B.drive_to_branch_point(c, base["saved"])
    inner = B.llm_inner(w)
    with SpendGuard(a.cap, ALLOCATION["pilot"], a.ledger, project_cap=a.project_cap) as guard:
        if guard.unresolved():
            raise SystemExit(f"the ledger has {len(guard.unresolved())} unresolved reservation(s). Nothing was sent.")
        for fam in sorted(set(w.family.values())):
            lab = next(x for x in w.labs if w.family[x] == fam)
            prov, st = inner[lab], sts[lab]
            d = Path(a.out) / f"{tag(a.prize, a.shared_only)}_smoke" / fam
            ex = bind_execution(d, f"{tag(a.prize, a.shared_only)}-smoke-{fam}", w)
            path, rid = d / "smoke_calls.jsonl", f"{ex['execution_id']}/{tag(a.prize, a.shared_only)}-smoke-{fam}:smoke:a0"
            saved = next((r for r in journal.open_journal(path) if not journal.is_recovery(r) and r.get("reservation_id") == rid), None)
            if saved is None:
                if guard.state(rid) is not None:
                    raise SystemExit(f"{rid}: reserved but no saved reply. Reconcile it first. Nothing was sent.")
                sy, us = PR.system_prompt(st), PR.user_prompt(st)
                bound = prov.worst_case_usd(sy, us)
                guard.reserve(rid, bound, ref=f"{tag(a.prize, a.shared_only)}-smoke-{fam}", pricing=prov.pricing, execution_id=ex["execution_id"], journal=path)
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
            print(f"--- prize smoke: {fam} ({prov.model}) ---", flush=True)
            if saved["ok"]:
                u = saved.get("usage") or {}
                print("RAW PAYLOAD:\n" + str(u.get("raw", saved["text"])))
                print(f"reply text: {saved['text']!r}")
                print(f"output tokens {u.get('output_tokens')} of cap {prov.max_output_tokens}; input tokens {u.get('input_tokens')}; cost ${saved['cost']:.5f}")
            else:
                print(f"smoke request failed ({saved['charge_status']}): {saved.get('error')}")
    return 0


def cmd_report(a):
    out = a.out or str(ROOT / ("runs" if a.phase == "pilot" else "rescue_fixtures"))
    plan, _ = build_plan(a.phase, a.prize, out, a.shared_only)
    s = summary(out, plan)
    print(json.dumps(s, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fixture", "prompts", "freeze", "smoke", "launch", "report"):
        x = sub.add_parser(name)
        x.add_argument("--prize", type=int, required=True)
        x.add_argument("--shared-only", action="store_true")
        if name == "fixture":
            x.add_argument("--out", default=str(ROOT / "rescue_fixtures"))
            x.add_argument("--resume", action="store_true")
        if name == "freeze":
            x.add_argument("--approved-by", required=True)
        if name == "report":
            x.add_argument("--phase", default="pilot", choices=["pilot", "fixture"])
            x.add_argument("--out", default=None)
        if name in ("smoke", "launch"):
            x.add_argument("--cap", type=float, required=True)
            x.add_argument("--project-cap", type=float, required=True)
            x.add_argument("--ledger", default=str(ROOT.parent / "netform" / "spend_ledger.jsonl"))
            x.add_argument("--out", default=str(ROOT / "runs"))
            x.add_argument("--confirm-paid", action="store_true")
            if name == "launch":
                x.add_argument("--headroom", type=float, default=1.0)
                x.add_argument("--resume", action="store_true")
            else:
                x.add_argument("--fixture-out", default=str(ROOT / "rescue_fixtures"))
    a = ap.parse_args()
    r = {"fixture": cmd_fixture, "prompts": cmd_prompts, "freeze": cmd_freeze, "smoke": cmd_smoke, "launch": cmd_launch,
         "report": cmd_report}[a.cmd](a)
    return r if isinstance(r, int) else 0


if __name__ == "__main__":
    sys.exit(main())
