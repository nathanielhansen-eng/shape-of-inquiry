"""branch_audit.py: audit of a rescue branch.

Two parts.

1. THE PARENT AUDIT, WITH THREE DECLARED PATCHES. The parent audit rebuilds the state each lab was permitted to see
   and requires every stored state and every recorded request to equal it. In a branch, what a lab is shown depends
   on the round (the instruction paragraph changes at the branch round) and, under the bonus rule, includes two
   added fields. The parent's reconstruction cannot know that, so its text is taken as it is and patched in exactly
   three places (PATCHES below); each patch must match exactly once or the derivation fails. The result is written
   to _derived_branch_audit.py so it can be read and hashed. On a run with no branch rule the derived audit behaves
   as the parent does (tested).

2. BRANCH CHECKS, written here with their own code, which regenerate the rule from the seed and the base run and
   recompute schedules and bonus arithmetic independently of branch_rules.py's state builder:

    branch_rule_is_the_plans           the recorded rule equals the rule regenerated from the seed and the base run
    branch_point_is_the_base_run       every request of the saved rounds carries the base run's reply, at no charge,
                                       under a prompt identical to the base run's; the base files are the recorded ones
    schedule_follows_the_rule          every source schedule: all seven others, or the two ring neighbours from the
                                       stated delivery round; nothing after the last round
    ledgers_never_lose_records         a lab's ledger at each input contains its ledger at the previous input
    assigned_choices_are_the_rule      the protected lab chose the assigned method in every window round, by
                                       institute assignment with no request to a model; no other choice was assigned
    bonus_is_recomputed                bonus points and last-round counts shown to each lab equal an independent
                                       recomputation from the recorded choices; they appear only when the rule says
    score_excludes_bonus               the score shown and the run's community score are experimental successes only

    python -m netform_regimes.branch_audit <branch dir> --base <base run dir>
"""
from __future__ import annotations

import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from netform.analysis.audit import _Checks, _jsonl
from netform.contracts.validate import load_run, sha256, validate_events, validate_run
from netform.engine.world import METHOD_LABELS

from . import branch_rules as BR
from . import regimes as R

PARENT = Path(__file__).resolve().parents[1] / "netform" / "analysis" / "audit.py"
DERIVED = Path(__file__).resolve().parent / "_derived_branch_audit.py"
PATCHES = [
    ("read the branch rule recorded with the run",
     '    rs = events[0]["payload"]\n    P = Protocol(**rs["protocol"])\n',
     '    rs = events[0]["payload"]\n    P = Protocol(**rs["protocol"])\n'
     '    RULE = (rs.get("study") or {}).get("branch_rule")          # PATCH 1\n'),
    ("the instruction text a lab is shown depends on the round",
     '        st = {"lab": lab, "condition": P.condition, "phase": phase, "round": t, "rounds_total": T,\n',
     '        st = {"lab": lab, "condition": (BR.condition_key(RULE, lab, t) if RULE else P.condition),          # PATCH 2\n'
     '              "phase": phase, "round": t, "rounds_total": T,\n'),
    ("the fields a branch adds to the state",
     '        if phase == "publication":\n            st["new_result"] = r["new_result"]\n        return json.loads(canonical(st))\n',
     '        if phase == "publication":\n            st["new_result"] = r["new_result"]\n'
     '        if RULE:          # PATCH 3\n'
     '            st.update(BR.extra_state(RULE, lab, t, phase, lambda who, rr: w.display(chosen[rr][who]), labs))\n'
     '        return json.loads(canonical(st))\n'),
]


def derive():
    """The derived audit's source text, from the parent's as it now stands."""
    src = PARENT.read_text(encoding="utf-8")
    parent_sha = sha256(src)
    for why, old, new in PATCHES:
        if src.count(old) != 1:
            raise RuntimeError(f"the parent audit no longer contains exactly one place for the patch: {why}")
        src = src.replace(old, new)
    src = src.replace("from ..agents import", "from netform.agents import").replace(
        "from ..contracts.validate import", "from netform.contracts.validate import").replace(
        "from ..engine.community import", "from netform.engine.community import").replace(
        "from ..engine.world import", "from netform.engine.world import")
    if "from .." in src:
        raise RuntimeError("the parent audit has a relative import the derivation does not know")
    head = ('# GENERATED FILE. Do not edit. Derived by netform_regimes/branch_audit.py from netform/analysis/audit.py\n'
            f'# (parent sha256 {parent_sha}) by {len(PATCHES)} exact-match patches, each marked "PATCH n" below.\n'
            'from netform_regimes import branch_rules as BR\n')
    return head + src


def ensure_derived():
    text = derive()
    if not DERIVED.exists() or DERIVED.read_text(encoding="utf-8") != text:
        DERIVED.write_text(text, encoding="utf-8")
    return importlib.import_module("netform_regimes._derived_branch_audit")


def branch_checks(manifest, events, inputs, raw, base):
    """base: branch.read_base(...) of the base run, or None when the base folder is not available."""
    chk = _Checks()
    rs = events[0]["payload"]
    study = rs.get("study") or {}
    rule = study.get("branch_rule") or {}
    labs = sorted(r["id"] for r in rs["roster"])
    seed, T = rs["environmental_seed"], rs["protocol"]["rounds"]
    lo, hi = BR.WINDOW
    kind = rule.get("kind")

    # choices, straight from the events
    chosen = defaultdict(dict)
    for e in events:
        if e["type"] == "experiment_chosen":
            chosen[e["round"]][e["payload"]["lab"]] = e["payload"]["displayed_method"]
    counts = {t: {m: sum(v == m for v in chosen[t].values()) for m in METHOD_LABELS} for t in chosen if len(chosen[t]) == len(labs)}

    # 1. the rule
    want = BR.make_rule(kind, seed, labs, counts.get(BR.BRANCH_AFTER, {m: -1 for m in METHOD_LABELS})) if kind in BR.KINDS else None
    chk("branch_rule_is_the_plans", rule == want and manifest.get("study") == study and study.get("branch") == kind,
        "the recorded rule is not the one the seed and the base run generate")

    # 2. the branch point
    if base is None:
        chk("branch_point_is_the_base_run", False, "the base run folder was not given, so the saved rounds were not compared")
    else:
        ok = study.get("base") == base["identity"]
        chk("branch_point_is_the_base_run", ok, "the recorded base identity or file hashes differ from the base folder")
    for rec in raw or []:
        t, u = rec["round"], rec.get("usage") or {}
        if t <= BR.BRANCH_AFTER:
            b = base["saved"].get((t, rec["phase"], rec["lab"])) if base else None
            chk("branch_point_is_the_base_run",
                b is not None and rec.get("ok") and rec["attempt"] == 0 and rec.get("cost") == 0.0
                and rec.get("prompt_sha256") == b["prompt_sha256"] and rec.get("system") == b["system"]
                and rec.get("user") == b["user"] and rec.get("text") == b["text"]
                and u.get("replayed_from") == b["reservation_id"], f"{rec['key']} attempt {rec['attempt']}")
        else:
            chk("branch_point_is_the_base_run", "replayed_from" not in u, f"{rec['key']}: a replayed reply after the branch point")
    if raw is None:
        chk("branch_point_is_the_base_run", False, "raw_calls.jsonl is absent")

    # 3. schedules, recomputed here: the ring is regenerated from the seed
    ring = R.assigned_sources("imposed_ring", seed, labs)
    for e in events:
        if e["type"] == "sources_selected":
            t, p = e["round"], e["payload"]
            if t >= T:
                exp = []
            elif kind == "ring" and t + 1 >= BR.RING_DELIVERY_FROM:
                exp = ring[p["receiver"]]
            else:
                exp = [x for x in labs if x != p["receiver"]]
            chk("schedule_follows_the_rule", p["source_ids"] == exp and p.get("assignment") == f"branch_{kind}"
                and "selection_mode" not in p, e["event_id"])

    # 4. ledgers only grow
    held = {}
    for e in events:
        if e["type"] == "input_committed":
            lab, now = e["payload"]["lab"], set(e["payload"]["supplied_record_ids"])
            chk("ledgers_never_lose_records", held.get(lab, set()) <= now, e["event_id"])
            held[lab] = now

    # 5. assigned choices
    plab, pmethod = rule.get("protected_lab"), rule.get("assigned_method")
    assigned_keys = {f"r{t:02d}:research:{plab}" for t in range(lo, hi + 1)} if kind == "protected" else set()
    if kind == "protected":
        chk("assigned_choices_are_the_rule", plab == BR.protected_lab(seed, labs)
            and counts.get(BR.BRANCH_AFTER, {}).get(pmethod) == 0, "the protected lab or the assigned method is not the rule's")
        for t in range(lo, min(hi, max(chosen, default=0)) + 1):
            chk("assigned_choices_are_the_rule", chosen[t].get(plab) == pmethod, f"round {t}")
    for rec in raw or []:
        flagged = bool((rec.get("usage") or {}).get("institute_assignment"))
        want_flag = rec["key"] in assigned_keys
        chk("assigned_choices_are_the_rule", flagged == want_flag and (not flagged or (rec.get("cost") == 0.0
            and rec.get("request_id") is None and json.loads(rec["text"]) == {"experiment": pmethod})), f"{rec['key']}")
    chk("assigned_choices_are_the_rule", True)

    # 6. bonus, recomputed without branch_rules.extra_state
    def earned(lab, t):
        if kind != "bonus" or not lo <= t <= hi:
            return 0
        prev = counts[t - 1]
        a, b = METHOD_LABELS
        if prev[a] == prev[b]:
            return 0
        fewer = a if prev[a] < prev[b] else b
        return rule["bonus_points"] if chosen[t][lab] == fewer else 0
    scores = defaultdict(int)
    by_event = {}
    for e in events:
        if e["type"] == "experiment_completed":
            scores[e["payload"]["record"]["origin_lab"]] += e["payload"]["score_increment"]
        elif e["type"] == "input_committed":
            by_event[e["event_id"]] = dict(scores)
        elif e["type"] == "run_completed":
            chk("score_excludes_bonus", e["payload"]["community_score"] == sum(scores.values()), "community score")
    for row in inputs or []:
        st = json.loads(row["state"])
        lab, t, phase = st["lab"], st["round"], st["phase"]
        done = t if phase == "publication" else t - 1
        exp = {}
        if kind == "bonus" and t > BR.BRANCH_AFTER:
            exp["bonus_points"] = sum(earned(lab, r) for r in range(lo, done + 1))
            if lo <= t <= hi:
                exp["last_round_method_counts"] = counts[t - 1]
        chk("bonus_is_recomputed", {k: st.get(k) for k in BR.STATE_FIELDS if k in st} == exp, row["event_id"])
        chk("score_excludes_bonus", st["score"] == by_event[row["event_id"]].get(lab, 0), row["event_id"])
    if inputs is None:
        chk("bonus_is_recomputed", False, "inputs.jsonl is absent")
    return chk.report()


def audit_run(run_dir, base_dir=None, write=True):
    from . import branch as B
    run_dir = Path(run_dir)
    derived = ensure_derived()
    errs, manifest, events = validate_run(run_dir)
    if errs == ["manifest: condition"] and manifest.get("condition") in R.IMPOSED:
        _, text = load_run(run_dir)
        errs = [] if sha256(text) == manifest["events_sha256"] else ["events file does not match manifest events_sha256"]
        events = [json.loads(line) for line in text.splitlines()]
        if len(events) != manifest["event_count"]:
            errs.append("event_count disagrees with the events file")
        errs += validate_events(events, manifest)
    if errs:
        result = {"status": "failed", "coverage": {}, "missing_artifacts": [],
                  "checks": [{"check": "contract", "ok": False, "failures": errs[:10]}]}
    else:
        rule = (events[0]["payload"].get("study") or {}).get("branch_rule")
        if rule and rule.get("kind") == "protected":
            BR.install(rule)                       # the two texts that name the lab and the method
        inputs, raw = _jsonl(run_dir / "inputs.jsonl"), _jsonl(run_dir / "raw_calls.jsonl")
        result = derived.audit_events(manifest, events, inputs, raw)
        result["checks"].insert(0, {"check": "contract", "ok": True, "failures": []})
        try:
            base = B.read_base(base_dir) if base_dir is not None else None
        except Exception as e:                     # an unreadable base is a failed check, not a crash
            base = None
            result["checks"].append({"check": "base_run_readable", "ok": False, "failures": [str(e)[:300]]})
        result["checks"] += branch_checks(manifest, events, inputs, raw, base)
        if not all(c["ok"] for c in result["checks"]):
            result["status"] = "failed"
        result["coverage"]["branch"] = ("rule regenerated from the seed and base run; saved rounds compared with the base run; "
                                        "schedules, assigned choices and bonus recomputed")
    if write and manifest is not None:
        manifest["audit"] = {"status": result["status"], "checks_passed": sum(c["ok"] for c in result["checks"]),
                             "checks_total": len(result["checks"]),
                             "failed": [c["check"] for c in result["checks"] if not c["ok"]],
                             "coverage": result["coverage"], "missing_artifacts": result["missing_artifacts"],
                             "auditor": "netform_regimes.branch_audit (parent audit with three declared patches, plus branch checks)"}
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        (run_dir / "audit.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


ensure_derived()

if __name__ == "__main__":
    args = sys.argv[1:]
    base = args[args.index("--base") + 1] if "--base" in args else None
    dirs = [x for i, x in enumerate(args) if x != "--base" and (i == 0 or args[i - 1] != "--base")]
    bad = 0
    for d in dirs:
        r = audit_run(d, base_dir=base)
        n = sum(c["ok"] for c in r["checks"])
        print(f"{Path(d).name:28s} {r['status']:8s} {n}/{len(r['checks'])} checks")
        for c in r["checks"]:
            if not c["ok"]:
                bad += 1
                print("   FAILED", c["check"], c["failures"][:2])
    sys.exit(1 if bad else 0)
