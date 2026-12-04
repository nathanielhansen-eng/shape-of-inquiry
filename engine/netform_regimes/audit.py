"""audit.py: the parent audit, unchanged, plus the checks the imposed regimes need.

The parent audit (netform.analysis.audit.audit_events) recomputes a run from its event log, rebuilds with its own
code the complete state each lab was permitted to see, and requires every recorded request to be the rendering
of that state. It does this for the imposed conditions too, because deliveries must follow the scheduled sources
whatever scheduled them. What it cannot know is what the schedule SHOULD have been. The checks added here
regenerate the assignment from the seed alone and require:

    regime_is_recorded                     the run's study metadata names its arm, and the ring order and assigned
                                           sources it records are the ones the seed generates
    imposed_schedule_is_the_assignment     every source schedule equals the assignment ([] after the last round)
    deliveries_only_from_assigned_sources  every delivered post came from an assigned source, and from round 2 on
                                           each lab received exactly one post from each assigned source
    inputs_show_only_assigned_sources      in every stored input, the sources listed and every inbox item belong
                                           to the assignment, and each inbox post is the source's previous-round post
    requests_carry_no_unassigned_post      no recorded request contains the text of a previous-round post written
                                           by a lab that is not an assigned source (posts under 40 characters and
                                           texts that also occur in a permitted post or the lab's own notebook
                                           are not counted)

For chosen_sources only the first check is added. The contract's manifest check lists the parent's three
condition names; that single message is accepted for the two imposed names and nothing else is relaxed.

    python -m netform_regimes.audit <run dir> ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from netform.analysis.audit import _Checks, _jsonl, audit_events
from netform.contracts.validate import validate_run

from . import regimes as R

MIN_LEAK_CHARS = 40


def regime_checks(manifest, events, inputs, raw):
    chk = _Checks()
    rs = events[0]["payload"]
    cond, seed = rs["condition"], rs["environmental_seed"]
    labs = [r["id"] for r in rs["roster"]]
    study = rs.get("study") or {}
    order = R.ring_order(seed, sorted(labs))
    want = R.assigned_sources(cond, seed, sorted(labs))
    chk("regime_is_recorded", study.get("regime_condition") == cond and R.ARMS.get(study.get("arm")) == cond
        and study.get("ring_order") == order and study.get("assigned_sources") == want
        and manifest.get("study") == study, "arm, ring order or assigned sources differ from what the seed generates")
    if cond not in R.IMPOSED:
        return chk.report()
    T = rs["protocol"]["rounds"]
    posts, got = {}, {}
    for e in events:
        t, typ, p = e["round"], e["type"], e["payload"]
        if typ == "sources_selected":
            exp = [] if t == T else want[p["receiver"]]
            chk("imposed_schedule_is_the_assignment", p["source_ids"] == exp and p.get("assignment") == cond
                and "selection_mode" not in p, e["event_id"])
        elif typ == "post_published":
            posts[p["post_id"]] = p
        elif typ == "post_delivered":
            post = posts.get(p["post_id"], {})
            chk("deliveries_only_from_assigned_sources", p["source"] in want[p["receiver"]]
                and post.get("author") == p["source"] and post.get("round") == t - 1, e["event_id"])
            got.setdefault((t, p["receiver"]), []).append(p["source"])
        elif typ == "round_completed" and t >= 2:
            for lab in labs:
                chk("deliveries_only_from_assigned_sources", sorted(got.get((t, lab), [])) == want[lab], f"round {t} {lab}")
    if inputs is not None:
        for row in inputs:
            st = json.loads(row["state"])
            lab, t = st["lab"], st["round"]
            ok = st["receiving_this_round_from"] == ([] if t == 1 else want[lab])
            for m in st["inbox"]:
                ok = ok and m["from"] in want[lab]
                if not m.get("empty"):
                    post = posts.get(m["post_id"], {})
                    ok = ok and post.get("author") == m["from"] and post.get("round") == t - 1
            chk("inputs_show_only_assigned_sources", ok, row["event_id"])
    else:
        chk("inputs_show_only_assigned_sources", False, "inputs.jsonl is absent")
    if raw is not None:
        by_round = {}
        for p in posts.values():
            by_round.setdefault(p["round"], {})[p["author"]] = p["body"]
        notes = {}
        for e in events:
            if e["type"] == "notebook_updated":
                notes[(e["round"], e["payload"]["lab"])] = e["payload"]["text"]
        for rec in raw:
            lab, t = rec["lab"], rec["round"]
            prev = by_round.get(t - 1, {})
            allowed = [prev.get(s, "") for s in want[lab]] + [prev.get(lab, ""), notes.get((t - 1, lab), ""),
                                                             notes.get((t, lab), "")]
            for other, body in prev.items():
                if other == lab or other in want[lab] or len(body) < MIN_LEAK_CHARS or any(body in a for a in allowed):
                    continue
                needle = json.dumps(body, ensure_ascii=False)[1:-1]       # as it would appear inside the STATE
                chk("requests_carry_no_unassigned_post", needle not in rec.get("user", ""),
                    f"{rec['key']} attempt {rec['attempt']}: contains the round-{t - 1} post of {other}")
            chk("requests_carry_no_unassigned_post", True)
    return chk.report()


def audit_run(run_dir, write=True):
    run_dir = Path(run_dir)
    errs, manifest, events = validate_run(run_dir)
    if errs == ["manifest: condition"] and manifest.get("condition") in R.IMPOSED:
        # the contract stops at the manifest; with that one message accepted, finish what it would have done
        from netform.contracts.validate import load_run, sha256, validate_events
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
        inputs, raw = _jsonl(run_dir / "inputs.jsonl"), _jsonl(run_dir / "raw_calls.jsonl")
        result = audit_events(manifest, events, inputs, raw)
        result["checks"].insert(0, {"check": "contract", "ok": True, "failures": []})
        result["checks"] += regime_checks(manifest, events, inputs, raw)
        if not all(c["ok"] for c in result["checks"]):
            result["status"] = "failed"
        result["coverage"]["regime"] = "assignment regenerated from the seed and compared with schedules, deliveries, inputs and requests"
    if write and manifest is not None:
        manifest["audit"] = {"status": result["status"], "checks_passed": sum(c["ok"] for c in result["checks"]),
                             "checks_total": len(result["checks"]),
                             "failed": [c["check"] for c in result["checks"] if not c["ok"]],
                             "coverage": result["coverage"], "missing_artifacts": result["missing_artifacts"],
                             "auditor": "netform_regimes.audit (parent audit plus regime checks)"}
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        (run_dir / "audit.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    bad = 0
    for d in sys.argv[1:]:
        r = audit_run(d)
        n = sum(c["ok"] for c in r["checks"])
        print(f"{Path(d).name:52s} {r['status']:8s} {n}/{len(r['checks'])} checks")
        for c in r["checks"]:
            if not c["ok"]:
                bad += 1
                print("   FAILED", c["check"], c["failures"][:2])
    sys.exit(1 if bad else 0)
