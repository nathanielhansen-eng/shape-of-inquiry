# GENERATED FILE. Do not edit. Derived by netform_regimes/branch_audit.py from netform/analysis/audit.py
# (parent sha256 0c5abd428f1aef569d99c8e265a465a3a571a5e687715915edbcaf061f5d880f) by 3 exact-match patches, each marked "PATCH n" below.
from netform_regimes import branch_rules as BR
"""audit.py: recompute a run from its event log and check it against the rules (spec section 16).

The audit does not trust the engine's own bookkeeping. From the events, the seed and the protocol
alone it:
  - regenerates every outcome and recomputes scores, deliveries, eligibility and round summaries;
  - rebuilds, with its own code, the COMPLETE state each lab was permitted to see at each input
    boundary (inbox text and attachments, empty deliveries, notebook, ledger rows and totals, own
    history, score, directory, sources, phase, remaining rounds, the new result at publication) and
    requires the stored state to equal it exactly. Matching IDs or a self-consistent hash is not
    accepted as evidence that content was authorized;
  - for runs that called a provider, requires every recorded request (system and user text,
    retries and repairs included) to equal the rendering of that reconstructed state under the
    prompt templates. The renderer is the frozen rendering policy itself (agents/prompts.py); the
    state it is applied to comes from the audit's reconstruction, not from the engine.

COVERAGE AND STATUS
    audited   every applicable check passed and every required artifact was present
    partial   every check that could run passed, but a required artifact is missing: inputs.jsonl
              (constructed states), or raw_calls.jsonl for a run that called a provider.
              A recorded model run without its request log can never be "audited".
    failed    at least one check failed
The audit is of the private investigator log. The public export is validated against the event
contract separately (export/build_replay.py); it carries the source audit's result and says so.

    python -m netform.analysis.audit netform/fixtures/runs/*        # prints one line per run
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from netform.agents import prompts
from netform.contracts.validate import validate_run
from netform.engine.community import words
from netform.engine.world import METHOD_LABELS, Protocol, World, canonical, sha256

LEDGER_COLUMNS = ["record_id", "origin_lab", "generated_round", "method", "successes", "trials"]   # restated on purpose


class _Checks:
    def __init__(self):
        self.fail = defaultdict(list)
        self.names = []

    def __call__(self, name, ok, detail=""):
        if name not in self.names:
            self.names.append(name)
        if not ok and len(self.fail[name]) < 5:
            self.fail[name].append(str(detail)[:300])

    def report(self):
        return [{"check": n, "ok": not self.fail[n], "failures": self.fail[n]} for n in self.names]


def audit_events(manifest, events, inputs=None, raw=None, plan=None):
    chk = _Checks()
    rs = events[0]["payload"]
    P = Protocol(**rs["protocol"])
    RULE = (rs.get("study") or {}).get("branch_rule")          # PATCH 1
    w = World(P, rs["seed_namespace"], rs["seed_index"], [r["model_family"] for r in rs["roster"]],
              u_label=rs["label_mapping"]["U"])
    labs, T = w.labs, P.rounds
    chk("seed_and_assignments", w.seed == rs["environmental_seed"] and rs["directory_orders"] == w.directory
        and {r["id"]: r["model_family"] for r in rs["roster"]} == w.family, "seed, directory order or model slots")
    chk("protocol_hash", manifest["protocol_hash"] == "sha256:" + P.hash() == "sha256:" + rs["protocol_hash"], "")
    study = rs.get("study")
    if study is not None or manifest.get("study") is not None or plan is not None:
        # a study run must be exactly the scheduled row it says it is
        ok = (isinstance(study, dict) and manifest.get("study") == study and study.get("delta") == P.delta
              and study.get("reading_policy") == P.condition and study.get("assigned_state") == P.state)
        chk("study_metadata_matches_protocol", ok, "run_started.study, manifest.study and the protocol disagree")
        if plan is not None and isinstance(study, dict):
            row = next((r for r in plan["rows"] if r["block_id"] == study.get("block_id") and r["cell_id"] == study.get("cell_id")), None)
            blk = next((b for b in plan["block_table"] if b["block_id"] == study.get("block_id")), None)
            assign = sha256(canonical({"model_slots": w.family, "directory": w.directory, "label_mapping": rs["label_mapping"]}))
            chk("run_is_its_scheduled_row", row is not None and blk is not None and study.get("plan_hash") == plan["plan_hash"]
                and study.get("phase") == plan["phase"] and row["environmental_seed"] == w.seed and row["true_state"] == P.state
                and row["delta"] == P.delta and row["policy"] == P.condition and blk["u_label"] == w.u_label
                and blk["assignments_sha256"] == assign, "not the plan's row for this block and cell")

    records, posts = {}, {}                       # registry rebuilt from events
    ledger = {lab: {} for lab in labs}            # lab -> {record_id: True}
    score = {lab: 0 for lab in labs}
    chosen = defaultdict(dict)                    # round -> lab -> internal
    selected = defaultdict(dict)                  # effective round -> receiver -> sources
    delivered = defaultdict(lambda: defaultdict(list))   # round -> receiver -> [(source, post_id, empty)]
    held_before = {}                              # (round, lab) -> ledger ids before that round's delivery
    # independent reconstruction of each lab's permitted state
    R = {lab: {"rows": [], "totals": {m: {"records": 0, "successes": 0, "trials": 0} for m in METHOD_LABELS},
               "own": [], "score": 0, "notebook": "", "inbox": [], "new_result": None} for lab in labs}
    stored = {row["event_id"]: row for row in inputs} if inputs is not None else None
    permitted = {}                                # (round, phase, lab) -> reconstructed state
    cur_round = 0

    def acquire(lab, rec):
        r = R[lab]
        r["rows"].append([rec["record_id"], rec["origin_lab"], rec["generated_round"], rec["displayed_method"],
                          rec["successes"], rec["trials"]])
        tot = r["totals"][rec["displayed_method"]]
        tot["records"] += 1
        tot["successes"] += rec["successes"]
        tot["trials"] += rec["trials"]

    def permitted_state(lab, t, phase):
        r = R[lab]
        st = {"lab": lab, "condition": (BR.condition_key(RULE, lab, t) if RULE else P.condition),          # PATCH 2
              "phase": phase, "round": t, "rounds_total": T,
              "experiments_remaining": T - t + (1 if phase == "research" else 0),
              "task": {"known_method": w.k_label, "uncertain_method": w.u_label, "p_known": 0.5,
                       "p_high": 0.5 + P.delta, "p_low": 0.5 - P.delta, "batch": P.batch},
              "limits": {"post_words": P.post_words, "post_chars": P.post_chars, "notebook_words": P.notebook_words,
                         "notebook_chars": P.notebook_chars, "max_attachments": P.max_attachments},
              "score": r["score"], "directory": w.directory[lab],
              "receiving_this_round_from": sorted(selected[t].get(lab, [])), "inbox": r["inbox"],
              "ledger_columns": LEDGER_COLUMNS, "ledger": r["rows"], "ledger_totals": r["totals"],
              "own_experiments": r["own"], "notebook": r["notebook"]}
        if phase == "publication":
            st["new_result"] = r["new_result"]
        if RULE:          # PATCH 3
            st.update(BR.extra_state(RULE, lab, t, phase, lambda who, rr: w.display(chosen[rr][who]), labs))
        return json.loads(canonical(st))
    seq_of = defaultdict(list)                    # (round, type) -> sequences

    for e in events:
        t, typ, p = e["round"], e["type"], e["payload"]
        seq_of[(t, typ, p.get("input_phase"))].append(e["sequence"])
        if t > cur_round and e["phase"] != "terminal":      # a new round: last round's inbox and result are gone
            cur_round = t
            for lab in labs:
                R[lab]["inbox"], R[lab]["new_result"] = [], None
        if typ == "archive_generated":
            rec = p["record"]
            lab = p["owner"]
            good = (rec["record_id"] == w.record_id(lab, "archive") and rec["origin_lab"] == lab
                    and rec["successes"] == w.successes(lab, "archive", "U") and rec["trials"] == P.archive_trials
                    and rec["displayed_method"] == w.u_label and rec["generated_round"] == 0)
            chk("outcomes_regenerate_from_seed", good, rec["record_id"])
            records[rec["record_id"]] = rec
            ledger[lab][rec["record_id"]] = True
            acquire(lab, rec)
        elif typ == "post_delivered":
            if (t, p["receiver"]) not in held_before:
                held_before[(t, p["receiver"])] = set(ledger[p["receiver"]])
            delivered[t][p["receiver"]].append((p["source"], p["post_id"], p["empty"]))
            post = posts.get(p["post_id"])
            chk("deliveries_follow_selected_feeds",
                post is not None and post["author"] == p["source"] and post["round"] == t - 1
                and p["source"] in selected[t].get(p["receiver"], []) and p["source"] != p["receiver"]
                and p["empty"] == post["empty"], e["event_id"])
            if post is not None:
                R[p["receiver"]]["inbox"].append({"from": p["source"], "empty": True} if post["empty"] else {
                    "from": p["source"], "post_id": post["post_id"], "body": post["body"],
                    "attachment_ids": list(post["attachment_ids"])})
        elif typ == "record_delivered":
            r, post = p["receiver"], posts.get(p["post_id"], {})
            chk("records_travel_only_as_attachments",
                p["record_id"] in post.get("attachment_ids", []) and post.get("author") == p["immediate_sender"]
                and (p["immediate_sender"], p["post_id"], False) in delivered[t][r]
                and records.get(p["record_id"], {}).get("origin_lab") == p["origin_lab"], e["event_id"])
            first = p["record_id"] not in held_before.get((t, r), set())
            chk("first_and_repeated_arrivals", p["arrival"] == ("first" if first else "repeated"), e["event_id"])
            if p["record_id"] not in ledger[r] and p["record_id"] in records:
                acquire(r, records[p["record_id"]])
            ledger[r][p["record_id"]] = True
        elif typ == "input_committed":
            lab = p["lab"]
            chk("inputs_contain_only_visible_records", p["supplied_record_ids"] == sorted(ledger[lab]), e["event_id"])
            got = [pid for _, pid, empty in delivered[t][lab] if not empty]
            chk("inputs_contain_only_delivered_posts", p["supplied_post_ids"] == got, e["event_id"])
            chk("input_cutoff_precedes_phase", p["event_cutoff"] < e["sequence"], e["event_id"])
            exp = permitted_state(lab, t, p["input_phase"])
            permitted[(t, p["input_phase"], lab)] = exp
            if stored is not None:
                row = stored.get(e["event_id"])
                if row is None:
                    chk("stored_state_equals_reconstructed_permitted_state", False, f"{e['event_id']}: no stored state")
                else:
                    chk("stored_state_hash", sha256(row["state"]) == p["input_hash"] == row["input_hash"], e["event_id"])
                    try:
                        got = json.loads(row["state"])
                    except json.JSONDecodeError:
                        got = None
                    same = got == exp and row["state"] == canonical(exp)
                    where = "" if same or not isinstance(got, dict) else ", ".join(
                        k for k in sorted(set(got) | set(exp)) if got.get(k) != exp.get(k))
                    chk("stored_state_equals_reconstructed_permitted_state", same, f"{e['event_id']} differs at: {where}")
        elif typ == "experiment_chosen":
            chosen[t][p["lab"]] = p["internal_method"]
            chk("labels_consistent", w.display(p["internal_method"]) == p["displayed_method"], e["event_id"])
        elif typ == "experiment_completed":
            rec = p["record"]
            lab = rec["origin_lab"]
            m = chosen[t].get(lab)
            good = (m is not None and rec["record_id"] == w.record_id(lab, t) and rec["generated_round"] == t
                    and rec["successes"] == w.successes(lab, t, m) and rec["trials"] == P.batch
                    and rec["displayed_method"] == w.display(m))
            chk("outcomes_regenerate_from_seed", good, rec["record_id"])
            score[lab] += rec["successes"]
            chk("scores_recompute", p["score_increment"] == rec["successes"] and p["cumulative_score"] == score[lab], e["event_id"])
            records[rec["record_id"]] = rec
            ledger[lab][rec["record_id"]] = True
            acquire(lab, rec)
            R[lab]["own"].append([t, rec["displayed_method"], rec["successes"], rec["trials"], rec["record_id"]])
            R[lab]["score"] += rec["successes"]
            R[lab]["new_result"] = rec
        elif typ == "post_published":
            a, att = p["author"], p["attachment_ids"]
            chk("one_post_per_lab_round", p["post_id"] not in posts and p["post_id"] == w.post_id(a, t), e["event_id"])
            posts[p["post_id"]] = p
            chk("attachments_were_available_to_author", all(x in ledger[a] for x in att), e["event_id"])
            chk("post_limits", len(att) <= P.max_attachments and len(set(att)) == len(att)
                and words(p["body"]) <= P.post_words and len(p["body"]) <= P.post_chars and p["empty"] == (not p["body"].strip() and not att), e["event_id"])
        elif typ == "notebook_updated":
            chk("notebook_limits", words(p["text"]) <= P.notebook_words and len(p["text"]) <= P.notebook_chars
                and sha256(p["text"]) == p["sha256"], e["event_id"])
            R[p["lab"]]["notebook"] = p["text"]
        elif typ == "sources_selected":
            r, src = p["receiver"], p["source_ids"]
            good = r not in src and len(set(src)) == len(src) and all(s in labs for s in src) and p["effective_round"] == t + 1
            if t == T:
                good = good and src == []
            if P.condition == "random_sources":
                good = good and src == w.random_sources(r, t, p["chosen_count"])
            if P.condition == "universal_reading":      # regenerated here, not read from the engine
                good = good and src == ([] if t == T else sorted(x for x in labs if x != r))
            mode = {"random_sources": "random", "universal_reading": "imposed"}.get(P.condition, "chosen")
            good = good and p.get("selection_mode", mode) == mode
            chk("source_selection_rules", good, e["event_id"])
            selected[t + 1][r] = src
        elif typ == "round_completed":
            exp = {
                "choices": {lab: w.display(chosen[t][lab]) for lab in labs},
                "u_investigators": sum(chosen[t][lab] == "U" for lab in labs),
                "scores": score,
                "reading_adjacency": {lab: sorted(selected[t].get(lab, [])) for lab in labs},
                "delivery_adjacency": {lab: [s for s, _, empty in delivered[t][lab] if not empty] for lab in labs},
                "scheduled_next": {lab: selected[t + 1][lab] for lab in labs},
                "ledger_sizes": {lab: len(ledger[lab]) for lab in labs},
                "ledger_hashes": {lab: sha256(canonical(sorted(ledger[lab]))) for lab in labs},
            }
            for k, v in exp.items():
                chk("round_summaries_recompute", p[k] == v, f"round {t}: {k}")
            # every selected feed produced exactly one delivery, empty or not
            for lab in labs:
                chk("every_selected_feed_is_delivered",
                    sorted(s for s, _, _ in delivered[t][lab]) == sorted(selected[t].get(lab, [])), f"round {t} {lab}")
        elif typ == "run_completed":
            last = [chosen[T][lab] for lab in labs]
            cls = "all_U" if all(c == "U" for c in last) else "all_K" if all(c == "K" for c in last) else "split"
            chk("endpoint_recomputes", p["final_round_choice_class"] == cls and p["completed_rounds"] == T
                and p["community_score"] == sum(score.values())
                and p["erroneous_final_round_unanimity"] == (cls == "all_K" and P.state == "better"), "")

    # phase barriers, from the serialized order alone
    done = events[-1]["payload"]["completed_rounds"]
    for t in range(1, done + 1):
        ri, ch = seq_of[(t, "input_committed", "research")], seq_of[(t, "experiment_chosen", None)]
        ec, pi = seq_of[(t, "experiment_completed", None)], seq_of[(t, "input_committed", "publication")]
        pp, ss = seq_of[(t, "post_published", None)], seq_of[(t, "sources_selected", None)]
        full = all(len(x) == len(labs) for x in (ri, ch, ec, pi, pp, ss))
        chk("phase_barriers", full and max(ri) < min(ch) and max(ch) < min(ec) and max(ec) < min(pi)
            and max(pi) < min(pp) and max(pp) < min(ss), f"round {t}")
    if stored is not None:
        n_inputs = sum(e["type"] == "input_committed" for e in events)
        chk("stored_state_equals_reconstructed_permitted_state", len(stored) == n_inputs == len(inputs),
            "the number of stored states differs from the number of inputs")

    # recorded requests: each must be the rendering of the reconstructed permitted state
    called = any(e["type"] in ("usage_recorded", "request_failed") for e in events) or manifest["data_kind"] == "recorded_agent_run"
    if raw is not None:
        by_key = defaultdict(list)
        for rec in raw:
            by_key[rec["key"]].append(rec)
        schema_errs = {(e["round"], e["payload"]["request_phase"], e["payload"]["lab"], e["payload"]["attempt"]):
                       e["payload"].get("validation_errors") for e in events
                       if e["type"] == "request_failed" and e["payload"]["error_category"] == "schema"}
        answered = defaultdict(int)
        for e in events:
            if e["type"] == "usage_recorded":
                answered[(e["round"], e["payload"]["request_phase"], e["payload"]["lab"])] += 1
        cfg = (manifest.get("config") or {}).get("scientific_id")
        eid = manifest.get("execution_id")
        chk("recorded_requests_belong_to_this_execution",
            eid is not None and all(r.get("execution_id") == eid and str(r.get("reservation_id", "")).startswith(eid + "/")
                                    for r in raw), "a recorded request carries another execution identity")
        for (t, phase, lab), exp in permitted.items():
            recs = by_key.get(f"r{t:02d}:{phase}:{lab}", [])
            name = "recorded_requests_render_the_permitted_state"
            # the one place an input may have no request: the phase in which the run stopped before sending
            # (the budget refused the reservation, or the execution was interrupted and not resumed)
            end = events[-1]["payload"]
            unsent = (events[-1]["type"] == "run_incomplete" and end.get("failed_round") == t and end.get("failed_phase") == phase
                      and lab in (end.get("failed_labs") or [])
                      and set(str(end.get("category")).split("+")) <= {"budget_stop", "interrupted_not_resumed"})
            chk(name, bool(recs) or unsent, f"r{t} {phase} {lab}: no recorded request")
            chk("recorded_requests_match_usage_events", sum(bool(r.get("ok")) for r in recs) == answered[(t, phase, lab)],
                f"r{t} {phase} {lab}")
            system, user = prompts.system_prompt(exp), prompts.user_prompt(exp)
            last_call = None
            for i, rec in enumerate(recs):
                want = user
                if rec.get("purpose") == "repair":
                    errs = schema_errs.get((t, phase, lab, last_call["attempt"])) if last_call else None
                    want = prompts.repair_prompt(user, last_call["text"], errs) if errs else None
                chk(name, rec.get("attempt") == i and rec.get("system") == system and rec.get("user") == want
                    and rec.get("prompt_sha256") == sha256(str(rec.get("system")) + "\x1f" + str(rec.get("user"))),
                    f"r{t} {phase} {lab} attempt {i}")
                chk("recorded_requests_carry_the_run_configuration", cfg is not None and rec.get("config_id") == cfg,
                    f"r{t} {phase} {lab} attempt {i}")
                if rec.get("ok") and rec.get("purpose") == "call":
                    last_call = rec
        chk("recorded_requests_render_the_permitted_state",
            set(by_key) <= {f"r{t:02d}:{ph}:{lab}" for (t, ph, lab) in permitted}, "a recorded request has no committed input")
    checks = chk.report()
    coverage = {
        "event_log": "recomputed in full",
        "constructed_states": "every stored state equals the independently reconstructed permitted state"
        if stored is not None else "MISSING: inputs.jsonl is absent, so stored states were not compared",
        "rendered_requests": ("every recorded request equals the rendering of the reconstructed state" if raw is not None
                              else "MISSING: this run called a provider but raw_calls.jsonl is absent" if called
                              else "not applicable: no provider was called in this run"),
        "scope": "private investigator log",
    }
    missing = [k for k, v in coverage.items() if v.startswith("MISSING")]
    status = "failed" if not all(c["ok"] for c in checks) else "partial" if missing else "audited"
    return {"status": status, "coverage": coverage, "missing_artifacts": missing, "checks": checks}


def research_ledgers(events):
    """AUDIT-OWNED reconstruction, for analysis to reuse (spec 10.4): for every research input, what the lab
    was permitted to hold, rebuilt from the event log alone. It does not call the engine's state builder.

    Yields dicts: round, lab, before (records held before this round's delivery), new_peer (records first
    acquired from others in this round's delivery), ledger (everything held at the research input), and
    choice (the displayed method then chosen, or None if the research phase never committed).
    Each record appears once however often it arrived."""
    records, held, start, new, pending = {}, {}, {}, {}, []
    cur = 0
    for e in events:
        t, typ, p = e["round"], e["type"], e["payload"]
        if t > cur and e["phase"] != "terminal":
            cur = t
            start = {lab: dict(v) for lab, v in held.items()}
            new = {lab: [] for lab in held}
        if typ == "archive_generated":
            records[p["record"]["record_id"]] = p["record"]
            held.setdefault(p["owner"], {})[p["record"]["record_id"]] = p["record"]
        elif typ == "record_delivered":
            r = p["receiver"]
            if p["record_id"] not in held[r] and p["record_id"] in records:
                held[r][p["record_id"]] = records[p["record_id"]]
                new[r].append(records[p["record_id"]])
        elif typ == "input_committed" and p["input_phase"] == "research":
            pending.append({"round": t, "lab": p["lab"], "before": list(start.get(p["lab"], {}).values()),
                            "new_peer": list(new.get(p["lab"], [])), "ledger": list(held[p["lab"]].values()), "choice": None})
        elif typ == "experiment_chosen":
            for row in pending:
                if row["round"] == t and row["lab"] == p["lab"]:
                    row["choice"] = p["displayed_method"]
        elif typ == "experiment_completed":
            records[p["record"]["record_id"]] = p["record"]
            held[p["record"]["origin_lab"]][p["record"]["record_id"]] = p["record"]
    return pending


def _jsonl(path):
    if not path.exists():
        return None
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in rows if "journal_recovery" not in r]     # recovery notes are not provider attempts


def audit_run(run_dir, write=True, plan=None):
    run_dir = Path(run_dir)
    errs, manifest, events = validate_run(run_dir)
    if errs:
        result = {"status": "failed", "coverage": {}, "missing_artifacts": [],
                  "checks": [{"check": "contract", "ok": False, "failures": errs[:10]}]}
    else:
        result = audit_events(manifest, events, _jsonl(run_dir / "inputs.jsonl"), _jsonl(run_dir / "raw_calls.jsonl"), plan)
        result["checks"].insert(0, {"check": "contract", "ok": True, "failures": []})
    if write and manifest is not None:
        manifest["audit"] = {"status": result["status"], "checks_passed": sum(c["ok"] for c in result["checks"]),
                             "checks_total": len(result["checks"]),
                             "failed": [c["check"] for c in result["checks"] if not c["ok"]],
                             "coverage": result["coverage"], "missing_artifacts": result["missing_artifacts"]}
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        (run_dir / "audit.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    bad = 0
    for d in sys.argv[1:]:
        r = audit_run(d)
        n = sum(c["ok"] for c in r["checks"])
        print(f"{Path(d).name:44s} {r['status']:8s} {n}/{len(r['checks'])} checks")
        for c in r["checks"]:
            if not c["ok"]:
                bad += 1
                print("   FAILED", c["check"], c["failures"][:2])
    sys.exit(1 if bad else 0)
