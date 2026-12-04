"""study_report.py: outcomes, contrasts and missing-data bounds for The Shape of Inquiry (spec sections 6 and 9).

Built from the frozen SCHEDULE, not from whatever directories exist: every scheduled row appears,
started or not. Technical completion and outcome ascertainment are kept apart: a community whose
final publication failed after all 160 research choices were committed is technically incomplete
and has a fully observed R.

PRIMARY
  R   = scored lab-round choices of the actually inferior method / 160   (lower is better)
        better-U world: inferior = K.  worse-U world: inferior = U.
  A_d = R(universal) - R(chosen) at difficulty d, within a block   (positive: choosing sources helped)
  I   = A_harder - A_easier, within a block
  Estimate of I: half the mean block value in better-U blocks plus half the mean in worse-U blocks.
  Uncertainty: 20,000 bootstrap draws of whole blocks, drawn separately within each true state.

BOUNDS. With k inferior choices among m verified choices, R lies in [k/160, (k + 160 - m)/160].
An unstarted row has [0, 1]. Bounds pass through A and I by interval subtraction and are averaged
with the same state weights over ALL scheduled blocks. Point estimates use only blocks whose
required cells are fully ascertained and are conditional on that; the bounds are what the whole
schedule supports.

SECONDARY (estimation only, never promoted after the fact): chosen-source reading fraction; U
investigation by true state; speed; and the authenticated-ledger reference diagnostics. The
diagnostics compare each choice with a posterior-greedy reference computed from the lab's own
deduplicated authenticated U records. They are not measured exploration, belief, or an
adaptiveness score: they condition on histories the treatment itself produced, and the ledger
leaves out everything said in post text.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..contracts.validate import validate_run
from ..engine.world import canonical, sha256, stream
from .audit import audit_run, research_ledgers
from .metrics import clopper_pearson, run_metrics

LAB_ROUNDS = 160
CONTRAST_CELLS = {"harder": ("cell-b", "cell-a"), "easier": ("cell-d", "cell-c")}    # (universal, chosen)
STATES = ("better", "worse")


# ---------------------------------------------------------------------------------------------
# one community
# ---------------------------------------------------------------------------------------------
def reference_posterior(B, delta):
    """P(U is better) from evidence balance B, prior 0.5. Stable for any B."""
    L = B * math.log((0.5 + delta) / (0.5 - delta))
    return 1.0 / (1.0 + math.exp(-L)) if L >= 0 else math.exp(L) / (1.0 + math.exp(L))


def balance(records, u_label):
    """B = sum(2 * successes - trials) over distinct U records (a dict by record ID removes repeats)."""
    seen = {}
    for r in records:
        if r["displayed_method"] == u_label:
            seen[r["record_id"]] = 2 * r["successes"] - r["trials"]
    return sum(seen.values())


def sustained_correct_round(choices_by_round, correct):
    """Earliest round t from which all labs choose the better method in every round t..T. None if the
    final round is not unanimous and correct, or the trajectory is incomplete. Retrospective: it can only
    be known at the end."""
    t = len(choices_by_round)
    if not choices_by_round or any(c != correct for c in choices_by_round[-1].values()):
        return None
    while t > 0 and all(c == correct for c in choices_by_round[t - 1].values()):
        t -= 1
    return t + 1


def community_outcome(manifest, events):
    """Everything the study reports about one community, from its event log."""
    rs = events[0]["payload"]
    P, study = rs["protocol"], rs.get("study") or {}
    state, delta = P["state"], P["delta"]
    u_label, k_label = rs["label_mapping"]["U"], rs["label_mapping"]["K"]
    labs, T, n = [r["id"] for r in rs["roster"]], P["rounds"], P["n_labs"]
    inferior = k_label if state == "better" else u_label
    correct = u_label if state == "better" else k_label
    chosen = {}                                     # round -> lab -> displayed method (committed research choices only)
    for e in events:
        if e["type"] == "experiment_chosen":
            chosen.setdefault(e["round"], {})[e["payload"]["lab"]] = e["payload"]["displayed_method"]
    m = sum(len(v) for v in chosen.values())
    k = sum(c == inferior for v in chosen.values() for c in v.values())
    full = m == n * T
    rounds_full = [chosen[t] for t in sorted(chosen) if len(chosen[t]) == n]
    u_by_round = [sum(c == u_label for c in v.values()) for v in rounds_full]
    out = {"run_id": manifest["run_id"], "execution_id": manifest.get("execution_id"), "data_kind": manifest["data_kind"],
           "technical_status": manifest["status"], "technical_failure": None if manifest["status"] == "complete"
           else events[-1]["payload"].get("category"),
           "study": study, "true_state": state, "delta": delta, "policy": P["condition"],
           "environmental_seed": rs["environmental_seed"],
           "verified_choices": m, "inferior_choices": k,
           "R_low": k / LAB_ROUNDS, "R_high": (k + LAB_ROUNDS - m) / LAB_ROUNDS,
           "R": k / LAB_ROUNDS if full else None, "outcome_fully_ascertained": full,
           "expected_opportunity_loss": 1600 * delta * k / LAB_ROUNDS if full else None,
           "u_investigators_by_round": u_by_round,
           "u_investigation_fraction": sum(u_by_round) / LAB_ROUNDS if full else None}
    # final-round classes and speed need the whole trajectory of research choices
    if full:
        last = rounds_full[-1]
        cls = "all_U" if all(c == u_label for c in last.values()) else "all_K" if all(c == k_label for c in last.values()) else "mixed"
        s = sustained_correct_round(rounds_full, correct)
        out.update(final_class=cls,
                   erroneous_unanimity=cls == ("all_K" if state == "better" else "all_U"),
                   correct_unanimity=cls == ("all_U" if state == "better" else "all_K"),
                   abandonment_all_K_when_U_better=(cls == "all_K") if state == "better" else None,
                   sustained_correct_round=s, success_speed_composite=s if s is not None else T + 1,
                   sustained_correct_by={str(t): s is not None and s <= t for t in (5, 10, 15, 20)})
        zero, run_len, spells = [i + 1 for i, x in enumerate(u_by_round) if x == 0], 0, []
        for x in u_by_round:
            if x == 0:
                run_len += 1
            elif run_len:
                spells.append(run_len)
                run_len = 0
        if run_len:
            spells.append(run_len)
        out.update(first_zero_u_round=zero[0] if zero else None, zero_u_spell_lengths=spells,
                   u_resumed_after_zero=bool(zero) and any(x > 0 for x in u_by_round[zero[0]:]))
    else:
        out.update(final_class=None, erroneous_unanimity=None, correct_unanimity=None,
                   abandonment_all_K_when_U_better=None, sustained_correct_round=None, success_speed_composite=None,
                   sustained_correct_by=None)
    # reading fraction: sources selected / 7 over labs and publication rounds 1..T-1 (the last cannot be read)
    sel = [len(e["payload"]["source_ids"]) for e in events if e["type"] == "sources_selected" and e["round"] < T]
    out["reading_fraction"] = sum(sel) / (len(sel) * (n - 1)) if len(sel) == n * (T - 1) else None
    out["reading_fraction_is_behaviour"] = P["condition"] == "chosen_sources"     # imposed under universal reading
    scores = {}
    for e in events:
        if e["type"] == "experiment_completed":
            scores[e["payload"]["record"]["origin_lab"]] = e["payload"]["cumulative_score"]
    out["scores"], out["community_score"] = scores, sum(scores.values())
    # nested descriptions: labs within the community, and the two model families within it. Secondary.
    # A mixed community does not show what a community of one model alone would do.
    fam = {r["id"]: r["model_family"] for r in rs["roster"]}
    per_lab = {lab: {"model_family": fam[lab], "verified_choices": sum(lab in v for v in chosen.values()),
                     "inferior_choices": sum(v.get(lab) == inferior for v in chosen.values()), "score": scores.get(lab)} for lab in labs}
    out["labs"] = per_lab
    out["by_model_family"] = {
        f: {"labs": sum(v["model_family"] == f for v in per_lab.values()),
            "inferior_share_of_verified_choices": (lambda k_, m_: k_ / m_ if m_ else None)(
                sum(v["inferior_choices"] for v in per_lab.values() if v["model_family"] == f),
                sum(v["verified_choices"] for v in per_lab.values() if v["model_family"] == f)),
            "mean_score": (lambda xs: sum(xs) / len(xs) if xs else None)([v["score"] for v in per_lab.values()
                                                                           if v["model_family"] == f and v["score"] is not None])}
        for f in sorted(set(fam.values()))}
    out["correct_method_choices_by_round"] = [sum(c == correct for c in v.values()) for v in rounds_full]
    ops = {"requests": 0, "first_attempt_valid": 0, "transport_failures": 0, "schema_failures": 0, "repairs": 0,
           "ambiguous_charges": 0, "known_cost_usd": 0.0}
    for e in events:
        p = e["payload"]
        if e["type"] == "usage_recorded":
            ops["known_cost_usd"] += p.get("billed_estimate_usd") or 0.0
            if p["attempt"] == 0:
                ops["requests"] += 1
                ops["first_attempt_valid"] += 1
        elif e["type"] == "request_failed":
            if p["error_category"] == "schema":
                ops["schema_failures"] += 1
                ops["first_attempt_valid"] -= p["attempt"] == 0
            else:
                ops["transport_failures"] += 1
                ops["requests"] += p["attempt"] == 0          # a first attempt that returned nothing still counts as a request
                ops["ambiguous_charges"] += p.get("charge_status") == "ambiguous"
        elif e["type"] == "request_repaired":
            ops["repairs"] += 1
    ops["first_attempt_valid_rate"] = ops["first_attempt_valid"] / ops["requests"] if ops["requests"] else None
    ops["denominator_note"] = ("requests = first attempts, including those that returned no output; a first attempt with "
                               "no output is not schema-valid")
    out["operations"] = ops
    out["reference_diagnostics"] = reference_diagnostics(events, u_label, delta, state)
    return out


def reference_diagnostics(events, u_label, delta, state):
    """Secondary. Choices compared with a posterior-greedy reference on the lab's own authenticated ledger."""
    cats = {"reference_favours_K": {"opportunities": 0, "chose_U": 0, "posteriors": []},
            "reference_favours_U": {"opportunities": 0, "chose_K": 0, "posteriors": []},
            "reference_tie": {"opportunities": 0, "chose_U": 0, "posteriors": []}}
    resp = {s: {"opportunities": 0, "then_chose_U": 0} for s in ("favours_U", "favours_K", "neutral", "conflicting")}
    for row in research_ledgers(events):
        if row["choice"] is None:
            continue                               # the research phase never committed: no choice to classify
        B = balance(row["ledger"], u_label)
        chose_u = row["choice"] == u_label
        c = cats["reference_favours_K" if B < 0 else "reference_favours_U" if B > 0 else "reference_tie"]
        c["opportunities"] += 1
        c["posteriors"].append(reference_posterior(B, delta))
        if B < 0 or B == 0:
            c["chose_U"] += chose_u
        else:
            c["chose_K"] += not chose_u
        # what newly arrived peer evidence said, and what was chosen next (a description, not a cause)
        signs = [2 * r["successes"] - r["trials"] for r in row["new_peer"] if r["displayed_method"] == u_label]
        if row["new_peer"]:
            kind = ("neutral" if not signs or all(x == 0 for x in signs) else
                    "conflicting" if any(x > 0 for x in signs) and any(x < 0 for x in signs) else
                    "favours_U" if sum(signs) > 0 else "favours_K")
            resp[kind]["opportunities"] += 1
            resp[kind]["then_chose_U"] += chose_u
    out = {"true_state": state}
    for name, c in cats.items():
        ps = sorted(c.pop("posteriors"))
        key = "chose_K" if name == "reference_favours_U" else "chose_U"
        c["rate"] = c[key] / c["opportunities"] if c["opportunities"] else None      # undefined, not zero
        c["reference_posterior_U_better"] = ({"min": ps[0], "median": ps[len(ps) // 2], "max": ps[-1],
                                              "mean": sum(ps) / len(ps)} if ps else None)
        out[name] = c
    out["u_choice_when_reference_favours_K"] = out["reference_favours_K"]["rate"]
    out["k_choice_when_reference_favours_U"] = out["reference_favours_U"]["rate"]
    for v in resp.values():
        v["rate_chose_U"] = v["then_chose_U"] / v["opportunities"] if v["opportunities"] else None
    out["after_new_peer_evidence"] = resp
    return out


# ---------------------------------------------------------------------------------------------
# the schedule
# ---------------------------------------------------------------------------------------------
UNSEEN = {"verified_choices": 0, "inferior_choices": 0, "R_low": 0.0, "R_high": 1.0, "R": None,
          "outcome_fully_ascertained": False}


def check_row(plan, row, block, manifest, events):
    """Is this run exactly the scheduled row? Checked field by field against the plan, not by ignoring
    whatever differs. Returns a list of problems."""
    rs = events[0]["payload"]
    P, st = rs["protocol"], rs.get("study") or {}
    fam = {r["id"]: r["model_family"] for r in rs["roster"]}
    assign = sha256(canonical({"model_slots": fam, "directory": rs["directory_orders"], "label_mapping": rs["label_mapping"]}))
    want = {"study plan": (st.get("plan_hash"), plan["plan_hash"]), "phase": (st.get("phase"), plan["phase"]),
            "block": (st.get("block_id"), row["block_id"]), "cell": (st.get("cell_id"), row["cell_id"]),
            "environmental seed": (rs["environmental_seed"], row["environmental_seed"]),
            "true state": (P["state"], row["true_state"]), "delta": (P["delta"], row["delta"]),
            "reading policy": (P["condition"], row["policy"]), "U label": (rs["label_mapping"]["U"], block["u_label"]),
            "roster and directory assignments": (assign, block["assignments_sha256"])}
    return [f"{k}: run has {a!r}, plan has {b!r}" for k, (a, b) in want.items() if a != b]


def check_configuration(expected, run_dir, row, manifest, events):
    """Is this run the configuration that was declared for its cell and true state BEFORE any outcome
    existed? Returns a list of problems. The stored configuration is not trusted on its say-so: it is
    compared with the expectation in full, and then with what the event log and the saved requests
    actually show."""
    from ..runner.config import STUDY_VARIANT_FIELDS, variant_key
    want = expected["variants"][variant_key(row["cell_id"], row["true_state"])]
    sci = want["scientific"]
    problems = []
    try:
        cfg = json.loads((Path(run_dir) / "run_config.json").read_text(encoding="utf-8"))
        got = cfg["scientific"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as e:
        return [f"configuration: no readable run_config.json ({type(e).__name__})"]
    if sha256(canonical(got)) != cfg.get("scientific_id"):
        problems.append("configuration: run_config.json does not match its own identifier")
    if got != sci:
        from ..runner.config import diff
        problems.append("configuration: not the expected one for this cell and state; differs at: " + ", ".join(diff(sci, got)[:10]))
    # what the run actually did, against the expectation (a claimed identifier is not enough)
    rs = events[0]["payload"]
    if rs["protocol"] != sci["protocol"]:
        bad = sorted(k for k in set(rs["protocol"]) | set(sci["protocol"]) if rs["protocol"].get(k) != sci["protocol"].get(k))
        problems.append("configuration: the event log's protocol differs from the expected one at: " + ", ".join(bad))
    if rs.get("engine_version") != sci.get("engine_version"):
        problems.append("configuration: engine version differs from the expected one")
    fams = [r["model_family"] for r in rs["roster"]]
    if {f: fams.count(f) for f in set(fams)} != sci["roster"]:
        problems.append("configuration: the roster differs from the expected one")
    for r in rs["roster"]:
        m = sci["models"].get(r["model_family"])
        if m is None or r.get("model_snapshot") != m.get("requested_model_id"):
            problems.append("configuration: a lab's recorded model is not the expected model")
            break
    mid = (manifest.get("config") or {}).get("scientific_id")
    if mid != want["scientific_id"]:
        problems.append("configuration: the manifest's configuration identifier is not the expected one")
    raw = Path(run_dir) / "raw_calls.jsonl"
    if raw.exists():
        ids = {json.loads(x).get("config_id") for x in raw.read_text(encoding="utf-8").splitlines() if x.strip() and "journal_recovery" not in x}
        if ids - {want["scientific_id"]}:
            problems.append("configuration: saved requests were made under another configuration")
    if sci.get("prompt_templates_sha256") != __import__("netform.agents.prompts", fromlist=["x"]).templates_hash():
        problems.append("configuration: the expected prompt templates are not the ones this code renders, so the requests cannot be verified")
    return problems


def collect(plan, out, reg=None, audit=True, expected=None):
    """One entry per scheduled row: its status on disk, and its outcome IF it is admitted.

    ADMISSION. A row's scientific outcome is admitted only when all of these hold:
      1. its event log satisfies the contract and it is exactly its scheduled row;
      2. the independent audit of its private log returned "audited" (every check passed and no
         required artifact missing: a failed audit, or a partial one, is not enough);
      3. it is exactly the configuration declared for its cell and true state before any outcome of
         the phase existed (the study freeze for the main phase; the phase's expected.json otherwise).
    Otherwise the row stays in the schedule with its status, execution identity and the reasons, its
    outcome is unknown, none of its choices count as verified, and its R is bounded by [0, 1].
    Technical completion is a separate matter: a community whose final publication failed is admitted
    with a fully observed R if it passes all three.

    audit=False is an engineering shortcut. It admits nothing: every started row is reported as
    unverified and no point estimate can be formed from it. expected: the validated expectation
    document, or None to load it from its place for the phase."""
    from ..runner.config import FreezeError, load_expected
    from ..runner.study import expected_path, materialize, row_dir, row_status
    blocks = {b["block_id"]: b for b in plan["block_table"]}
    no_expectation = None
    if expected is None:
        try:
            if reg is None:
                raise FreezeError("no registry was given, so the expected configurations cannot be validated")
            expected = load_expected(expected_path(out, plan), reg, plan)
        except FreezeError as e:
            no_expectation = f"configuration: {e}"
    rows, seen = [], {}
    for r in sorted(plan["rows"], key=lambda r: (r["block_id"], r["cell_id"])):
        d = row_dir(out, plan, r["block_id"], r["cell_id"])
        st = row_status(d)
        entry = {**r, **st, "outcome": None, "problems": [], "admitted": False, **UNSEEN}
        if st["status"] == "running" and reg is not None:
            try:        # interrupted and not resumed: rebuild what was saved, without sending anything
                materialize(d, plan, reg)
                st = row_status(d)
                entry.update(st, materialized_from_saved_responses=True)
            except Exception as e:      # noqa: BLE001  (report the problem; never guess an outcome)
                entry["problems"].append(f"could not rebuild the partial trajectory: {type(e).__name__}: {e}")
        if st["status"] in ("complete", "technically_incomplete"):
            errs, manifest, events = validate_run(d)
            if errs:
                entry["problems"].append("event log invalid: " + "; ".join(errs[:2]))
            else:
                entry["problems"] += check_row(plan, r, blocks[r["block_id"]], manifest, events)
                eid = manifest.get("execution_id")
                if eid in seen:
                    entry["problems"].append(f"execution {eid} is also registered for {seen[eid]}")
                seen[eid] = (r["block_id"], r["cell_id"])
                entry["technical_failure"] = None if manifest["status"] == "complete" else events[-1]["payload"].get("category")
                if audit:
                    res = audit_run(d, plan=plan)
                    entry["audit"] = res["status"]
                    entry["audit_failed_checks"] = [c["check"] for c in res["checks"] if not c["ok"]]
                    entry["audit_missing_artifacts"] = res.get("missing_artifacts", [])
                    if res["status"] == "failed":
                        entry["problems"].append("integrity: the independent audit failed (" + ", ".join(entry["audit_failed_checks"][:4]) + ")")
                    elif res["status"] != "audited":
                        entry["problems"].append("insufficient verification: the audit could not cover "
                                                 + ", ".join(entry["audit_missing_artifacts"] or ["required artifacts"]))
                else:
                    entry["audit"] = "skipped"
                    entry["problems"].append("not verified: the independent audit was skipped, so this outcome is not admitted")
                if no_expectation:
                    entry["problems"].append(no_expectation)
                else:
                    entry["problems"] += check_configuration(expected, d, r, manifest, events)
                if not entry["problems"]:
                    o = community_outcome(manifest, events)
                    o["network"] = run_metrics(manifest, events, null_draws=200)["network"]
                    entry["outcome"] = o
                    entry["admitted"] = True
                    entry.update({k: o[k] for k in UNSEEN})
        rows.append(entry)
    return rows


# ---------------------------------------------------------------------------------------------
# contrasts
# ---------------------------------------------------------------------------------------------
def sub(a, b):
    """Interval subtraction: [a_lo - b_hi, a_hi - b_lo]."""
    return [a[0] - b[1], a[1] - b[0]]


def block_contrasts(rows):
    """Per block: R by cell (point and bounds), A_harder, A_easier, I (point where ascertained, bounds always)."""
    by = {}
    for e in rows:
        by.setdefault(e["block_id"], {"block_id": e["block_id"], "true_state": e["true_state"], "cells": {}})
        by[e["block_id"]]["cells"][e["cell_id"]] = {"R": e["R"], "bounds": [e["R_low"], e["R_high"]], "status": e["status"],
                                                   "fully_ascertained": e["outcome_fully_ascertained"]}
    out = []
    for b in sorted(by):
        blk, c = by[b], by[b]["cells"]
        for d, (uni, cho) in CONTRAST_CELLS.items():
            ok = c[uni]["fully_ascertained"] and c[cho]["fully_ascertained"]
            blk[f"A_{d}"] = c[uni]["R"] - c[cho]["R"] if ok else None
            blk[f"A_{d}_bounds"] = sub(c[uni]["bounds"], c[cho]["bounds"])
        blk["I"] = blk["A_harder"] - blk["A_easier"] if blk["A_harder"] is not None and blk["A_easier"] is not None else None
        blk["I_bounds"] = sub(blk["A_harder_bounds"], blk["A_easier_bounds"])
        out.append(blk)
    return out


def state_weighted(values_by_state):
    """0.5 * mean(better blocks) + 0.5 * mean(worse blocks). Undefined if either state has no value:
    a state is never silently dropped."""
    if any(not values_by_state[s] for s in STATES):
        return None
    return sum(0.5 * sum(values_by_state[s]) / len(values_by_state[s]) for s in STATES)


def estimate(blocks, key, draws=20000, tag="soi"):
    """Point estimate (blocks with the needed cells fully ascertained), state-specific means, a stratified
    whole-block bootstrap interval, and the scheduled-sample bounds over every block."""
    vals = {s: [b[key] for b in blocks if b["true_state"] == s and b[key] is not None] for s in STATES}
    point = state_weighted(vals)
    lo = {s: [b[key + "_bounds"][0] for b in blocks if b["true_state"] == s] for s in STATES}
    hi = {s: [b[key + "_bounds"][1] for b in blocks if b["true_state"] == s] for s in STATES}
    out = {"estimate": point, "eligible_blocks": {s: len(vals[s]) for s in STATES},
           "scheduled_blocks": {s: sum(b["true_state"] == s for b in blocks) for s in STATES},
           "by_state": {s: (sum(vals[s]) / len(vals[s]) if vals[s] else None) for s in STATES},
           "scheduled_sample_bounds": [state_weighted(lo), state_weighted(hi)],
           "weights": "0.5 better-U, 0.5 worse-U", "conditional_on": "blocks whose required cells are fully ascertained",
           "block_values": [{"block_id": b["block_id"], "true_state": b["true_state"], "value": b[key],
                             "bounds": b[key + "_bounds"]} for b in blocks]}
    if point is None:
        out["interval95"] = None
        out["note"] = "undefined: a true state has no eligible block"
        return out
    rng = stream("soi-bootstrap", tag, key, draws)
    sims = []
    for _ in range(draws):       # whole blocks, drawn within each true state, then combined 0.5 / 0.5
        sims.append(sum(0.5 * sum(rng.choice(vals[s]) for _ in vals[s]) / len(vals[s]) for s in STATES))
    sims.sort()
    out["interval95"] = [sims[int(0.025 * draws)], sims[int(0.975 * draws) - 1]]
    out["interval_label"] = "pilot, descriptive: stratified whole-block bootstrap; not a test"
    return out


def paired_secondary(rows, measure, cell_x, cell_y, draws=20000):
    """A within-block difference of a community measure between two cells (x minus y), by true state."""
    val = {(e["block_id"], e["cell_id"]): (e["outcome"] or {}).get(measure) for e in rows}
    blocks = []
    for b in sorted({e["block_id"] for e in rows}):
        st = next(e["true_state"] for e in rows if e["block_id"] == b)
        x, y = val.get((b, cell_x)), val.get((b, cell_y))
        blocks.append({"block_id": b, "true_state": st, "v": x - y if x is not None and y is not None else None,
                       "v_bounds": [None, None]})
    vals = {s: [b["v"] for b in blocks if b["true_state"] == s and b["v"] is not None] for s in STATES}
    return {"measure": measure, "contrast": f"{cell_x} minus {cell_y}", "equal_state_weighted": state_weighted(vals),
            "by_state": {s: (sum(vals[s]) / len(vals[s]) if vals[s] else None) for s in STATES},
            "eligible_blocks": {s: len(vals[s]) for s in STATES},
            "block_values": [{"block_id": b["block_id"], "true_state": b["true_state"], "value": b["v"]} for b in blocks]}


def analyze(plan, rows, draws=20000):
    blocks = block_contrasts(rows)
    cells = {}
    for cid in sorted({e["cell_id"] for e in rows}):
        for s in STATES:
            sel = [e for e in rows if e["cell_id"] == cid and e["true_state"] == s]
            asc = [e for e in sel if e["outcome_fully_ascertained"]]
            oc = [e["outcome"] for e in asc if e["outcome"]]
            err = sum(bool(o["erroneous_unanimity"]) for o in oc)
            cells[f"{cid}|{s}"] = {
                "scheduled": len(sel), "status_counts": {k: sum(e["status"] == k for e in sel) for k in
                                                         ("not_started", "running", "technically_incomplete", "complete")},
                "outcome_fully_ascertained": len(asc),
                "mean_R": sum(e["R"] for e in asc) / len(asc) if asc else None,
                "mean_R_scheduled_bounds": [sum(e["R_low"] for e in sel) / len(sel), sum(e["R_high"] for e in sel) / len(sel)] if sel else None,
                "mean_expected_opportunity_loss": sum(o["expected_opportunity_loss"] for o in oc) / len(oc) if oc else None,
                "mean_community_score": sum(o["community_score"] for o in oc) / len(oc) if oc else None,
                "erroneous_unanimity": {"count": err, "of_ascertained": len(oc), "exact95": clopper_pearson(err, len(oc)) if oc else None,
                                        "scheduled_bounds": [err / len(sel), (err + len(sel) - len(oc)) / len(sel)] if sel else None},
                "final_classes": {k: sum(o["final_class"] == k for o in oc) for k in ("all_U", "all_K", "mixed")},
                "sustained_correct_by_round_over_scheduled": {
                    t: {"count": sum(bool(o["sustained_correct_by"][t]) for o in oc), "of_scheduled": len(sel),
                        "not_ascertained": len(sel) - len(asc)} for t in ("5", "10", "15", "20")},
                "mean_sustained_correct_round_GIVEN_SUCCESS": (lambda xs: sum(xs) / len(xs) if xs else None)(
                    [o["sustained_correct_round"] for o in oc if o["sustained_correct_round"] is not None]),
                "mean_reading_fraction": (lambda xs: sum(xs) / len(xs) if xs else None)(
                    [o["reading_fraction"] for o in oc if o["reading_fraction"] is not None]),
                "mean_u_investigation_fraction": sum(o["u_investigation_fraction"] for o in oc) / len(oc) if oc else None,
            }
    primary = {"I": estimate(blocks, "I", draws), "A_harder": estimate(blocks, "A_harder", draws),
               "A_easier": estimate(blocks, "A_easier", draws),
               "reading": "I = A_harder - A_easier; A = R(universal) - R(chosen); positive A means choosing sources "
                          "reduced inferior-method allocation. A positive I does not mean choosing helped unless the "
                          "relevant A is positive."}
    secondary = {
        "chosen_reading_fraction_harder_minus_easier": paired_secondary(rows, "reading_fraction", "cell-a", "cell-c"),
        "u_investigation_harder_minus_easier": {
            "chosen": paired_secondary(rows, "u_investigation_fraction", "cell-a", "cell-c"),
            "universal": paired_secondary(rows, "u_investigation_fraction", "cell-b", "cell-d"),
            "note": "read the by_state values: a pooled U fraction can cancel opposite responses in the two states"},
        "label": "secondary estimation targets: not confirmatory tests, and not to be promoted after the results are seen"}
    return {"study_id": plan["study_id"], "phase": plan["phase"], "plan_hash": plan["plan_hash"],
            "blocks_scheduled": plan["blocks"], "communities_scheduled": len(rows),
            "status_counts": {k: sum(e["status"] == k for e in rows) for k in
                              ("not_started", "running", "technically_incomplete", "complete", "identity_unreadable")},
            "outcomes_fully_ascertained": sum(e["outcome_fully_ascertained"] for e in rows),
            "rows_with_problems": [{"block_id": e["block_id"], "cell_id": e["cell_id"], "problems": e["problems"]}
                                   for e in rows if e["problems"]],
            "primary": primary, "cells_by_state": cells, "blocks": blocks, "secondary": secondary}


# ---------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------
def f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def write_report(plan, out, reg=None, draws=20000):
    out = Path(out)
    rows = collect(plan, out, reg)
    res = analyze(plan, rows, draws)
    from ..runner.study import phase_dir
    rep = phase_dir(out, plan) / "report"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "report.json").write_text(json.dumps(res, indent=1))
    with (rep / "communities.jsonl").open("w") as fh:
        for e in rows:
            fh.write(json.dumps(e) + "\n")
    kinds = sorted({e["outcome"]["data_kind"] for e in rows if e["outcome"]})
    md = [f"# The Shape of Inquiry: {plan['phase']} phase report", "",
          ("**SYNTHETIC FIXTURE DATA. Scripted agents, fake prices. These numbers show that the analysis runs; they say "
           "nothing about model agents.**" if kinds == ["synthetic_fixture"] else f"Data kinds: {', '.join(kinds) or 'none'}."), "",
          f"Plan `{plan['plan_hash'][:16]}`: {plan['blocks']} blocks, {len(rows)} scheduled communities. "
          f"Status: {', '.join(f'{v} {k}' for k, v in res['status_counts'].items() if v)}. "
          f"Outcome (R) fully ascertained for {res['outcomes_fully_ascertained']} of {len(rows)}. "
          f"Admitted to analysis: {sum(bool(e.get('admitted')) for e in rows)} of {len(rows)} "
          "(an outcome is admitted only if its log passed the full independent audit and its configuration is the one declared beforehand).", "",
          "## Primary", "",
          "| Contrast | Estimate | 95% interval | Eligible blocks (better / worse) | Better-U | Worse-U | Scheduled-sample bounds |",
          "|---|---:|---|---|---:|---:|---|"]
    for k, label in (("I", "I = A_harder - A_easier"), ("A_harder", "A_harder = R(universal) - R(chosen)"),
                     ("A_easier", "A_easier = R(universal) - R(chosen)")):
        e = res["primary"][k]
        iv = e["interval95"]
        b = e["scheduled_sample_bounds"]
        md.append(f"| {label} | {f(e['estimate'])} | {'n/a' if iv is None else f'{f(iv[0])} to {f(iv[1])}'} | "
                  f"{e['eligible_blocks']['better']} / {e['eligible_blocks']['worse']} | {f(e['by_state']['better'])} | "
                  f"{f(e['by_state']['worse'])} | {f(b[0])} to {f(b[1])} |")
    md += ["", "Lower R is better. Positive A means choosing sources reduced inferior-method allocation. Estimates use only",
           "blocks whose required cells are fully ascertained; the bounds cover every scheduled block. Intervals are",
           "pilot, descriptive uncertainty from a stratified whole-block bootstrap.", "",
           "## Every block", "",
           "| Block | True state | R cell-a | R cell-b | R cell-c | R cell-d | A_harder | A_easier | I | I bounds |",
           "|---|---|---|---|---|---|---:|---:|---:|---|"]
    for b in res["blocks"]:
        cell = lambda c: (f(b["cells"][c]["R"]) if b["cells"][c]["fully_ascertained"] else
                          f"[{f(b['cells'][c]['bounds'][0], 2)}, {f(b['cells'][c]['bounds'][1], 2)}] {b['cells'][c]['status']}")
        md.append(f"| {b['block_id']} | {b['true_state']} | {cell('cell-a')} | {cell('cell-b')} | {cell('cell-c')} | {cell('cell-d')} | "
                  f"{f(b['A_harder'])} | {f(b['A_easier'])} | {f(b['I'])} | {f(b['I_bounds'][0], 2)} to {f(b['I_bounds'][1], 2)} |")
    md += ["", "## Cells by true state", "",
           "| Cell | State | Scheduled | Ascertained | Mean R | Expected loss | Erroneous unanimity | Sustained-correct by 5 / 10 / 15 / 20 (of scheduled) | Reading fraction | U investigation |",
           "|---|---|---:|---:|---:|---:|---|---|---:|---:|"]
    for key, c in res["cells_by_state"].items():
        cid, s = key.split("|")
        eu = c["erroneous_unanimity"]
        sc = c["sustained_correct_by_round_over_scheduled"]
        md.append(f"| {cid} | {s} | {c['scheduled']} | {c['outcome_fully_ascertained']} | {f(c['mean_R'])} | {f(c['mean_expected_opportunity_loss'], 1)} | "
                  f"{eu['count']}/{eu['of_ascertained']} | {' / '.join(str(sc[t]['count']) for t in ('5', '10', '15', '20'))} of {c['scheduled']} | "
                  f"{f(c['mean_reading_fraction'])}{'' if cid in ('cell-a', 'cell-c') else ' (imposed)'} | {f(c['mean_u_investigation_fraction'])} |")
    sec = res["secondary"]
    r = sec["chosen_reading_fraction_harder_minus_easier"]
    md += ["", "## Secondary (estimation only)", "",
           f"- Chosen-source reading fraction, harder minus easier: {f(r['equal_state_weighted'])} "
           f"(better-U {f(r['by_state']['better'])}, worse-U {f(r['by_state']['worse'])}).",
           "- U investigation, harder minus easier, by true state: chosen "
           f"{f(sec['u_investigation_harder_minus_easier']['chosen']['by_state']['better'])} / "
           f"{f(sec['u_investigation_harder_minus_easier']['chosen']['by_state']['worse'])}; universal "
           f"{f(sec['u_investigation_harder_minus_easier']['universal']['by_state']['better'])} / "
           f"{f(sec['u_investigation_harder_minus_easier']['universal']['by_state']['worse'])} (better-U / worse-U).",
           "- Reference diagnostics and speed are in `communities.jsonl`, per community, with their denominators.", "",
           "## Reliability", "",
           "| Block | Cell | Status | Provider asked | Audit | Verified choices | Requests | First-attempt valid | Transport failures | Schema failures | Known cost | Problems |",
           "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    tot = {"requests": 0, "first_attempt_valid": 0}
    for e in rows:
        ops = (e["outcome"] or {}).get("operations") or {}
        for k in tot:
            tot[k] += ops.get(k, 0)
        fail = e.get("technical_failure")
        md.append(f"| {e['block_id']} | {e['cell_id']} | {e['status']}{' (' + fail + ')' if fail else ''}"
                  f"{' (rebuilt from saved responses)' if e.get('materialized_from_saved_responses') else ''} | "
                  f"{'yes' if e['provider_attempt_occurred'] else 'no'} | {e.get('audit') or 'n/a'} | {e['verified_choices']} | "
                  f"{ops.get('requests', 0)} | {f(ops.get('first_attempt_valid_rate'))} | {ops.get('transport_failures', 0)} | "
                  f"{ops.get('schema_failures', 0)} | {'$' + f(ops.get('known_cost_usd'), 4) if ops else 'n/a'} | {'; '.join(e['problems']) or ''} |")
    if tot["requests"]:
        md += ["", f"First-attempt schema-valid outputs over all recorded requests: {tot['first_attempt_valid']} of {tot['requests']} "
                   f"({100 * tot['first_attempt_valid'] / tot['requests']:.1f}%). A first attempt that returned no output counts as a "
                   "request and as not valid; transport failures are also listed separately above."]
    md += ["", f"Calibration `{plan['calibration_id'][:16]}`: delta_hard = {plan['delta_hard']}, delta_easy = {plan['delta_easy']} "
               "(selected computationally before any model run; see study/calibration/calibration.md)."]
    (rep / "report.md").write_text("\n".join(md) + "\n")
    return "\n".join(md)
