"""amendment.py: numbered protocol amendments that nominate a difficulty pair (Amendment 1, 17 November 2026).

An amendment does NOT rerun or replace the original calibration (study/calibration/, runner/soi_calibration.py).
That artifact, its rule and its selected pair stay exactly as they are, and the original protocol keeps using
them. An amendment is a separate, traceable route to a cell registry:

    study/amendments/amendment-01.json        what is nominated, why, and the confirmation criteria.
                                              Written and hashed BEFORE the confirmation is run.
    study/amendments/a1/confirmation.json     the one fresh-seed confirmation run, every cell, the criteria
    study/amendments/a1/raw/                  evaluated; its own hash; the amendment's hash inside it

    python -m netform.runner.amendment declare --id a1 --hard 0.025 --easy 0.1
    python -m netform.runner.amendment confirm --id a1          (reference agents only; no model, no money)
    python -m netform.runner.amendment show --id a1

HONESTY RULES, enforced here:
  - The pair is NOMINATED. Nothing in this module selects a value from data.
  - The criteria are part of the declared amendment. confirm() reads them from the hashed file; it has no
    criteria of its own.
  - One declaration and one confirmation per amendment ID. Neither is overwritten. A different pair or
    different criteria is a new amendment with a new number.
  - registry() yields the amended cells only if both files verify against their hashes, the confirmation
    belongs to that amendment, and the criteria, RE-EVALUATED from the recorded cells, all pass.
  - Fresh seeds: the confirmation uses a seed range that neither the original grid nor the original
    confirmation used (checked against the original artifact when the amendment is declared).

The reference agents, the engine and the statistics are the original calibration's own code, imported
unchanged, so the amended confirmation and the original grid measure the same thing.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from ..engine.world import NAMESPACE_SPAN, canonical, sha256
from .cells import AMENDED, CELLS, STUDY_ID, CalibrationError, load_calibration

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "study" / "amendments"
AMENDMENT_VERSION = "soi-amendment/1"
CONFIRMATION_VERSION = "soi-amendment-confirmation/1"
NUMBER = {"a1": 1}
SELECTOR = {"state": "better", "reading": "all", "choice": "greedy", "statistic": "final_round_u_fraction"}
WORSE = {"state": "worse", "reading": "all", "choice": "greedy", "statistic": "inferior_allocation_R"}

# Amendment 1, as proposed in SHAPE_OF_INQUIRY_AMENDMENT_1_PROPOSAL_2026-11-17.md and adopted by Nat.
A1 = {
    "seeds": {"namespace": "soi_confirmation", "first": 10001, "count": 10000},
    "criteria": {
        "C1_harder_in_band": {"band": [0.50, 0.70], "on": "harder", **SELECTOR,
                              "reason": "clearly harder than the original harder value (at least 15 points below its 0.85) "
                                        "while the reference community still ends on the better method at least half the time"},
        "C2_easier_at_least": {"minimum": 0.90, "on": "easier", **SELECTOR, "reason": "unchanged from the original rule"},
        "C3_separation_at_least": {"minimum": 0.15, **SELECTOR, "reason": "unchanged from the original rule"},
        "C4_replicates_grid": {"tolerance": 0.03, **SELECTOR,
                               "reason": "the grid figures for the nominated values replicate on fresh seeds"},
        "C5_worse_state_learnable": {"maximum": 0.15, "on": "both", **WORSE,
                                     "reason": "when U is actually worse the task stays learnable at both values"},
    },
    "basis": ("Nominated directly, not selected by a rule. The original rule excluded 0.025 because its reference result "
              "(0.5818) fell below a declared 0.60 floor; that floor was a design choice. The nomination was made with "
              "knowledge of the full original grid, of Nat's concern that the harder environment was not hard enough to "
              "differ from the easier one, and of the completed delta 0.05 development smoke community. The easier value "
              "follows from keeping the original easier criterion (at least 0.90, at least 0.15 above the harder value). "
              "The band in C1 was declared with knowledge of the grid: it is a replication check, not a selection."),
    "unchanged": ["communication policies", "both true states", "eight labs, four of each of two model families",
                  "twenty rounds", "ten trials per round", "model settings", "objective", "information rules"],
}


class AmendmentError(CalibrationError):
    pass


def study_id_for(aid):
    for sid, v in AMENDED.items():
        if v["amendment"] == aid:
            return sid
    raise AmendmentError(f"unknown amendment {aid!r}")


def amendment_path(aid, base=DIR):
    return Path(base) / f"amendment-{NUMBER[aid]:02d}.json"


def confirmation_dir(aid, base=DIR):
    return Path(base) / aid


def _hashed(body, key):
    return {**body, key: sha256(canonical(body))}


def _verify(doc, key, what):
    body = {k: v for k, v in doc.items() if k != key}
    if sha256(canonical(body)) != doc.get(key):
        raise AmendmentError(f"the {what} does not match its own hash")
    return doc


def pick(cells, delta, state, choice, reading):
    hits = [c for c in cells if (c["delta"], c["state"], c["choice"], c["reading"]) == (delta, state, choice, reading)]
    if len(hits) != 1:
        raise AmendmentError(f"expected one cell for delta {delta} {state} {choice} {reading}, found {len(hits)}")
    return hits[0]


def evaluate(amendment, cells):
    """The declared criteria applied to recorded cells. A pure function: nothing here chooses a threshold."""
    hard, easy = amendment["nominated"]["hard"], amendment["nominated"]["easy"]
    crit, grid = amendment["criteria"], amendment["grid_values"]
    f = {d: pick(cells, d, SELECTOR["state"], SELECTOR["choice"], SELECTOR["reading"])[SELECTOR["statistic"]] for d in (hard, easy)}
    r = {d: pick(cells, d, WORSE["state"], WORSE["choice"], WORSE["reading"])[WORSE["statistic"]] for d in (hard, easy)}
    lo, hi = crit["C1_harder_in_band"]["band"]
    tol = crit["C4_replicates_grid"]["tolerance"]
    checks = {
        "C1_harder_in_band": lo <= f[hard] <= hi,
        "C2_easier_at_least": f[easy] >= crit["C2_easier_at_least"]["minimum"],
        "C3_separation_at_least": f[easy] - f[hard] >= crit["C3_separation_at_least"]["minimum"] - 1e-12,
        "C4_replicates_grid": abs(f[hard] - grid[str(hard)]) <= tol and abs(f[easy] - grid[str(easy)]) <= tol,
        "C5_worse_state_learnable": max(r[hard], r[easy]) <= crit["C5_worse_state_learnable"]["maximum"],
    }
    if set(checks) != set(crit):
        raise AmendmentError("the amendment declares criteria this version cannot evaluate")
    return {"f_hard": f[hard], "f_easy": f[easy], "R_worse_hard": r[hard], "R_worse_easy": r[easy],
            "checks": checks, "passed": all(checks.values())}


# ---------------------------------------------------------------------------------------------
# declare
# ---------------------------------------------------------------------------------------------
def build_amendment(aid, hard, easy, spec=A1, calibration=None, declared_on=None):
    cal = calibration if calibration is not None else load_calibration()
    if not 0 < hard < easy < 0.5:
        raise AmendmentError("the nominated pair must satisfy 0 < harder < easier < 0.5")
    grid = cal["selection"]["f_by_delta"]
    if str(hard) not in grid or str(easy) not in grid:
        raise AmendmentError("both nominated values must be on the original grid, whose figures the confirmation replicates")
    seeds = spec["seeds"]
    used = cal["seeds"]
    last = seeds["first"] + seeds["count"] - 1
    for name, u in used.items():
        if u["namespace"] == seeds["namespace"] and not (seeds["first"] > u["first"] + u["count"] - 1 or last < u["first"]):
            raise AmendmentError(f"the confirmation seeds overlap the original {name} seeds")
    if seeds["first"] < 1 or last >= NAMESPACE_SPAN:
        raise AmendmentError("the confirmation seeds leave their namespace")
    body = {"amendment_version": AMENDMENT_VERSION, "amendment": aid, "number": NUMBER[aid], "study_id": study_id_for(aid),
            "amends": {"study_id": STUDY_ID, "calibration_id": cal["calibration_id"],
                       "original_pair": {"hard": cal["selection"]["hard"], "easy": cal["selection"]["easy"]},
                       "original_rule": cal["rule"]},
            "nominated": {"hard": hard, "easy": easy}, "basis": spec["basis"], "unchanged": spec["unchanged"],
            "grid_values": {str(hard): grid[str(hard)], str(easy): grid[str(easy)]},
            "criteria": spec["criteria"], "confirmation_seeds": seeds,
            "confirmation_rule": "one run; if any criterion fails the pair is not adopted and any change is a new numbered amendment",
            "declared_on": declared_on or time.strftime("%Y-%m-%d")}
    return _hashed(body, "amendment_id")


def declare(aid, hard, easy, base=DIR, **kw):
    f = amendment_path(aid, base)
    if f.exists():
        raise AmendmentError(f"{f} exists. An amendment is declared once; a different one takes a new number.")
    doc = build_amendment(aid, hard, easy, **kw)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc


def load_amendment(aid, base=DIR):
    f = amendment_path(aid, base)
    if not f.exists():
        raise AmendmentError(f"amendment {aid} has not been declared ({f})")
    try:
        doc = json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise AmendmentError(f"the amendment file is not valid JSON ({e})") from None
    if not isinstance(doc, dict) or doc.get("amendment_version") != AMENDMENT_VERSION or doc.get("amendment") != aid \
            or doc.get("study_id") != study_id_for(aid):
        raise AmendmentError("not this amendment's declaration")
    return _verify(doc, "amendment_id", "amendment")


# ---------------------------------------------------------------------------------------------
# confirm (reference agents; the original calibration's code, a fresh seed range)
# ---------------------------------------------------------------------------------------------
def run_confirmation(amendment, out_dir, workers=8, chunk=250, count=None, log=print):
    from multiprocessing import Pool

    from . import soi_calibration as cal
    seeds = amendment["confirmation_seeds"]
    first, n = seeds["first"], count or seeds["count"]
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    cells, files, t0 = [], {}, time.time()
    with Pool(workers) as pool:
        for delta in (amendment["nominated"]["hard"], amendment["nominated"]["easy"]):
            for state in cal.STATES:
                for choice in cal.CHOICES:
                    for reading in cal.READINGS:
                        jobs = [(seeds["namespace"], lo, min(lo + chunk, first + n), delta, state, choice, reading)
                                for lo in range(first, first + n, chunk)]
                        rows = []
                        for _, part in pool.imap_unordered(cal._chunk, jobs):
                            rows += part
                        rows.sort()
                        name = f"a{amendment['number']}_confirmation_delta{delta}_{state}_{choice}_{reading}.csv.gz"
                        text = "block,final_u_count,u_lab_rounds,sustained_correct_round\n" + "".join(
                            ",".join(map(str, r)) + "\n" for r in rows)
                        with gzip.GzipFile(out_dir / "raw" / name, "wb", mtime=0) as fh:
                            fh.write(text.encode())
                        files[name] = sha256(text)
                        cells.append({"delta": delta, "state": state, "choice": choice, "reading": reading,
                                      "engine_policy": cal.reference_condition(reading), **cal.stats(rows, delta, state)})
            log(f"confirmation: delta {delta} done ({time.time() - t0:.0f}s)", flush=True)
    return cells, files


def confirm(aid, base=DIR, workers=8, count=None, log=print):
    from ..agents.rule_based import REFERENCE_VERSION
    from ..engine.world import ENGINE_VERSION
    from . import soi_calibration as cal
    from .config import source_hashes
    amendment = load_amendment(aid, base)
    out = confirmation_dir(aid, base)
    if (out / "confirmation.json").exists():
        raise AmendmentError(f"{out / 'confirmation.json'} exists. The confirmation is run once and is not repeated.")
    # the reference implementation must be the one the original grid was computed with
    original = load_calibration(check_sources=True)
    if original["calibration_id"] != amendment["amends"]["calibration_id"]:
        raise AmendmentError("the original calibration is not the one this amendment was declared against")
    cells, files = run_confirmation(amendment, out, workers, count=count, log=log)
    seeds = dict(amendment["confirmation_seeds"], count=count or amendment["confirmation_seeds"]["count"])
    body = {"confirmation_version": CONFIRMATION_VERSION, "amendment": aid, "amendment_id": amendment["amendment_id"],
            "study_id": amendment["study_id"], "engine_version": ENGINE_VERSION, "reference_version": REFERENCE_VERSION,
            "reference": {"source_sha256": source_hashes(cal.SOURCES)}, "seeds": seeds,
            "complete": seeds["count"] == amendment["confirmation_seeds"]["count"],
            "result": evaluate(amendment, cells), "cells": cells, "raw_files_sha256": files,
            "run_on": time.strftime("%Y-%m-%d")}
    doc = _hashed(body, "confirmation_id")
    (out / "confirmation.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (out / "confirmation.md").write_text(report(amendment, doc), encoding="utf-8")
    return doc


def load_confirmation(aid, base=DIR, check_sources=False):
    f = confirmation_dir(aid, base) / "confirmation.json"
    if not f.exists():
        raise AmendmentError(f"amendment {aid} has no confirmation yet ({f}): it makes no delta pair available")
    try:
        doc = json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise AmendmentError(f"the confirmation is not valid JSON ({e})") from None
    if not isinstance(doc, dict) or doc.get("confirmation_version") != CONFIRMATION_VERSION:
        raise AmendmentError("not an amendment confirmation")
    _verify(doc, "confirmation_id", "confirmation")
    if check_sources:
        from .config import source_hashes
        recorded = doc["reference"]["source_sha256"]
        now = source_hashes(list(recorded))
        changed = sorted(k for k in recorded if recorded[k] != now[k])
        if changed:
            raise AmendmentError("the reference implementation has changed since the confirmation (" + ", ".join(changed) + ")")
    return doc


def registry(aid, base=DIR, check_sources=False):
    """The four cells under an amendment, or AmendmentError (a CalibrationError). Shaped like cells.registry()."""
    amendment = load_amendment(aid, base)
    conf = load_confirmation(aid, base, check_sources)
    if conf.get("amendment_id") != amendment["amendment_id"] or conf.get("study_id") != amendment["study_id"]:
        raise AmendmentError("the confirmation was not made for this amendment")
    if not conf.get("complete") or conf["seeds"] != amendment["confirmation_seeds"]:
        raise AmendmentError("the confirmation did not cover the declared seeds")
    result = evaluate(amendment, conf["cells"])          # never trust a stored verdict
    if not result["passed"] or result != conf["result"]:
        failed = [k for k, v in result["checks"].items() if not v]
        raise AmendmentError("the amendment's confirmation did not pass its declared criteria: no delta pair is available"
                             + (f" ({', '.join(failed)})" if failed else " (the stored result does not match the cells)"))
    hard, easy = amendment["nominated"]["hard"], amendment["nominated"]["easy"]
    delta = {"harder": hard, "easier": easy}
    return {"study_id": amendment["study_id"], "calibration_id": conf["confirmation_id"], "delta_hard": hard, "delta_easy": easy,
            "amendment": aid, "amendment_id": amendment["amendment_id"], "base_calibration_id": amendment["amends"]["calibration_id"],
            "cells": {cid: {**c, "delta": delta[c["difficulty"]]} for cid, c in CELLS.items()}}


def report(amendment, conf):
    hard, easy = amendment["nominated"]["hard"], amendment["nominated"]["easy"]
    res = conf["result"]
    md = [f"# The Shape of Inquiry: Amendment {amendment['number']}, fresh-seed confirmation", "",
          "Rule-based reference agents only. **No model was called. This is not a result about model agents.**", "",
          f"Amendment `{amendment['amendment_id'][:16]}`, declared {amendment['declared_on']}: harder = {hard}, easier = {easy}, "
          "nominated directly (not selected by a rule). The criteria below were declared in the amendment before this run.",
          f"Confirmation `{conf['confirmation_id'][:16]}`, run {conf['run_on']}: {conf['seeds']['count']} blocks per cell, "
          f"namespace `{conf['seeds']['namespace']}`, indices {conf['seeds']['first']} to "
          f"{conf['seeds']['first'] + conf['seeds']['count'] - 1}.", "",
          f"**{'PASSED' if res['passed'] else 'FAILED: the pair is not adopted'}**", "",
          "| Criterion | Declared | Observed | Result |", "|---|---|---|---|",
          f"| C1 harder in band | {amendment['criteria']['C1_harder_in_band']['band']} | {res['f_hard']:.4f} | {'pass' if res['checks']['C1_harder_in_band'] else 'FAIL'} |",
          f"| C2 easier at least | {amendment['criteria']['C2_easier_at_least']['minimum']} | {res['f_easy']:.4f} | {'pass' if res['checks']['C2_easier_at_least'] else 'FAIL'} |",
          f"| C3 separation at least | {amendment['criteria']['C3_separation_at_least']['minimum']} | {res['f_easy'] - res['f_hard']:.4f} | {'pass' if res['checks']['C3_separation_at_least'] else 'FAIL'} |",
          f"| C4 within tolerance of the grid | {amendment['criteria']['C4_replicates_grid']['tolerance']} of {amendment['grid_values']} | {res['f_hard']:.4f}, {res['f_easy']:.4f} | {'pass' if res['checks']['C4_replicates_grid'] else 'FAIL'} |",
          f"| C5 worse-state R at most | {amendment['criteria']['C5_worse_state_learnable']['maximum']} | {res['R_worse_hard']:.4f}, {res['R_worse_easy']:.4f} | {'pass' if res['checks']['C5_worse_state_learnable'] else 'FAIL'} |",
          "", "C1 to C4 use the mean final-round share of labs on U with U actually better, universal reading, posterior-greedy.",
          "C5 uses R, the share of scored lab-rounds on the inferior method, with U actually worse, universal reading, posterior-greedy.",
          "", "## Every cell", "",
          "| delta | state | choice | reading | final-round U share | SE | all labs wrong at the end | R | sustained-correct by round 20 |",
          "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for c in conf["cells"]:
        md.append(f"| {c['delta']} | {c['state']} | {c['choice']} | {c['reading']} | {c['final_round_u_fraction']:.4f} | "
                  f"{c['final_round_u_fraction_se']:.4f} | {c['erroneous_unanimity']:.4f} | {c['inferior_allocation_R']:.4f} | "
                  f"{c['sustained_correct_by_round']['20']:.4f} |")
    return "\n".join(md) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("declare")
    d.add_argument("--id", required=True, choices=sorted(NUMBER))
    d.add_argument("--hard", type=float, required=True)
    d.add_argument("--easy", type=float, required=True)
    c = sub.add_parser("confirm")
    c.add_argument("--id", required=True, choices=sorted(NUMBER))
    c.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("show")
    s.add_argument("--id", required=True, choices=sorted(NUMBER))
    a = ap.parse_args(argv)
    try:
        if a.cmd == "declare":
            doc = declare(a.id, a.hard, a.easy)
            print(f"{amendment_path(a.id)}\namendment {doc['amendment_id']}: harder {a.hard}, easier {a.easy}, criteria "
                  f"{sorted(doc['criteria'])}. Declared; not confirmed. It makes no delta pair available yet.")
        elif a.cmd == "confirm":
            doc = confirm(a.id, workers=a.workers)
            print(report(load_amendment(a.id), doc).split("## Every cell")[0])
        else:
            am = load_amendment(a.id)
            print(json.dumps({k: am[k] for k in ("amendment_id", "study_id", "nominated", "declared_on")}, indent=1))
            reg = registry(a.id)
            print(f"confirmed: harder {reg['delta_hard']}, easier {reg['delta_easy']} (confirmation {reg['calibration_id'][:16]})")
    except CalibrationError as e:
        raise SystemExit(f"refusing: {e}")


if __name__ == "__main__":
    main()
