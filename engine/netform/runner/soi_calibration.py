"""soi_calibration.py: computational condition selection for The Shape of Inquiry (spec section 7).

Free: rule-based reference agents only, no model calls.

    python -m netform.runner.soi_calibration --seeds 10000        # about 10 minutes on 8 cores

Grid: delta in 0.01, 0.025, 0.05, 0.1, 0.2; both true states; six references (posterior-greedy with
ties to U, or that choice flipped with probability 0.10; reading nobody, everyone, or two cycle
neighbours). The same calibration blocks (seeds) are used in every cell, so cells are matched.

SELECTION RULE (version 1.0). Uses ONLY the better-U, universal-reading, posterior-greedy
reference, and only its mean final-round U-choice fraction f(delta):
  1. harder = the smallest candidate with f in [0.60, 0.85];
  2. easier = the smallest larger candidate with f >= 0.90 and f >= f(harder) + 0.15;
  3. if either does not exist, the declared grid has failed: stop and report;
  4. the pair must satisfy the same three conditions on fresh confirmation seeds.
Speed and every other reference are reported and do not enter the selection.

The result is written to netform/study/calibration/ with the raw per-community summaries and
hashes. runner/cells.py makes a delta pair available to the study only if this artifact verifies
and both selection and confirmation passed. The legacy feasibility result (feasibility/) is left
untouched and is not binding here.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

from ..agents.rule_based import REFERENCE_VERSION, ReferenceAgent, reference_condition
from ..engine.community import Community
from ..engine.world import ENGINE_VERSION, Protocol, World, canonical, sha256
from .run import BASE_FAMILIES, run_direct

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "study" / "calibration"
CALIBRATION_VERSION = "soi-calibration/1"
STUDY_ID = "shape-of-inquiry/v1"
GRID = [0.01, 0.025, 0.05, 0.1, 0.2]
CHOICES = ["greedy", "flip"]
READINGS = ["none", "cycle", "all"]
STATES = ["better", "worse"]
RULE = {"selector": {"state": "better", "reading": "all", "choice": "greedy", "statistic": "mean final-round U-choice fraction"},
        "hard_interval": [0.60, 0.85], "easy_minimum": 0.90, "minimum_separation": 0.15}
SOURCES = ["agents/rule_based.py", "engine/world.py", "engine/community.py", "runner/soi_calibration.py"]


def select_pair(f_by_delta, rule=RULE):
    """The declared rule, as a pure function of {delta: f}. Returns a dict with hard, easy (or None)
    and the reason when the grid fails. Interval ends and thresholds are inclusive."""
    lo, hi = rule["hard_interval"]
    ds = sorted(f_by_delta)
    hard = next((d for d in ds if lo <= f_by_delta[d] <= hi), None)
    if hard is None:
        return {"hard": None, "easy": None, "passed": False,
                "reason": f"no candidate has a final-round U fraction in [{lo}, {hi}]"}
    easy = next((d for d in ds if d > hard and f_by_delta[d] >= rule["easy_minimum"]
                 and f_by_delta[d] - f_by_delta[hard] >= rule["minimum_separation"] - 1e-12), None)
    if easy is None:
        return {"hard": hard, "easy": None, "passed": False,
                "reason": f"no candidate above {hard} reaches {rule['easy_minimum']} with a separation of {rule['minimum_separation']}"}
    return {"hard": hard, "easy": easy, "passed": True, "reason": "selected by the declared rule"}


def confirm_pair(hard, easy, f_hard, f_easy, rule=RULE):
    lo, hi = rule["hard_interval"]
    checks = {"hard_in_interval": lo <= f_hard <= hi, "easy_at_least_minimum": f_easy >= rule["easy_minimum"],
              "separation": f_easy - f_hard >= rule["minimum_separation"] - 1e-12}
    return {"hard": hard, "easy": easy, "f_hard": f_hard, "f_easy": f_easy, "checks": checks, "passed": all(checks.values())}


def summarize_community(c, state):
    """(final U count, U lab-rounds, sustained-correct round or 0). Everything else derives from these."""
    ch = [L.choices for L in c.labs.values()]
    good = "U" if state == "better" else "K"
    t = len(ch[0])
    if all(x[-1] == good for x in ch):
        while t > 0 and all(x[t - 1] == good for x in ch):
            t -= 1
        sustained = t + 1
    else:
        sustained = 0
    return sum(x[-1] == "U" for x in ch), sum(x.count("U") for x in ch), sustained


def _chunk(job):
    namespace, lo, hi, delta, state, choice, reading = job
    P = Protocol(delta=delta, state=state, condition=reference_condition(reading))
    rows = []
    for i in range(lo, hi):
        w = World(P, namespace, i, BASE_FAMILIES, u_label="Method B")
        c = run_direct(Community(w, "calibration", "computational_baseline", log=False),
                       {lab: ReferenceAgent(choice, reading, w.seed, lab, w.labs) for lab in w.labs})
        rows.append((i, *summarize_community(c, state)))
    return job, rows


def stats(rows, delta, state, n_labs=8, rounds=20, batch=10):
    """Community-level summaries. Standard errors treat the COMMUNITY as the unit, never the lab."""
    n = len(rows)
    lab_rounds = n_labs * rounds

    def mean_se(xs):
        m = sum(xs) / n
        return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else float("nan")
    fu = [r[1] / n_labs for r in rows]
    R = [((lab_rounds - r[2]) if state == "better" else r[2]) / lab_rounds for r in rows]
    f_m, f_se = mean_se(fu)
    r_m, r_se = mean_se(R)
    all_u, all_k = sum(r[1] == n_labs for r in rows) / n, sum(r[1] == 0 for r in rows) / n
    sus = [r[3] for r in rows]
    ok = [s for s in sus if s]
    return {"communities": n, "final_round_u_fraction": f_m, "final_round_u_fraction_se": f_se,
            "final_all_U": all_u, "final_all_K": all_k, "final_mixed": 1 - all_u - all_k,
            "erroneous_unanimity": all_k if state == "better" else all_u,
            "inferior_allocation_R": r_m, "inferior_allocation_R_se": r_se,
            "expected_opportunity_loss_per_community": lab_rounds * batch * delta * r_m,
            "sustained_correct_by_round": {str(t): sum(0 < s <= t for s in sus) / n for t in (5, 10, 15, 20)},
            "mean_sustained_correct_round_given_success": sum(ok) / len(ok) if ok else None,
            "sustained_correct_successes": len(ok),
            "success_speed_composite_mean": sum(s or rounds + 1 for s in sus) / n}


def run_cells(pool, namespace, seeds, deltas, out_dir, tag, chunk=250, log=print):
    cells, files, t0 = [], {}, time.time()
    for delta in deltas:
        for state in STATES:
            for choice in CHOICES:
                for reading in READINGS:
                    jobs = [(namespace, lo, min(lo + chunk, seeds + 1), delta, state, choice, reading)
                            for lo in range(1, seeds + 1, chunk)]
                    rows = []
                    for _, part in pool.imap_unordered(_chunk, jobs):
                        rows += part
                    rows.sort()
                    name = f"{tag}_delta{delta}_{state}_{choice}_{reading}.csv.gz"
                    text = "block,final_u_count,u_lab_rounds,sustained_correct_round\n" + "".join(
                        ",".join(map(str, r)) + "\n" for r in rows)
                    with gzip.GzipFile(out_dir / "raw" / name, "wb", mtime=0) as f:
                        f.write(text.encode())
                    files[name] = sha256(text)
                    cells.append({"delta": delta, "state": state, "choice": choice, "reading": reading,
                                  "engine_policy": reference_condition(reading), **stats(rows, delta, state)})
        log(f"{tag}: delta {delta} done ({time.time() - t0:.0f}s)", flush=True)
    return cells, files


def pick(cells, delta, state="better", choice="greedy", reading="all"):
    return next(c for c in cells if (c["delta"], c["state"], c["choice"], c["reading"]) == (delta, state, choice, reading))


def table(cells):
    md = ["| delta | state | choice | reading | final-round U fraction (SE) | all U | all K | mixed | erroneous unanimity | R (SE) | expected loss | sustained-correct by 5 / 10 / 15 / 20 | mean sustained round, given success |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for c in cells:
        s = c["sustained_correct_by_round"]
        ms = c["mean_sustained_correct_round_given_success"]
        md.append(f"| {c['delta']} | {c['state']} | {c['choice']} | {c['reading']} | {c['final_round_u_fraction']:.3f} ({c['final_round_u_fraction_se']:.3f}) | "
                  f"{c['final_all_U']:.3f} | {c['final_all_K']:.3f} | {c['final_mixed']:.3f} | {c['erroneous_unanimity']:.3f} | "
                  f"{c['inferior_allocation_R']:.3f} ({c['inferior_allocation_R_se']:.3f}) | {c['expected_opportunity_loss_per_community']:.1f} | "
                  f"{s['5']:.2f} / {s['10']:.2f} / {s['15']:.2f} / {s['20']:.2f} | {'n/a' if ms is None else f'{ms:.1f}'} |")
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    from .config import source_hashes
    with Pool(a.workers) as pool:
        grid, files = run_cells(pool, "soi_calibration", a.seeds, GRID, out, "grid")
        f = {d: pick(grid, d)["final_round_u_fraction"] for d in GRID}
        selection = {**select_pair(f), "f_by_delta": {str(d): f[d] for d in GRID}}
        confirmation, conf_cells = {"passed": False, "reason": "not run: the grid selected no pair"}, []
        if selection["passed"]:
            conf_cells, more = run_cells(pool, "soi_confirmation", a.seeds, [selection["hard"], selection["easy"]], out, "confirmation")
            files.update(more)
            confirmation = confirm_pair(selection["hard"], selection["easy"],
                                        pick(conf_cells, selection["hard"])["final_round_u_fraction"],
                                        pick(conf_cells, selection["easy"])["final_round_u_fraction"])
    body = {"calibration_version": CALIBRATION_VERSION, "study_id": STUDY_ID, "engine_version": ENGINE_VERSION,
            "reference_version": REFERENCE_VERSION,
            "reference": {"choices": {"greedy": "posterior-greedy on the deduplicated authenticated ledger, ties to U",
                                      "flip": "the greedy choice replaced by the other method with probability 0.10 each round"},
                          "readings": {"none": "reads nobody", "cycle": "reads the two neighbours on the fixed eight-lab cycle",
                                       "all": "the engine's universal_reading policy"},
                          "publication": "empty text; current own record, then up to three most recent distinct eligible U "
                                         "records other than it (descending generated round, ties ascending record ID)",
                          "protocol": Protocol().as_dict(), "source_sha256": source_hashes(SOURCES)},
            "grid": GRID, "rule": RULE,
            "seeds": {"grid": {"namespace": "soi_calibration", "first": 1, "count": a.seeds},
                      "confirmation": {"namespace": "soi_confirmation", "first": 1, "count": a.seeds}},
            "selection": selection, "confirmation": confirmation,
            "passed": bool(selection["passed"] and confirmation["passed"]),
            "grid_cells": grid, "confirmation_cells": conf_cells, "raw_files_sha256": files}
    body["calibration_id"] = sha256(canonical(body))
    (out / "calibration.json").write_text(json.dumps(body, indent=1))
    md = ["# The Shape of Inquiry: computational condition selection", "",
          "Rule-based reference agents only. **No model was called. This is not a result about model agents.**", "",
          f"Calibration ID `{body['calibration_id']}`. {a.seeds} matched blocks per cell.", "",
          "## Selection", "",
          "Rule: only the better-U, universal-reading, posterior-greedy reference. Harder = smallest delta with a final-round",
          "U fraction in [0.60, 0.85]. Easier = smallest larger delta with at least 0.90 and at least 0.15 above the harder one.", "",
          "| delta | final-round U fraction |", "|---|---:|"] + [f"| {d} | {f[d]:.4f} |" for d in GRID] + [""]
    if selection["passed"]:
        md += [f"**Selected: harder = {selection['hard']}, easier = {selection['easy']}.**", "",
               f"Confirmation on fresh seeds: harder {confirmation['f_hard']:.4f}, easier {confirmation['f_easy']:.4f}. "
               + ("**Passed**" if confirmation["passed"] else "**FAILED**: a documented protocol revision is needed before paid main runs")
               + f" ({', '.join(k + ('' if v else ' FAILED') for k, v in confirmation['checks'].items())}).", ""]
    else:
        md += [f"**The declared grid failed: {selection['reason']}.** No pair is available to the study.", ""]
    md += ["## Full grid", ""] + table(grid) + ["", "## Confirmation cells", ""] + (table(conf_cells) if conf_cells else ["not run"])
    md += ["", "R is the share of the 160 scored lab-rounds spent on the method that is actually inferior. Expected loss is",
           "1600 x delta x R successes per community. Standard errors treat the community as the unit. The mean sustained",
           "round is conditional on success and cannot show that one policy learns faster overall."]
    (out / "calibration.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:24]))


if __name__ == "__main__":
    main()
