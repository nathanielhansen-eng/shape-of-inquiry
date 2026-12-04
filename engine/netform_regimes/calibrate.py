"""calibrate.py: zero-bias Bayesian reference calibration for the three-communication-regimes pilot.

Free: rule-based reference agents on the unchanged netform engine. No model is called.

    python -m netform_regimes.calibrate --seeds 10000 > netform_regimes/logs/calibrate.log 2>&1

Answers shape-of-inquiry-demo-three-communication-regimes-pilot-spec-2026-11-19.md, "First step".

REFERENCE (declared before running)
  Task       K succeeds with probability 0.5. U is 0.475 or 0.525, prior 0.5 each; actually 0.525.
             Eight labs. Each lab starts with a private archive of 10 U trials (engine rule, unchanged).
  Choice     posterior-greedy on the distinct U trials in the lab's ledger. By symmetry the posterior
             exceeds 0.5 exactly when successes - failures > 0.
  Tie rule   PRIMARY "U": an exact tie goes to U (the existing soi-reference/1 rule).
             SENSITIVITY "coin": a fair coin keyed by seed, lab and round, so both arms share the draws.
  Reception  "all": the engine's universal_reading policy.
             "ring": each lab reads lab i-1 and lab i+1 on the fixed cycle lab-01..lab-08, every round.
             Archives are exchangeable across labs, so a fixed order is a random assignment.
  Reports    PRIMARY "own": a post attaches the lab's own new record, and in round 1 also its own
             archive. Nothing received is passed on. This is the classic imposed-network reference.
             SENSITIVITY "forward": the existing reference rule: own new record plus up to three most
             recent other U records in the ledger, which can pass on received records (the language
             agents' contract allows this, up to four attachments).
  Timing     the engine's one-round lag. Round 1 uses the private archive only.
  Memory     the ledger keeps every record; a record that arrives twice counts once.
  Matching   every cell uses the same worlds. Outcomes are keyed by (seed, lab, round, method, trial),
             so batch 5 and batch 2 see the first 5 or 2 trials of the batch-10 world.
  Seeds      namespace soi_calibration, indices 200001 onward: never used before, and disjoint from
             any pilot world.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

from netform.agents.rule_based import ReferenceAgent, evidence_balance, reference_attachments
from netform.engine.community import Community
from netform.engine.world import ENGINE_VERSION, Protocol, World, canonical, sha256, stream
from netform.runner.run import BASE_FAMILIES, run_direct

OUT = Path(__file__).resolve().parent / "calibration"
VERSION = "regimes-calibration/1"
DELTA, ROUNDS, CHECKPOINTS = 0.025, 80, (20, 40, 80)
BATCHES, READINGS, REPORTS, TIES = (10, 5, 2), ("all", "ring"), ("own", "forward"), ("U", "coin")
FIRST_INDEX = 200_001


class Agent(ReferenceAgent):
    def __init__(self, reading, report, tie, seed, lab, labs):
        super().__init__("greedy", "cycle" if reading == "ring" else "all", seed, lab, labs)
        self.report, self.tie = report, tie

    def research(self, st):
        b = evidence_balance(st)
        if b == 0 and self.tie == "coin":
            pick_u = stream(VERSION, "tie", self.seed, self.lab, st["round"]).random() < 0.5
        else:
            pick_u = b >= 0
        t = st["task"]
        return {"experiment": t["uncertain_method"] if pick_u else t["known_method"]}

    def publication(self, st):
        out = super().publication(st)
        if self.report == "own":
            att = [st["new_result"]["record_id"]]
            if st["round"] == 1:
                att.append(st["ledger"][0][0])      # own setup archive, the first ledger row
            out["post"]["attachment_ids"] = att
        return out


def summarize(c):
    ch = [L.choices for L in c.labs.values()]
    per_round = [sum(x[t] == "U" for x in ch) for t in range(ROUNDS)]
    row = []
    for cp in CHECKPOINTS:
        seen = per_round[:cp]
        zero = next((i for i, n in enumerate(seen) if n == 0), None)
        returned = int(zero is not None and any(n > 0 for n in seen[zero + 1:]))
        row += [seen[-1], sum(seen), 0 if zero is None else zero + 1, returned]
    return row


def _chunk(job):
    lo, hi, batch, reading, report, tie = job
    P = Protocol(delta=DELTA, state="better", batch=batch, rounds=ROUNDS,
                 condition="universal_reading" if reading == "all" else "chosen_sources")
    rows = []
    for i in range(lo, hi):
        w = World(P, "soi_calibration", i, BASE_FAMILIES, u_label="Method B")
        c = run_direct(Community(w, "calibration", "computational_baseline", log=False),
                       {lab: Agent(reading, report, tie, w.seed, lab, w.labs) for lab in w.labs})
        rows.append((i, *summarize(c)))
    return job, rows


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)


def cell_stats(rows, k):
    """k = index of the checkpoint. Columns per checkpoint: final U count, U lab-rounds, first zero round, returned."""
    cp = CHECKPOINTS[k]
    f, u, z, r = (1 + 4 * k + j for j in range(4))
    n = len(rows)
    return {"wrong_unanimity": mean_se([float(x[f] == 0) for x in rows]),
            "correct_unanimity": mean_se([float(x[f] == 8) for x in rows]),
            "unresolved": mean_se([float(0 < x[f] < 8) for x in rows]),
            "u_allocation": mean_se([x[u] / (8 * cp) for x in rows]),
            "u_disappeared": sum(x[z] > 0 for x in rows) / n,
            "u_returned": sum(x[r] for x in rows) / n}


def paired(ring, uni, k):
    f, u = 1 + 4 * k, 2 + 4 * k
    cp = CHECKPOINTS[k]
    return {"wrong_unanimity": mean_se([float(a[f] == 0) - float(b[f] == 0) for a, b in zip(ring, uni)]),
            "correct_unanimity": mean_se([float(a[f] == 8) - float(b[f] == 8) for a, b in zip(ring, uni)]),
            "u_allocation": mean_se([(a[u] - b[u]) / (8 * cp) for a, b in zip(ring, uni)])}


def fmt(ms, pct=True):
    m, s = ms
    return f"{100 * m:.1f} ({100 * s:.1f})" if pct else f"{m:.3f} ({s:.3f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    cells, files, t0 = {}, {}, time.time()
    header = "world_index," + ",".join(f"{x}_r{cp}" for cp in CHECKPOINTS
                                       for x in ("u_labs", "u_lab_rounds", "first_zero_u_round", "u_returned")) + "\n"
    with Pool(a.workers) as pool:
        for tie in TIES:
            for report in REPORTS:
                for batch in BATCHES:
                    for reading in READINGS:
                        jobs = [(lo, min(lo + 250, FIRST_INDEX + a.seeds), batch, reading, report, tie)
                                for lo in range(FIRST_INDEX, FIRST_INDEX + a.seeds, 250)]
                        rows = []
                        for _, part in pool.imap_unordered(_chunk, jobs):
                            rows += part
                        rows.sort()
                        cells[(tie, report, batch, reading)] = rows
                        name = f"tie-{tie}_report-{report}_batch{batch}_{reading}.csv.gz"
                        text = header + "".join(",".join(map(str, r)) + "\n" for r in rows)
                        with gzip.GzipFile(out / "raw" / name, "wb", mtime=0) as f:
                            f.write(text.encode())
                        files[name] = sha256(text)
                        print(f"{name} done ({time.time() - t0:.0f}s)", flush=True)

    results, md = [], []
    for tie in TIES:
        for report in REPORTS:
            md += ["", f"### Tie rule: {tie}. Reports: {report}." + ("  (PRIMARY)" if (tie, report) == ("U", "own") else "  (sensitivity)"), "",
                   "Percentages of communities, standard error in brackets. Differences are ring minus universal, paired by world.", "",
                   "| Batch | Round | Wrong unanimity: universal | ring | difference | Correct unanimity: universal | ring | difference | Unresolved: universal | ring | U allocation: universal | ring | difference | U vanished then returned: universal | ring | Screen |",
                   "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
            for batch in BATCHES:
                uni, ring = cells[(tie, report, batch, "all")], cells[(tie, report, batch, "ring")]
                per = []
                for k, cp in enumerate(CHECKPOINTS):
                    su, sr, d = cell_stats(uni, k), cell_stats(ring, k), paired(ring, uni, k)
                    per.append({"round": cp, "universal": su, "ring": sr, "ring_minus_universal": d})
                d20, d80 = per[0]["ring_minus_universal"], per[2]["ring_minus_universal"]
                screen = {"wrong_unanimity_down_10_points_at_20": d20["wrong_unanimity"][0] <= -0.10,
                          "correct_unanimity_up_10_points_at_20": d20["correct_unanimity"][0] >= 0.10,
                          "no_reversal_at_80": d80["wrong_unanimity"][0] < 0 and d80["correct_unanimity"][0] > 0}
                screen["passed"] = all(screen.values())
                results.append({"tie": tie, "report": report, "batch": batch, "checkpoints": per, "screen": screen})
                for p in per:
                    su, sr, d = p["universal"], p["ring"], p["ring_minus_universal"]
                    md.append(f"| {batch} | {p['round']} | {fmt(su['wrong_unanimity'])} | {fmt(sr['wrong_unanimity'])} | {fmt(d['wrong_unanimity'])} | "
                              f"{fmt(su['correct_unanimity'])} | {fmt(sr['correct_unanimity'])} | {fmt(d['correct_unanimity'])} | "
                              f"{fmt(su['unresolved'])} | {fmt(sr['unresolved'])} | "
                              f"{fmt(su['u_allocation'])} | {fmt(sr['u_allocation'])} | {fmt(d['u_allocation'])} | "
                              f"{100 * su['u_disappeared']:.1f} then {100 * su['u_returned']:.1f} | {100 * sr['u_disappeared']:.1f} then {100 * sr['u_returned']:.1f} | "
                              + (("PASS" if screen["passed"] else "fail: " + ", ".join(k for k, v in screen.items() if not v and k != "passed")) if p["round"] == 20 else "") + " |")
    body = {"version": VERSION, "engine_version": ENGINE_VERSION, "specification": __doc__,
            "protocol": {"delta": DELTA, "state": "better", "n_labs": 8, "archive_trials": 10, "rounds": ROUNDS,
                         "checkpoints": CHECKPOINTS, "batches": BATCHES},
            "seeds": {"namespace": "soi_calibration", "first_index": FIRST_INDEX, "count": a.seeds},
            "source_sha256": {p: sha256(Path(p).read_text()) for p in
                              ("netform_regimes/calibrate.py", "netform/agents/rule_based.py",
                               "netform/engine/world.py", "netform/engine/community.py")},
            "results": results, "raw_files_sha256": files}
    body["calibration_id"] = sha256(canonical(body))
    (out / "calibration.json").write_text(json.dumps(body, indent=1))
    (out / "calibration_tables.md").write_text("\n".join(
        ["# Three regimes pilot: Bayesian reference calibration, full tables", "",
         "Rule-based reference agents only. **No model was called. This is not a result about language agents.**", "",
         f"Calibration ID `{body['calibration_id']}`. {a.seeds} matched worlds per cell. Specification: the docstring of `netform_regimes/calibrate.py`.", "",
         "Screen (from the pilot specification): at round 20 the ring lowers wrong unanimity by at least 10 points AND raises",
         "correct unanimity by at least 10 points, and neither advantage reverses at round 80.",
         "\"U vanished then returned\": share of communities with a round in which no lab ran U, then the share in which a lab ran U again later."] + md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
