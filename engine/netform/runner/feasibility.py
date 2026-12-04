"""feasibility.py: the computer-only learning check of spec section 11.1. No model calls.

Declared rule: with the actual state "better", the all-reading rule-based baseline must place at
least 70% of its final-round choices on the uncertain method U. Test delta = 0.025 first; if it
fails, 0.05, then 0.1; take the first that passes and confirm it on fresh seeds. T and n stay fixed.
No-reading, random-reading and worse-state results are reported alongside. Nothing here asks the
networks to look like anything.

    python -m netform.runner.feasibility --seeds 10000 --out netform/feasibility
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

from ..engine.community import Community
from ..engine.world import Protocol, World
from .run import BASE_FAMILIES, make_agents, run_direct

DELTAS = [0.025, 0.05, 0.1]
THRESHOLD = 0.70


def _chunk(job):
    namespace, lo, hi, delta, state, reading, share = job
    P = Protocol(delta=delta, state=state)
    n = P.n_labs
    out = {"communities": 0, "final_u_choices": 0, "all_U": 0, "all_K": 0, "split": 0, "u_lab_rounds": 0, "score": 0}
    for i in range(lo, hi):
        w = World(P, namespace, i, BASE_FAMILIES, u_label="Method B")
        c = run_direct(Community(w, "feasibility", "computational_baseline", log=False),
                       make_agents(f"baseline-{reading}", w, share_archive=share))
        last = [L.choices[-1] for L in c.labs.values()]
        out["communities"] += 1
        out["final_u_choices"] += last.count("U")
        out[c.endpoint()] += 1
        out["u_lab_rounds"] += sum(ch == "U" for L in c.labs.values() for ch in L.choices)
        out["score"] += sum(L.score for L in c.labs.values())
    out["n_labs"], out["rounds"] = n, P.rounds
    return job, out


def cell(pool, namespace, offset, seeds, delta, state, reading, share=False, chunks=40):
    step = max(1, seeds // chunks)
    jobs = [(namespace, offset + lo, offset + min(lo + step, seeds + 1), delta, state, reading, share)
            for lo in range(1, seeds + 1, step)]
    tot = None
    for _, o in pool.imap_unordered(_chunk, jobs):
        tot = o if tot is None else {k: (tot[k] + v if k not in ("n_labs", "rounds") else v) for k, v in o.items()}
    c = tot["communities"]
    return {"delta": delta, "state": state, "reading": reading, "share_archive": share, "namespace": namespace,
            "seed_offset": offset, "communities": c,
            "final_round_u_share": tot["final_u_choices"] / (c * tot["n_labs"]),
            "all_U": tot["all_U"] / c, "all_K": tot["all_K"] / c, "split": tot["split"] / c,
            "u_share_of_lab_rounds": tot["u_lab_rounds"] / (c * tot["n_labs"] * tot["rounds"]),
            "mean_community_score": tot["score"] / c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "feasibility"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, selected, t0 = [], None, time.time()
    with Pool(a.workers) as pool:
        for k, delta in enumerate(DELTAS):
            off = k * 1_000_000          # each delta gets its own block of feasibility seeds
            primary = cell(pool, "feasibility", off, a.seeds, delta, "better", "all")
            rows.append({**primary, "role": "PRIMARY criterion"})
            for state, reading, share in (("better", "none", False), ("better", "random", False),
                                          ("better", "all", True), ("worse", "all", False),
                                          ("worse", "none", False), ("worse", "random", False)):
                rows.append({**cell(pool, "feasibility", off, a.seeds, delta, state, reading, share), "role": "reported"})
            print(f"delta {delta}: all-reading final-round U share {primary['final_round_u_share']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if primary["final_round_u_share"] >= THRESHOLD:
                conf = cell(pool, "feasibility_confirm", off, a.seeds, delta, "better", "all")
                rows.append({**conf, "role": "CONFIRMATION on fresh seeds"})
                print(f"  confirmation {conf['final_round_u_share']:.4f}", flush=True)
                if conf["final_round_u_share"] >= THRESHOLD:
                    selected = delta
                    break
    result = {"threshold": THRESHOLD, "seeds_per_cell": a.seeds, "selected_delta": selected, "rows": rows,
              "rule": "first delta in [0.025, 0.05, 0.1] whose all-reading baseline puts >= 70% of final-round "
                      "choices on U in the better state, confirmed on fresh seeds; T=20 and n=10 fixed"}
    (out / "feasibility.json").write_text(json.dumps(result, indent=1))
    md = ["# Feasibility check (computer-only, rule-based baselines)", "",
          f"Rule: {result['rule']}.", "", f"Seeds per cell: {a.seeds}. **Selected delta: {selected}**"
          + ("" if selected else " (none qualifies: stop before paid main runs and revise the protocol)"), "",
          "| delta | state | reading | share archive | final-round U share | all U | all K | split | U share of lab-rounds | role |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['delta']} | {r['state']} | {r['reading']} | {'yes' if r['share_archive'] else 'no'} | "
                  f"{r['final_round_u_share']:.3f} | {r['all_U']:.3f} | {r['all_K']:.3f} | {r['split']:.3f} | "
                  f"{r['u_share_of_lab_rounds']:.3f} | {r['role']} |")
    (out / "feasibility.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
