"""Fills in the trials axis of the parameter cube (scientists x gap x trials per round) behind the
3-D explorer. Same model and cell() as rbo_sweep.py, 10,000 runs per cell, cycle vs complete.

Slices already computed elsewhere are not recomputed:
  trials 10    -> rbo_sweep_t10.json (all populations)
  trials 1000  -> rbo_sweep.json     (all populations but 8)
  population 8 -> rbo_sweep_n8.json  (every trials value)
Gap 0.0025 is left out below 10 trials per round: there it needs hundreds of thousands of rounds.

Each finished cell is appended to rbo_sweep_cube.jsonl as soon as it is done, so the run can be
stopped and resumed (finished cells are skipped).
Usage: python rbo_sweep_cube.py [runs]
"""
import json, os, sys
from multiprocessing import Pool
from rbo_sweep import cell

GAPS = [0.0025, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.15, 0.2]
POPS = [4, 6, 10, 20, 30, 40, 60, 80, 100]
TRIALS = [1, 2, 5, 20, 50, 100, 300]
OUT = 'rbo_sweep_cube.jsonl'

if __name__ == '__main__':
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            c = json.loads(line); done.add((c['pop'], c['gap'], c['n']))
    jobs = []; seed = 20000
    for n in TRIALS:
        for pop in POPS:
            for gap in GAPS:
                seed += 1
                if n < 10 and gap < 0.005: continue
                if (pop, gap, n) in done: continue
                jobs.append(('cube', pop, gap, n, runs, seed))
    jobs.sort(key=lambda j: -j[1] / (j[2] ** 2) / j[3])     # slowest first
    print(len(jobs), 'cells to run', flush=True)
    with Pool(9) as p, open(OUT, 'a') as f:
        for res in p.imap_unordered(cell, jobs, chunksize=1):
            f.write(json.dumps(res) + '\n'); f.flush()
    print('DONE')
