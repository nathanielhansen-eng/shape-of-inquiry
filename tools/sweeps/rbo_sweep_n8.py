"""Companion to rbo_sweep.py: the same model at eight researchers (the pilot's community size),
with trials per round in place of population as the second axis.
Gap (pB - 0.5) x trials per round n, pop fixed at 8, cycle vs complete, 10,000 runs per cell.
The gap 0.001 row is left out: at one or two trials per round it needs hundreds of thousands of rounds.

Usage: python rbo_sweep_n8.py [runs]     -> writes rbo_sweep_n8.json
"""
import json, sys
from multiprocessing import Pool
from rbo_sweep import cell

POP = 8
GAPS = [0.0025, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.15, 0.2]
TRIALS = [1, 2, 5, 10, 20, 50, 100, 300, 1000]

if __name__ == '__main__':
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    jobs = []; seed = 5000
    for n in TRIALS:
        for gap in GAPS:
            seed += 1; jobs.append(('n8', POP, gap, n, runs, seed))
    jobs.sort(key=lambda j: -1 / (j[2] ** 2) / j[3])     # slowest first
    with Pool(9) as p:
        res = p.map(cell, jobs, chunksize=1)
    json.dump(dict(runs=runs, pop=POP, gaps=GAPS, trials=TRIALS, threshold=0.9999, cells=res),
              open('rbo_sweep_n8.json', 'w'), indent=1)
    print('DONE')
