"""Companion to rbo_sweep.py: Rosenstock et al.'s Figure 6 axes (gap x number of scientists),
but at 10 trials per scientist per round (the pilot's setting) instead of 1,000.
Population 8 (the pilot's community size) is added to the population grid.
Gap 0.001 is left out: at 10 trials a round it needs hundreds of thousands of rounds.

Usage: python rbo_sweep_t10.py [runs]     -> writes rbo_sweep_t10.json
"""
import json, sys
from multiprocessing import Pool
from rbo_sweep import cell

N = 10
GAPS = [0.0025, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.15, 0.2]
POPS = [4, 6, 8, 10, 20, 30, 40, 60, 80, 100]

if __name__ == '__main__':
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    jobs = []; seed = 9000
    for pop in POPS:
        for gap in GAPS:
            seed += 1; jobs.append(('t10', pop, gap, N, runs, seed))
    jobs.sort(key=lambda j: -(j[1] ** 2) / (j[2] ** 2))     # slowest first
    with Pool(9) as p:
        res = p.map(cell, jobs, chunksize=1)
    json.dump(dict(runs=runs, n=N, gaps=GAPS, pops=POPS, threshold=0.9999, cells=res),
              open('rbo_sweep_t10.json', 'w'), indent=1)
    print('DONE')
