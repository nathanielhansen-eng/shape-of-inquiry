"""Recompute the parameter sweep behind Rosenstock, Bruner & O'Connor (2017), Figs 3 and 6,
for the demo site. Model: the Bala-Goyal / Zollman (2007) two-state bandit as described in
their section 2.1. A known at 0.5; B succeeds pB = 0.5 + gap; agents believe 0.5 +/- gap;
uniform random prior credences; each tester runs n binomial trials per round; Bayes on own
and neighbours' results; stop when nobody tests B (failure) or every credence > 0.9999 (success).

Usage: python rbo_sweep.py [runs]     -> writes rbo_sweep.json
"""
import json, sys, time
import numpy as np
from multiprocessing import Pool

THR = np.log(0.9999 / 0.0001)
MAX_ROUNDS = 200_000

def simulate(net, pop, gap, n, runs, seed):
    rng = np.random.default_rng(seed)
    pB = 0.5 + gap
    lr = np.log((0.5 + gap) / (0.5 - gap))
    c = rng.random((runs, pop))
    L = np.log(c / (1 - c))
    success = 0; fail = 0; rsum = 0; r = 0
    while L.shape[0] and r < MAX_ROUNDS:
        test = L > 0
        none = ~test.any(axis=1)
        if none.any():
            fail += int(none.sum()); L = L[~none]; test = test[~none]
            if not L.shape[0]: break
        r += 1
        s = rng.binomial(n, pB, size=L.shape)
        net_s = np.where(test, 2 * s - n, 0)
        if net == 'complete':
            tot = np.broadcast_to(net_s.sum(axis=1, keepdims=True), L.shape)
        else:  # cycle
            tot = net_s + np.roll(net_s, 1, axis=1) + np.roll(net_s, -1, axis=1)
        L = L + lr * tot
        done = (L > THR).all(axis=1)
        if done.any():
            k = int(done.sum()); success += k; rsum += k * r; L = L[~done]
    unresolved = int(L.shape[0])
    return dict(success=success, fail=fail, unresolved=unresolved,
                rounds=(rsum / success if success else None))

def cell(job):
    kind, pop, gap, n, runs, seed = job
    t = time.time()
    out = dict(kind=kind, pop=pop, gap=gap, n=n, runs=runs)
    for j, net in enumerate(('cycle', 'complete')):
        out[net] = simulate(net, pop, gap, n, runs, seed * 2 + j)
    out['secs'] = round(time.time() - t, 1)
    print(kind, pop, gap, n, out['cycle'], out['complete'], out['secs'], flush=True)
    return out

GAPS = [0.001, 0.0025, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.15, 0.2]
POPS = [4, 6, 10, 20, 30, 40, 60, 80, 100]
TRIALS = [10, 30, 100, 300, 1000, 3000, 10000]

if __name__ == '__main__':
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    jobs = []; seed = 1000
    for pop in POPS:
        for gap in GAPS:
            seed += 1; jobs.append(('surface', pop, gap, 1000, runs, seed))
    for n in TRIALS:
        seed += 1; jobs.append(('trials', 10, 0.01, n, runs, seed))
    jobs.sort(key=lambda j: -(j[1] ** 2) / (j[2] ** 2) / j[3])     # slowest first
    with Pool(9) as p:
        res = p.map(cell, jobs, chunksize=1)
    json.dump(dict(runs=runs, gaps=GAPS, pops=POPS, trials=TRIALS, threshold=0.9999, cells=res),
              open('rbo_sweep.json', 'w'), indent=1)
    print('DONE')
