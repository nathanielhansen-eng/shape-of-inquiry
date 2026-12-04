"""Pack the parameter-space sweeps (Bayesian Zollman model, O'Connor's known-A version; 10,000 runs per cell,
cycle vs complete, run until every credence passes 0.9999 either way) into docs/data/sweeps.json as one cube:
trials per round x number of scientists x gap. Cells nobody computed are null.

Sources (all in one folder): rbo_sweep.json (trials 1000), rbo_sweep_t10.json (trials 10),
rbo_sweep_n8.json (8 scientists, every trials value), rbo_sweep_cube.jsonl (the rest).
Each cell: [[success, fail, unresolved, mean rounds] cycle, [...] complete].
Usage: python3 tools/sweeps_compact.py <folder>
"""
import json, pathlib, sys
src = pathlib.Path(sys.argv[1]); out = pathlib.Path(__file__).resolve().parent.parent / "docs/data/sweeps.json"
TRIALS = [1, 2, 5, 10, 20, 50, 100, 300, 1000]
POPS = [4, 6, 8, 10, 20, 30, 40, 60, 80, 100]
GAPS = [0.0025, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.15, 0.2]
def pack(c, k): r = c[k]["rounds"]; return [c[k]["success"], c[k]["fail"], c[k]["unresolved"], round(r, 1) if r else None]
got = {}
def add(cells):
    for c in cells:
        if c["n"] in TRIALS and c["pop"] in POPS and c["gap"] in GAPS and c.get("kind") != "trials":
            got.setdefault((c["n"], c["pop"], c["gap"]), c)
add(json.load(open(src / "rbo_sweep_n8.json"))["cells"])     # first: its 8-scientist cells are the ones quoted elsewhere
add(json.load(open(src / "rbo_sweep.json"))["cells"])
add(json.load(open(src / "rbo_sweep_t10.json"))["cells"])
cube = src / "cube" / "rbo_sweep_cube.jsonl"
if not cube.exists(): cube = src / "rbo_sweep_cube.jsonl"
if cube.exists(): add(json.loads(l) for l in open(cube) if l.strip())
cells = [[[[pack(got[(t, p, g)], "cycle"), pack(got[(t, p, g)], "complete")] if (t, p, g) in got else None
           for g in GAPS] for p in POPS] for t in TRIALS]
# Rosenstock, Bruner and O'Connor's check value lives outside the cube grid (gap 0.001); keep it for the note.
a = {(c["pop"], c["gap"], c["n"]): c for c in json.load(open(src / "rbo_sweep.json"))["cells"]}
chk = a.get((100, 0.001, 1000))
json.dump(dict(runs=10000, threshold=0.9999, trials=TRIALS, pops=POPS, gaps=GAPS, cells=cells,
               check=dict(pop=100, gap=0.001, trials=1000, complete=chk["complete"]["success"] / (chk["complete"]["success"] + chk["complete"]["fail"])) if chk else None),
          open(out, "w"), separators=(",", ":"))
have = [sum(c is not None for row in sl for c in row) for sl in cells]
print(out, out.stat().st_size, "cells per trials slice:", dict(zip(TRIALS, have)), "of", len(POPS) * len(GAPS))
