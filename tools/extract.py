"""Build the site's data from the audited run folders (read-only).

Writes docs/data/index.json, docs/data/runs/<id>.json and docs/data/logs/<id>.events.jsonl.gz.

Per round and lab: the method chosen, the result, the uncertain-method evidence the lab had been supplied
when it chose (from input_committed.supplied_record_ids), Bayes's reading of that evidence (prior 1/2 on the two
possible rates, the posterior-greedy reference's tie rule: an exact tie goes to the uncertain method), the post
and notebook it wrote, and whom it received from. Checks against the published result notes are asserted.

Usage: python3 tools/extract.py <path to netform_regimes/runs/pilot>
"""
import collections, gzip, json, math, pathlib, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from redact_logs import redact_lines  # noqa: E402

SRC = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "runs/pilot")   # the engine's runs/pilot folder
OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "data"
LABS = [f"lab-{i:02d}" for i in range(1, 9)]
REGIMES = {"universal": "Universal", "chosen": "Free Choice", "ring": "Imposed Ring"}
BRANCHES = {  # folder -> (title, intervention text, window)
    "branch-unchanged": ("Control", "A control: every lab continues to receive every other lab’s posts.", None),
    "branch-ring": ("Late Imposed Ring", "From round 7, each lab receives posts only from its two fixed neighbors.", [7, 40]),
    "branch-protected": ("Assigned explorer", "lab-01, the assigned explorer, tests Method B in rounds 6–15, and the other labs are told about the assignment.", [6, 15]),
    "branch-bonus": ("Temporary bonus", "In rounds 6–15, a lab earns 1 bonus point for choosing whichever method fewer labs had chosen the round before (no bonus on a 4–4 split).", [6, 15]),
}
PRIZE_TEXT = ("From round 6 to round 40. The labs are told that after the final round the truth will be revealed, and that if Method B is the better method "
              "a prize of {p} points will be divided among them in proportion to how many trials of B each has run from round 6 on{how}. Each lab sees its own count and the count for all labs.")
PRIZES = {  # folder -> (title, points, only shared trials count)
    "branch-prize-075": ("75-point prize", 75, False),
    "branch-prize-150": ("150-point prize", 150, False),
    "branch-prize-300": ("300-point prize", 300, False),
    "branch-prize-150-shared": ("150-point prize with sharing condition", 150, True),
}
for _f, (_t, _p, _s) in PRIZES.items():
    BRANCHES[_f] = (_t, PRIZE_TEXT.format(p=_p, how=(", counting a round's trials only if the lab posted its results on the round that it ran them" if _s else "")), [6, 40])

def ring_order(world):
    ev = [json.loads(l) for l in open(SRC / f"world-{world:04d}/ring/events.jsonl")]
    adj = next(e["payload"]["delivery_adjacency"] for e in ev if e["type"] == "round_completed" and e["round"] == 2)
    order = ["lab-01"]
    while len(order) < 8:
        order.append(next(x for x in adj[order[-1]] if x not in order))
    for i, l in enumerate(order): assert set(adj[l]) == {order[i - 1], order[(i + 1) % 8]}
    return order

def run(world, folder, order):
    d = SRC / f"world-{world:04d}" / folder
    man = json.load(open(d / "manifest.json")); ev = [json.loads(l) for l in open(d / "events.jsonl")]
    U = man["task"]["uncertain_method"]; delta = man["task"]["delta"]
    K = "Method A" if U == "Method B" else "Method B"
    lr = math.log((0.5 + delta) / (0.5 - delta))
    rec, archive, choice, succ, supplied, post, nb, src = {}, {}, {}, {}, {}, {}, {}, {}
    own, attached = {}, {}        # (round, lab) -> the lab's new record id; whether its post that round attached it
    for e in ev:
        t, p, r = e["type"], e["payload"], e.get("round")
        if t == "archive_generated":
            x = p["record"]; rec[x["record_id"]] = (x["displayed_method"] == U, x["successes"], x["trials"])
            archive[p["owner"]] = x["successes"]
        elif t == "experiment_chosen": choice[(r, p["lab"])] = p["internal_method"]
        elif t == "experiment_completed":
            x = p["record"]; rec[x["record_id"]] = (x["displayed_method"] == U, x["successes"], x["trials"])
            succ[(r, e["actor_lab"])] = x["successes"]; own[(r, e["actor_lab"])] = x["record_id"]
        elif t == "input_committed" and p["input_phase"] == "research": supplied[(r, p["lab"])] = set(p["supplied_record_ids"])
        elif t == "post_published":
            attached[(r, p["author"])] = own.get((r, p["author"])) in p["attachment_ids"]
            post[(r, p["author"])] = dict(b=p["body"], a=[[k.split(":", 1)[1], v] for k, v in p.get("attachment_kinds", {}).items()])
        elif t == "notebook_updated": nb[(r, p["lab"])] = p["text"]
        elif t == "round_completed": src[r] = p["delivery_adjacency"]
    R = man["protocol"]["rounds"]; rounds = []
    for r in range(1, R + 1):
        row = dict(c="", s=[], h=[], p=[], post=[], nb=[], src=[])
        for lab in order:
            s = n = 0
            for i in supplied[(r, lab)]:
                isU, a, b = rec[i]
                if isU: s += a; n += b
            row["c"] += choice[(r, lab)]; row["s"].append(succ[(r, lab)]); row["h"].append([s, n])
            row["p"].append(round(1 / (1 + math.exp(-(2 * s - n) * lr)), 3))
            row["post"].append(post.get((r, lab))); row["nb"].append(nb.get((r, lab)))
            row["src"].append([order.index(x) for x in src[r][lab]])
        rounds.append(row)
    fam = {l["id"]: l["model_family"] for l in man["labs"]}
    onU = [row["c"].count("U") for row in rounds]
    out = dict(world=world, U=U, K=K, delta=delta, rounds_total=R, labs=order,
               models=[{"sonnet": "Claude Sonnet 5.5", "terra": "GPT-6.1 Terra"}.get(fam[l], fam[l]) for l in order],
               archive=[archive[l] for l in order], onU=onU, final=onU[-1],
               cost=round(man.get("cost_usd") or 0, 2), rounds=rounds)
    if folder in PRIZES:      # per round: did each lab attach its own new result; trials counted toward the prize so far
        _, points, shared_only = PRIZES[folder]
        counted = [0] * 8; held_back = tested = 0
        for r, row in enumerate(rounds, 1):
            row["att"] = [int(attached[(r, lab)]) for lab in order]
            if r >= 6:
                for i, ch in enumerate(row["c"]):
                    if ch == "U":
                        tested += 1; held_back += not row["att"][i]
                        if row["att"][i] or not shared_only: counted[i] += 10
                row["pz"] = list(counted)
        out["prize"] = dict(points=points, shared_only=shared_only, results=tested, not_attached=held_back,
                            counted=counted, paid=[round(points * c / sum(counted), 2) if sum(counted) else 0 for c in counted])
    return out, ev

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for world in (501, 502, 503, 504):
        order = ring_order(world)
        folders = list(REGIMES) + (list(BRANCHES) if world == 504 else [])
        for f in folders:
            data, ev = run(world, f, order)
            rid = f"w{world}-{f.replace('branch-', 'rescue-')}"
            if f in REGIMES:
                data.update(id=rid, kind="pilot", regime=f, title=f"World {world} · {REGIMES[f]}")
            else:
                title, text, window = BRANCHES[f]
                data.update(id=rid, kind="rescue", regime=f, title=f"World {world} intervention · {title}", intervention=text,
                            window=window, branch_round=5)
                if f == "branch-protected":
                    data["assigned"] = {"lab": "lab-01", "rounds": window}
                if f == "branch-bonus":  # recompute bonus points with the frozen rule (branch_rules.bonus_for)
                    pts = [[0] * 8 for _ in data["rounds"]]
                    for t in range(window[0], window[1] + 1):
                        prev = data["rounds"][t - 2]["c"]; u, k = prev.count("U"), prev.count("K")
                        fewer = None if u == k else ("U" if u < k else "K")
                        for i, ch in enumerate(data["rounds"][t - 1]["c"]):
                            if fewer and ch == fewer: pts[t - 1][i] = 1
                    for row, p in zip(data["rounds"], pts): row["bonus"] = p
                    data["bonus_total"] = sum(map(sum, pts))
            (OUT / "runs" / f"{rid}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
            (OUT / "logs").mkdir(exist_ok=True)
            with open(SRC / f"world-{world:04d}" / f / "events.jsonl", encoding="utf-8") as fi, \
                    gzip.open(OUT / "logs" / f"{rid}.events.jsonl.gz", "wt", encoding="utf-8") as fo:
                fo.writelines(redact_lines(fi))          # provider request/response ids -> "redacted"
            index.append({k: data[k] for k in ("id", "kind", "regime", "title", "world", "U", "onU", "final", "cost")} |
                         ({"intervention": data["intervention"], "window": data["window"]} if data["kind"] == "rescue" else {}) |
                         ({"prize": {k: data["prize"][k] for k in ("points", "shared_only", "results", "not_attached")}} if "prize" in data else {}))
            print(rid, "U shown as", data["U"], "on U:", data["onU"][:16], "final", data["final"])
    json.dump(dict(runs=index), open(OUT / "index.json", "w"), separators=(",", ":"))
    return {r["id"]: r for r in index}

if __name__ == "__main__":
    I = main()
    # checks against the published notes (PILOT_RESULTS, RESCUE_RESULTS, WORLD_504_TRACE)
    assert I["w504-universal"]["onU"][:5] == [8, 5, 0, 0, 0] and I["w504-universal"]["final"] == 0
    assert I["w504-chosen"]["onU"][:5] == [8, 0, 4, 1, 0] and I["w504-chosen"]["final"] == 0
    assert I["w504-ring"]["onU"][:12] == [8, 7, 3, 3, 3, 3, 2, 2, 1, 4, 5, 5] and I["w504-ring"]["final"] == 8
    assert I["w504-rescue-protected"]["onU"][5:15] == [1, 1, 1, 1, 1, 5, 8, 8, 8, 8]
    assert I["w504-rescue-bonus"]["onU"][5:15] == [8, 0, 7, 1, 8, 0, 8, 1, 7, 1]
    assert all(I[f"w504-rescue-{b}"]["onU"][5:] == [0] * 35 for b in ("unchanged", "ring"))
    b = json.load(open(OUT / "runs" / "w504-rescue-bonus.json")); assert b["bonus_total"] == 75, b["bonus_total"]
    # the prize branches (netform_regimes prize_branch report; revision notes of 2026-12-01)
    assert I["w504-rescue-prize-075"]["onU"][5:12] == [8, 1, 2, 4, 4, 1, 0] and I["w504-rescue-prize-075"]["final"] == 0
    assert I["w504-rescue-prize-150"]["onU"][5:12] == [8, 2, 2, 2, 1, 1, 2] and I["w504-rescue-prize-150"]["final"] == 0
    assert I["w504-rescue-prize-300"]["onU"][5:12] == [8, 2, 4, 8, 8, 4, 8] and I["w504-rescue-prize-300"]["onU"][12:] == [8] * 28
    assert I["w504-rescue-prize-150-shared"]["onU"][5:14] == [5, 1, 6, 1, 1, 2, 1, 4, 7] and I["w504-rescue-prize-150-shared"]["onU"][14:] == [8] * 26
    for k, (n, miss, total) in {"075": (20, 4, 200), "150": (41, 27, 410), "300": (266, 18, 2660), "150-shared": (236, 0, 2360)}.items():
        z = json.load(open(OUT / "runs" / f"w504-rescue-prize-{k}.json"))["prize"]
        assert (z["results"], z["not_attached"], sum(z["counted"])) == (n, miss, total), (k, z)
    u = json.load(open(OUT / "runs" / "w504-universal.json")); assert u["archive"] and sum(u["archive"]) == 36
    assert all(h == [94, 210] for h in u["rounds"][5]["h"]), u["rounds"][5]["h"]   # round 6 decision: 94/210 held
    assert all(I[f"w{w}-{r}"]["final"] == 8 for w in (501, 502, 503) for r in REGIMES)
    print("all checks pass")
