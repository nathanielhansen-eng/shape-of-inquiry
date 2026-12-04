"""intervention_batch.py: one roster, several arms (run_config files), many worlds. Built for the 504-like study.

    P=../../.venv/bin/python                                                   # run from testbed/swarm/
    $P -m netform_regimes.intervention_batch screen  BASE --to 300 --want 5     # free: find 504-like worlds
    $P -m netform_regimes.intervention_batch batch   STUDY [--fixture]          # fixture: free, scripted agents
    $P -m netform_regimes.intervention_batch batch   STUDY --cap C --project-cap P --confirm-paid
    $P -m netform_regimes.intervention_batch summary STUDY                      # free: the results table

screen runs the posterior-greedy reference (free, no model) on custom worlds 1, 2, ... under the BASE config and keeps
the worlds where it behaves as on the pilot's world 504: every lab is off the better (uncertain) method by round
LOCK_BY and none ever returns. The rule is fixed before looking, the worlds are taken in index order, and the first
`want` that qualify are taken, so nothing is hand-picked. It writes the screen to study/screens/.

A STUDY file names the arms (config files, the first is the no-change arm) and the worlds ("custom:N" or
"pilot:504"). batch runs every (world, arm) not yet run, world by world, the arms of a world in a keyed shuffled
order (as in the pilot), each through run_config.execute, so every run gets that module's audit. It stops at the
first run that does not complete or fails its audit, and before any run that could take the project past its cap
(the spend guard also refuses each request that would). A world's draws are fixed by its seed, so arms on the same
world are paired: they differ only in the rule and in what the models do.

Additive: no parent, pilot or run_config behaviour changes for existing runs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from netform.engine.world import canonical, sha256, stream

from . import regimes as R
from . import run_config as RC

ROOT = RC.ROOT
LOCK_BY = 5                  # rounds: the reference is off the better method in every lab by this round...
WORST_CASE_RUN = 1.50        # USD held back per run before starting it (runs so far: about $0.57)


def parse_world(s):
    kind, _, n = s.partition(":")
    ns = {"custom": "custom", "pilot": R.PILOT_NAMESPACE}.get(kind)
    if ns is None or not n.isdigit():
        raise SystemExit(f"world {s!r}: write custom:N or pilot:N")
    return ns, int(n)


def tag(ns, index):
    return f"{'pilot' if ns == R.PILOT_NAMESPACE else 'custom'}:{index}"


def locked_wrong(onU, state, n):
    """The reference abandons the better method in every lab by LOCK_BY and never returns to it."""
    better = onU if state == "better" else [n - x for x in onU]
    first = next((t for t, x in enumerate(better) if x == 0), None)
    return first is not None and first < LOCK_BY and not any(better[first:])


# ---------------------------------------------------------------------------------------------
def cmd_screen(a):
    spec = RC.load(a.config)
    if spec["explorer"] or spec["bonus"] or spec["network"] != "universal":
        raise SystemExit("screen with the no-change arm: universal reading, no incentive")
    rows, keep = [], []
    ref504 = RC.same_world_reference(spec, R.PILOT_NAMESPACE, 504)
    for i in range(1, a.to + 1):
        ref = RC.same_world_reference(spec, "custom", i)
        ok = locked_wrong(ref["onU"], spec["state"], spec["labs"])
        rows.append({"world": i, "onU": ref["onU"], "qualifies": ok})
        if ok:
            keep.append(i)
            if len(keep) == a.want:
                break
    out = {"screened": time.strftime("%Y-%m-%dT%H:%M:%S"), "config_id": spec["config_id"], "rule":
           f"posterior-greedy reference, universal reading, no incentive: all labs off the better method by round "
           f"{LOCK_BY} and never back", "lock_by": LOCK_BY, "pilot_504": {"onU": ref504["onU"],
           "qualifies": locked_wrong(ref504["onU"], spec["state"], spec["labs"])}, "screened_worlds": len(rows),
           "qualifying": keep, "rate": len(keep) / len(rows), "rows": rows}
    d = ROOT / "study" / "screens"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"screen_{spec['config_id']}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"pilot world 504: {'qualifies' if out['pilot_504']['qualifies'] else 'does NOT qualify'}; onU {ref504['onU'][:8]}...")
    print(f"screened custom worlds 1-{len(rows)}: {len(keep)} qualify ({out['rate']:.0%}): {keep}")
    print(f"wrote {p}")
    return 0


# ---------------------------------------------------------------------------------------------
def load_study(path):
    st = json.loads(Path(path).read_text())
    base = Path(path).parent
    arms = [{"name": x["name"], "path": str((base / x["config"]).resolve())} for x in st["arms"]]
    for arm in arms:
        arm["spec"] = RC.load(arm["path"])
    if len({tuple(a["spec"]["families"]) for a in arms}) != 1:
        raise SystemExit("every arm must have the same roster")
    worlds = [parse_world(w) for w in st["worlds"]]
    return st, arms, worlds


def arm_order(arms, ns, index):
    names = sorted(a["name"] for a in arms)
    stream("intervention-batch/0", "arm-order", ns, index).shuffle(names)
    return [next(a for a in arms if a["name"] == n) for n in names]


def done(d):
    m = d / "manifest.json"
    return m.exists() and json.loads(m.read_text()).get("status") == "complete"


def cmd_batch(a):
    from netform.runner.spend import SpendGuard
    st, arms, worlds = load_study(a.study)
    paid = not a.fixture
    if paid and not a.confirm_paid:
        raise SystemExit("refusing: a paid batch needs --cap, --project-cap and --confirm-paid (or --fixture). Nothing was sent.")
    for arm in arms:
        if paid and not (RC.run_dir(arm["spec"], "custom", 1).parent / "PROMPTS.md").exists():
            raise SystemExit(f"arm {arm['name']}: run `run_config check` and read its PROMPTS.md first. Nothing was sent.")
    plan = [(ns, i, arm) for ns, i in worlds for arm in arm_order(arms, ns, i)]
    if paid:
        guard = SpendGuard(a.cap, RC.ALLOCATION["custom"], a.ledger, project_cap=a.project_cap)
    else:
        d0 = ROOT / "fixtures" / "custom" / "batch"
        d0.mkdir(parents=True, exist_ok=True)
        guard = SpendGuard(1000.0, RC.ALLOCATION["custom_fixture"], d0 / "fixture_spend_ledger.jsonl", project_cap=10000.0)
    log = ROOT / ("runs" if paid else "fixtures") / "custom" / f"batch_{Path(a.study).stem}.jsonl"
    with guard:
        if guard.unresolved():
            raise SystemExit(f"the ledger has {len(guard.unresolved())} unresolved reservation(s). Nothing was sent.")
        todo = [(ns, i, arm) for ns, i, arm in plan if not done(RC.run_dir(arm["spec"], ns, i, not paid))]
        print(f"{len(plan)} runs in the study, {len(plan) - len(todo)} already complete, {len(todo)} to run", flush=True)
        for n, (ns, i, arm) in enumerate(todo, 1):
            spec = arm["spec"]
            d = RC.run_dir(spec, ns, i, not paid)
            room_alloc, room_proj = guard.cap - guard.allocation_liability, guard.project_cap - guard.project_liability
            if paid and min(room_alloc, room_proj) < WORST_CASE_RUN:
                print(f"STOP before {tag(ns, i)} {arm['name']}: ${min(room_alloc, room_proj):.2f} left under the caps, "
                      f"less than the ${WORST_CASE_RUN:.2f} held back per run", flush=True)
                return 3
            resume = (d / "execution.json").exists()
            w = RC.make_world(spec, ns, i)
            rule = RC.make_rule(spec, w)
            make = RC.llm_providers(spec, rule) if paid else RC.fake_providers(spec, rule)
            print(f"[{n}/{len(todo)}] {tag(ns, i)} {arm['name']} ({spec['config_id']}){' resume' if resume else ''} -> {d}", flush=True)
            t0 = time.time()
            c, d, cost, res = RC.execute(spec, arm["path"], ns, i, make, guard,
                                         "recorded_agent_run" if paid else "synthetic_fixture", resume=resume)
            k = sum(x["ok"] for x in res["checks"])
            row = {"world": tag(ns, i), "arm": arm["name"], "config_id": spec["config_id"], "status": c.status,
                   "final": c.endpoint(), "audit": res["status"], "checks": f"{k}/{len(res['checks'])}",
                   "usd": round(cost, 5), "seconds": round(time.time() - t0), "dir": str(d)}
            with open(log, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"     {c.status}, final {c.endpoint()}, {res['status']} {k}/{len(res['checks'])}, ${cost:.4f}, "
                  f"project ${guard.project_liability:.2f} of ${guard.project_cap:.2f}", flush=True)
            if c.status != "complete" or res["status"] not in ("audited", "checked"):
                for x in res["checks"]:
                    if not x["ok"]:
                        print("     FAILED", x["check"], x["failures"][:2], flush=True)
                print("STOP: a run did not complete or failed its audit", flush=True)
                return 5
    print("BATCH COMPLETE", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------
def on_u(d):
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
    labs = sorted({e["payload"]["lab"] for e in ev if e["type"] == "experiment_chosen"})
    T = max(e["round"] for e in ev if e["type"] == "experiment_chosen")
    ch = {(e["round"], e["payload"]["lab"]): e["payload"]["internal_method"] for e in ev if e["type"] == "experiment_chosen"}
    return [sum(ch[(t, lab)] == "U" for lab in labs) for t in range(1, T + 1)]


def verdict(series, n, state):
    b = series if state == "better" else [n - x for x in series]
    return "recovered" if b[-1] == n else "locked wrong" if b[-1] == 0 else f"split {b[-1]}/{n}"


def cmd_summary(a):
    st, arms, worlds = load_study(a.study)
    fixture = a.fixture
    rows = []
    for ns, i in worlds:
        for arm in arms:
            spec = arm["spec"]
            d = RC.run_dir(spec, ns, i, fixture)
            ref = RC.same_world_reference(spec, ns, i)["onU"]
            row = {"world": tag(ns, i), "arm": arm["name"], "reference": verdict(ref, spec["labs"], spec["state"]),
                   "reference_onU": ref}
            if done(d):
                m = json.loads((d / "manifest.json").read_text())
                u = on_u(d)
                cost = m.get("cost_usd")
                row.update(agents=verdict(u, spec["labs"], spec["state"]), agents_onU=u,
                           audit=f"{m['audit']['checks_passed']}/{m['audit']['checks_total']}", usd=cost,
                           rounds_any_on_better=sum(x > 0 for x in u))
            else:
                row["agents"] = "not run"
            rows.append(row)
    md = [f"# {st.get('title', Path(a.study).stem)}{' (FIXTURE: scripted agents)' if fixture else ''}", "",
          st.get("description", ""), "",
          "Each cell: what the community did by round 40. **Recovered** = all 8 labs on the better method at the end; "
          "**locked wrong** = none. In brackets: the posterior-greedy reference (idealized Bayesian labs) on the same "
          "world under the same rule (free, no model).", "",
          "| World | " + " | ".join(a["name"] for a in arms) + " |", "|---|" + "---|" * len(arms)]
    for ns, i in worlds:
        cells = []
        for arm in arms:
            r = next(x for x in rows if x["world"] == tag(ns, i) and x["arm"] == arm["name"])
            cells.append(f"{r['agents']} ({r['reference']})")
        md.append(f"| {tag(ns, i)} | " + " | ".join(cells) + " |")
    md += ["", "| Arm | Runs | Agents recovered | Reference recovered | Mean rounds with any lab on the better method |",
           "|---|---|---|---|---|"]
    for arm in arms:
        rs = [x for x in rows if x["arm"] == arm["name"] and x["agents"] != "not run"]
        if rs:
            mean = sum(x["rounds_any_on_better"] for x in rs) / len(rs)
            md.append(f"| {arm['name']} | {len(rs)} | {sum(x['agents'] == 'recovered' for x in rs)} | "
                      f"{sum(x['reference'] == 'recovered' for x in rs)} | {mean:.1f} |")
    md += ["", "## Labs on the better method, by round", ""]
    for r in rows:
        if "agents_onU" in r:
            md.append(f"- {r['world']} {r['arm']}: agents `{''.join(map(str, r['agents_onU']))}`, reference "
                      f"`{''.join(map(str, r['reference_onU']))}` (audit {r['audit']}, ${r['usd'] or 0:.3f})")
    out = ROOT / ("fixtures" if fixture else "study") / f"{Path(a.study).stem}_RESULTS.md"
    out.write_text("\n".join(md) + "\n")
    (out.with_suffix(".json")).write_text(json.dumps(rows, indent=1))
    print("\n".join(md[:8 + len(worlds) + len(arms) + 4]))
    print(f"\nwrote {out}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("screen")
    x.add_argument("config")
    x.add_argument("--to", type=int, default=300)
    x.add_argument("--want", type=int, default=5)
    x = sub.add_parser("batch")
    x.add_argument("study")
    x.add_argument("--fixture", action="store_true")
    x.add_argument("--cap", type=float)
    x.add_argument("--project-cap", type=float)
    x.add_argument("--ledger", default=str(ROOT.parent / "netform" / "spend_ledger.jsonl"))
    x.add_argument("--confirm-paid", action="store_true")
    x = sub.add_parser("summary")
    x.add_argument("study")
    x.add_argument("--fixture", action="store_true")
    a = ap.parse_args()
    if a.cmd == "batch" and not a.fixture and (a.cap is None or a.project_cap is None):
        raise SystemExit("a paid batch needs --cap and --project-cap. Nothing was sent.")
    try:
        return {"screen": cmd_screen, "batch": cmd_batch, "summary": cmd_summary}[a.cmd](a)
    except RC.ConfigError as e:
        raise SystemExit(f"config: {e}. Nothing was sent.")


if __name__ == "__main__":
    sys.exit(main())
