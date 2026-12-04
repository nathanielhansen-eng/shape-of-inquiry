"""build_replay.py: investigator logs -> sanitized replay export -> one self-contained HTML page.

    python -m netform.export.build_replay netform/fixtures/runs/* --out netform/fixtures/replay.html

Each run is validated and audited first. The public export keeps every scientific event, the
hashes and the visibility labels, and drops what a viewer has no use for: the per-input list of
record IDs (its count and the ledger hash stay) and raw provider payloads. It never contains
prompts, raw provider envelopes or credentials. The page embeds the data and the reducer, makes no
network requests and has no way to start an experiment. Every run passed in is listed in the page:
nothing is filtered by outcome.
"""
import argparse
import json
import re
from pathlib import Path

from ..analysis.audit import audit_run
from ..contracts.validate import SECRET, validate_events, validate_manifest, validate_run
from ..engine.world import canonical, sha256

VIEWER = Path(__file__).resolve().parents[1] / "viewer"


def export_run(run_dir, out_root=None):
    run_dir = Path(run_dir)
    audit = audit_run(run_dir)
    errs, manifest, events = validate_run(run_dir)
    if errs:
        raise SystemExit(f"{run_dir.name}: does not satisfy the contract: {errs[:3]}")
    out = []
    for e in events:
        e = json.loads(json.dumps(e))
        p = e["payload"]
        if e["type"] == "input_committed":
            p["supplied_record_count"] = len(p.pop("supplied_record_ids"))
        elif e["type"] == "usage_recorded":
            p["usage"] = {k: v for k, v in p["usage"].items() if k != "raw"}
        out.append(e)
    text = "".join(canonical(e) + "\n" for e in out)
    m = dict(manifest)
    m["export"] = {"kind": "sanitized_public_replay", "source_events_sha256": manifest["events_sha256"],
                   "transform": "input_committed.supplied_record_ids replaced by a count; raw provider payloads removed",
                   "validated": "this export satisfies the event contract; the audit result shown is of the private source log"}
    m["events_sha256"], m["event_count"] = sha256(text), len(out)
    m["audit"] = dict(manifest["audit"])
    problems = validate_manifest(m) + validate_events(out, m)
    if problems or SECRET.search(text):
        raise SystemExit(f"{run_dir.name}: export failed validation: {problems[:3]}")
    if out_root:
        d = Path(out_root) / m["run_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "events.jsonl").write_text(text, encoding="utf-8")
        (d / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m, text, audit


def write_page(bundle, out_html):
    page = (VIEWER / "replay.html").read_text(encoding="utf-8")
    reducer = (VIEWER / "reducer.js").read_text(encoding="utf-8")
    data = json.dumps(bundle, ensure_ascii=False).replace("<", "\\u003c")
    assert "</script" not in reducer
    page = page.replace("/*__REDUCER__*/", reducer).replace("/*__BUNDLE__*/", data)
    if SECRET.search(page) or re.search(r"https?://", page.split('<script id="bundle"')[0].split("</style>")[1]):
        raise SystemExit("the page contains a credential or a network address")
    Path(out_html).write_text(page, encoding="utf-8")


def build(run_dirs, out_html, export_root=None):
    runs = []
    for d in run_dirs:
        m, text, _ = export_run(d, export_root)
        runs.append({"manifest": m, "events": text})
    write_page({"bundle_version": 1, "runs": runs}, out_html)
    return runs


def build_study(plan, out, out_html, reg=None, bundle_json=None):
    """The block-comparison replay for a study phase. Built from the PLAN: every scheduled community is
    indexed, and a cell with no trajectory gets a placeholder that says why, never a substitute. An
    interrupted, unresumed execution is shown as far as its saved responses go. The featured block is the
    lowest-numbered block whose four communities all completed; failing that, the lowest with any data."""
    from ..analysis.study_report import collect
    from ..runner.cells import CELLS
    rows = collect(plan, out, reg)
    runs, blocks = [], {}
    words = {"not_started": "not started", "running": "started, no terminal record", "identity_unreadable": "identity unreadable"}
    for e in rows:
        b = blocks.setdefault(e["block_id"], {"block_id": e["block_id"], "true_state": e["true_state"], "cells": {}})
        cell = {"observer_label": CELLS[e["cell_id"]]["observer_label"], "delta": e["delta"], "policy": e["policy"],
                "status": e["status"]}
        if e["status"] in ("complete", "technically_incomplete") and not e["problems"]:
            m, text, _ = export_run(e["run_dir"])
            cell["run"] = len(runs)
            runs.append({"manifest": m, "events": text})
        else:
            cell["missing"] = words.get(e["status"], e["status"]) + ("; " + "; ".join(e["problems"]) if e["problems"] else "")
        b["cells"][e["cell_id"]] = cell
    order = [blocks[k] for k in sorted(blocks)]
    for b in order:
        n = sum(c["status"] == "complete" for c in b["cells"].values())
        b["summary"] = f"{n} of 4 communities complete"
    whole = [i for i, b in enumerate(order) if all(c["status"] == "complete" for c in b["cells"].values())]
    some = [i for i, b in enumerate(order) if any("run" in c for c in b["cells"].values())]
    bundle = {"bundle_version": 2, "study": {"study_id": plan["study_id"], "phase": plan["phase"], "plan_hash": plan["plan_hash"],
                                              "scheduled_communities": len(rows)},
              "runs": runs, "blocks": order, "default_block": (whole or some or [None])[0],
              "featured_rule": "lowest-numbered block with all four communities complete; otherwise the lowest with any data"}
    if not runs:
        raise SystemExit("no community of this phase has any recorded data to replay")
    write_page(bundle, out_html)
    if bundle_json:
        Path(bundle_json).write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    return bundle


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-dir")
    a = ap.parse_args()
    rs = build(a.runs, a.out, a.export_dir)
    for r in rs:
        m = r["manifest"]
        print(f"{m['run_id']:44s} {m['data_kind']:22s} {m['status']:10s} audit={m['audit']['status']}")
    print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.1f} MB, {len(rs)} runs")
