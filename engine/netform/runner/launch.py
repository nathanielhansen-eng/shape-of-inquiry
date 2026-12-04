"""launch.py: run scheduled communities one after another, and stop at the first thing that is not right.

    python -m netform.runner.launch --protocol a1 --phase main --allocation soi-main \
        --cap 20 --project-cap 170 --rows "14:cell-a 14:cell-b 14:cell-d 14:cell-c"

(study/main_a1_draft/run_stage.sh is a thin wrapper round this.) It replaces the shell loop reviewed on
17 November 2026, which printed a failed study command's status and carried on.

THE CONTRACT. For each listed row, in order:

  before   1. nothing in the ledger may be unresolved (open or ambiguous);
           2. room under --cap in the allocation must be at least --headroom (exactly equal is enough);
           3. the row must be the plan's next row: every earlier scheduled row must be complete and admitted
              (or the operator passed --earlier-rows-reviewed after a documented decision);
  run      4. the study command is run. A nonzero exit status stops the stage at once, with that status reported.
              Nothing that already exists on disk can make up for it;
  after    5. a FRESH independent audit of the row's current files must return status "audited", with no failed
              check and no missing artifact. "partial" stops. A saved earlier audit result is never consulted;
           6. the row checks (analysis/smoke_check.py) must all pass;
           7. the report must ADMIT the row (its scheduled row, fully audited, the declared or frozen
              configuration) and the community must be complete;
           8. the row's cost, taken from the ledger's charges for that execution and required to equal the saved
              responses' total, must be a number and must not exceed --review-threshold. A community costing
              MORE than the threshold stops the stage for review before another starts (exactly equal passes).
              This is a completed-community review threshold: it does not cap spending inside a community.
              The allocation and project caps do that.

The stage is reported done only if every listed row passed 1 to 8. The exit status is 0 only then.

It never resumes a row, retries a row, raises a cap, changes a threshold, skips a row or runs a row out of
order by itself. A stopped row keeps its place in the plan. Continuing after a stop is a new invocation, made
by a person, listing the rows that remain.

Exit status: 0 done; 2 unresolved accounting; 3 not enough room; 4 audit not fully passed; 5 row checks
failed; 6 not admitted or not complete; 7 the study command failed; 8 cost unverifiable or over the review
threshold; 9 the rows are not the plan's next rows; 10 bad arguments or setup; 11 an unexpected error.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWARM = ROOT.parent


class Stop(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


# ---------------------------------------------------------------------------------------------
# the real operations (each can be replaced in tests)
# ---------------------------------------------------------------------------------------------
class Real:
    """What the stage does to the world. One paid operation: study()."""

    def __init__(self, protocol, phase, plan, reg, ledger, out, roster="terra:4,sonnet:4", effort="low", max_output_tokens=16000):
        self.protocol, self.phase, self.plan, self.reg = protocol, phase, plan, reg
        self.ledger, self.out = Path(ledger), Path(out)
        self.settings = ["--roster", roster, "--effort", effort, "--max-output-tokens", str(max_output_tokens)]

    def row_dir(self, block, cell):
        from . import study
        return study.row_dir(self.out, self.plan, block, cell)

    def log_path(self, block, cell):
        return self.out / "logs" / f"{self.protocol}_{self.phase}_b{block:03d}_{cell}.log"

    def ledger_status(self):
        """{"by_allocation": {name: liability}, "unresolved": [...], "project": float}, read without the lock."""
        from ..analysis.smoke_check import ledger_entries
        from .spend import liability
        entries = ledger_entries(self.ledger) if self.ledger.exists() else {}
        by = {}
        for e in entries.values():
            by[e["allocation"]] = by.get(e["allocation"], 0.0) + liability(e)
        return {"by_allocation": by, "project": sum(by.values()),
                "unresolved": sorted(k for k, e in entries.items() if e["state"] in ("open", "ambiguous"))}

    def study(self, block, cell, cap, project_cap):
        log = self.log_path(block, cell)
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "netform.runner.study", "run", "--protocol", self.protocol, "--phase", self.phase,
               "--block", str(block), "--cell", cell, "--provider", "llm", *self.settings,
               "--budget", str(cap), "--project-cap", str(project_cap), "--ledger", str(self.ledger), "--out", str(self.out),
               "--confirm-paid"]
        with open(log, "w") as fh:                       # to a file, never a pipe
            return subprocess.run(cmd, cwd=SWARM, stdout=fh, stderr=subprocess.STDOUT).returncode

    def audit(self, block, cell):
        """A fresh audit of the row's files as they are now. Returns the audit's own result dictionary."""
        from ..analysis.audit import audit_run
        return audit_run(self.row_dir(block, cell), plan=self.plan)

    def row_check(self, block, cell):
        from ..analysis.smoke_check import check_row
        rep, _ = check_row(self.row_dir(block, cell), self.ledger)
        return {"ok": rep.ok, "failed": list(rep.failed)}

    def admission(self):
        """{(block, cell): report entry} for every scheduled row, from the report's own admission rule."""
        from ..analysis import study_report
        return {(e["block_id"], e["cell_id"]): e for e in study_report.collect(self.plan, self.out, self.reg)}

    def row_cost(self, block, cell):
        """The ledger's charges for this row's execution, or None if they cannot be established."""
        from ..analysis.smoke_check import ledger_entries, read_jsonl
        d = self.row_dir(block, cell)
        try:
            eid = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["execution_id"]
            mine = [e for e in ledger_entries(self.ledger).values() if e.get("execution_id") == eid]
            saved = [r for r in read_jsonl(d / "raw_calls.jsonl") if "reservation_id" in r]
        except (OSError, KeyError, ValueError):
            return None
        if not mine or len(mine) != len(saved) or any(e["state"] not in ("charged", "reconciled", "zero") for e in mine):
            return None
        if any(r.get("cost") is None for r in saved):
            return None
        charged = sum(e["usd"] or 0.0 for e in mine)
        return charged if abs(charged - sum(r["cost"] for r in saved)) < 1e-9 else None


# ---------------------------------------------------------------------------------------------
# the control flow
# ---------------------------------------------------------------------------------------------
def ordered_rows(plan):
    return [(r["block_id"], r["cell_id"]) for r in sorted(plan["rows"], key=lambda r: r["execution_order"])]


def passed(entry):
    return bool(entry) and entry.get("admitted") and entry.get("status") == "complete" and not entry.get("problems")


def run_stage(ops, plan, rows, allocation, cap, project_cap, headroom=5.0, review_threshold=5.0,
              earlier_rows_reviewed=False, log=print):
    """Returns 0 if every listed row passed every check, otherwise the stop code. ops: an object like Real."""
    done = []
    try:
        order = ordered_rows(plan)
        if not rows:
            raise Stop(10, "no rows were listed")
        for r in rows:
            if r not in order:
                raise Stop(9, f"block {r[0]} {r[1]} is not a scheduled row of this plan")
        first = order.index(rows[0])
        if rows != order[first:first + len(rows)]:
            raise Stop(9, "the listed rows are not consecutive rows of the plan in its execution order")
        if first and not earlier_rows_reviewed:
            adm = ops.admission()
            behind = [r for r in order[:first] if not passed(adm.get(r))]
            if behind:
                raise Stop(9, f"{len(behind)} earlier scheduled row(s) are not complete and admitted, the first being block "
                              f"{behind[0][0]} {behind[0][1]}. Rows are run in plan order; continuing past a failed row needs a "
                              "documented decision and --earlier-rows-reviewed")
        for block, cell in rows:
            name = f"block {block} {cell}"
            st = ops.ledger_status()
            if st["unresolved"]:
                raise Stop(2, f"before {name}: {len(st['unresolved'])} reservation(s) open or ambiguous, the first being "
                              f"{st['unresolved'][0]}. Reconcile before anything else is sent")
            room = cap - st["by_allocation"].get(allocation, 0.0)
            log(f"== {name}: room ${room:.4f} under ${cap:g} in {allocation}; project liability ${st['project']:.4f} of ${project_cap:g}")
            if room < headroom - 1e-9:
                raise Stop(3, f"before {name}: ${room:.4f} of room under the ${cap:g} cap, less than the ${headroom:g} required")
            rc = ops.study(block, cell, cap, project_cap)
            if rc != 0:
                raise Stop(7, f"{name}: the study command exited with status {rc}. See {ops.log_path(block, cell)}. The row keeps "
                              "its place in the plan; nothing further was started")
            res = ops.audit(block, cell)
            if not isinstance(res, dict) or "status" not in res or not isinstance(res.get("checks"), list):
                raise Stop(4, f"{name}: the audit returned no usable result")
            failed = [c.get("check") for c in res["checks"] if not c.get("ok")]
            if res["status"] != "audited" or failed or res.get("missing_artifacts"):
                raise Stop(4, f"{name}: audit status {res['status']!r}, failed checks {failed[:4]}, missing "
                              f"{res.get('missing_artifacts') or []}. A full audit is required")
            log(f"   audit: audited, {len(res['checks'])} checks")
            chk = ops.row_check(block, cell)
            if not chk.get("ok"):
                raise Stop(5, f"{name}: row checks failed: {'; '.join(chk.get('failed') or ['unknown'])}")
            entry = ops.admission().get((block, cell))
            if not passed(entry):
                why = "no report entry" if not entry else f"status {entry.get('status')}, admitted {entry.get('admitted')}, problems {entry.get('problems')}"
                raise Stop(6, f"{name}: not a complete, admitted community ({why})")
            cost = ops.row_cost(block, cell)
            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or cost != cost or cost < 0:
                raise Stop(8, f"{name}: its cost could not be established from the ledger and saved responses. Review before continuing")
            log(f"   complete, admitted, ${cost:.4f}")
            if cost > review_threshold + 1e-9:
                raise Stop(8, f"{name}: cost ${cost:.4f} is above the ${review_threshold:g} completed-community review threshold. "
                              "The community is complete, admitted, valid and kept, but it did not pass the cost threshold; "
                              "review is required before another starts")
            done.append((block, cell))     # counted only once it has passed everything, the cost threshold included
    except Exception as e:       # anything unforeseen is a stop, never a reason to carry on
        s = e if isinstance(e, Stop) else Stop(11, f"unexpected error, nothing further was started: {type(e).__name__}: {e}")
        log(f"STOP ({s.code}): {s.message}")
        log(f"rows that passed every check in this invocation: {len(done)} of {len(rows)}")
        return s.code
    log(f"STAGE DONE: all {len(rows)} rows passed every check")
    return 0


def parse_rows(text):
    out = []
    for tok in text.split():
        b, _, c = tok.partition(":")
        if not b.isdigit() or not c:
            raise ValueError(f"bad row {tok!r}: write block:cell, for example 14:cell-a")
        out.append((int(b), c))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", required=True, choices=["a1"])
    ap.add_argument("--phase", required=True, choices=["dev", "main"])
    ap.add_argument("--allocation", required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--project-cap", type=float, required=True)
    ap.add_argument("--headroom", type=float, default=5.0)
    ap.add_argument("--review-threshold", type=float, default=5.0)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--earlier-rows-reviewed", action="store_true")
    a = ap.parse_args(argv)
    want = {"dev": "soi-development", "main": "soi-main"}[a.phase]
    if a.allocation != want:
        print(f"STOP (10): the {a.phase} phase is charged to {want}, not {a.allocation}")
        return 10
    try:
        rows = parse_rows(a.rows)
        from . import amendment, study
        reg = amendment.registry(a.protocol, check_sources=True)
        plan = study.load_plan(study.plan_path(a.phase, None, ROOT / "study" / f"plans_{a.protocol}"), reg)
        ops = Real(a.protocol, a.phase, plan, reg, ROOT / "spend_ledger.jsonl", study.RUNS)
    except Exception as e:      # setup only: nothing has been sent
        print(f"STOP (10): {e}")
        return 10
    return run_stage(ops, plan, rows, a.allocation, a.cap, a.project_cap, a.headroom, a.review_threshold, a.earlier_rows_reviewed)


if __name__ == "__main__":
    sys.exit(main())
