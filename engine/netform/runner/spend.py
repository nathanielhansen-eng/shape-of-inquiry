"""spend.py: durable reservations against hard caps, one accounting authority per ledger (spec 11.2).

ACCOUNTING AND RECOVERY POLICY

1. One authority. A paid runner takes an exclusive lock on the ledger for as long as it runs. A
   second runner on the same ledger, in this or another process, is refused (LedgerLocked). There
   is no path that spends without a guard, the smoke request included.

2. Reserve before submit. Before a request leaves, its upper-bound cost is written to the ledger
   and flushed to disk. If the allocation or project liability plus that bound would pass a cap,
   the request is refused (BudgetStop) and nothing is written.

3. Liability, not optimism. Each reservation is in exactly one state:
       open        reserved, outcome not yet recorded      counts at the FULL reserved amount
       charged     the provider answered and reported use  counts at the billed amount
       zero        known not to be billed (refused before or at submission)   counts at 0
       ambiguous   the request may have been processed (timeout, dropped connection, 5xx)
                                                            counts at the FULL reserved amount
       reconciled  an operator looked up the true charge   counts at the reconciled amount
   An unknown charge is never recorded as zero. Each retry is a new reservation.

4. Idempotent settlement. Reservation IDs are deterministic (run : round : phase : lab : attempt).
   The first settlement of an ID wins; repeating it changes nothing. So a settlement interrupted
   and replayed is not counted twice.

5. After a crash. Open reservations survive in the ledger and still count against the caps.
   On resume the runner looks at each one:
     - the response was already saved in raw_calls.jsonl -> settle from the saved record;
     - no response was saved -> the provider outcome is unknown. The runner stops
       (UnresolvedLiability) before sending anything. An operator reconciles the reservation
       against the provider's billing or request log, then resumes:
           python -m netform.runner.spend reconcile <ledger> <reservation_id> <usd>
           python -m netform.runner.spend status <ledger>
           python -m netform.runner.spend recover <ledger>     (settle from saved responses only)
   Exactly-once execution at the provider is NOT promised: after an ambiguous failure the request
   may be sent again as a new, separately reserved attempt.

6. Execution identity. A reservation ID begins with the execution's own identity (a UUID kept in
   the run directory, runner/config.py), so two executions of the same seed can never share or
   inherit a reservation. Each reservation also records the response journal its answer will be
   saved in.

7. Recovery order at start-up (recover(), used by the CLI before it will send anything):
     a. take the lock; validate the ledger and repair a torn tail (runner/journal.py), or refuse;
     b. for every OPEN reservation, look in the response journal it names. If a saved response
        with the same reservation ID and execution identity is there, and the journal belongs to
        that execution, settle from it. This needs no operator and is idempotent;
     c. if the journal holds a record for that reservation whose identity does not match, stop:
        that is an integrity problem to investigate, not something to settle or reconcile;
     d. any reservation still open has a genuinely unknown outcome. Every paid entry point then
        refuses to start, whichever execution the reservation belongs to, until it is reconciled.
   Reservations already settled as AMBIGUOUS (a recorded timeout) do not block a start: they are
   held in full against the caps and listed, and go down only by reconciliation.
   The smoke request follows the same order, with its own execution identity and journal.

The ledger is append-only JSON lines under the torn-journal policy of runner/journal.py: an
unfinished final line is quarantined and the file truncated to the last committed record before
anything is appended; an unreadable committed record stops everything.
"""
from __future__ import annotations

import fcntl
import json
import sys
import threading
import time
from pathlib import Path

from .journal import JournalCorrupt, append, is_recovery, open_journal

PROJECT_LEDGER = Path(__file__).resolve().parents[1] / "spend_ledger.jsonl"
PROJECT_CAP = 500.0
STATES = ("open", "charged", "zero", "ambiguous", "reconciled")


class BudgetStop(Exception):
    pass


class LedgerLocked(Exception):
    """Another guard already holds this ledger."""


class UnresolvedLiability(Exception):
    """A reservation has no recorded outcome. Reconcile it before submitting anything else."""


class LedgerIntegrityError(Exception):
    """The ledger and a response journal disagree about who a request belongs to. Investigate."""


def fold(rows):
    """Fold committed journal rows into {reservation_id: entry}. Strict: a settlement or
    reconciliation of an unknown reservation is corruption, not something to skip."""
    entries = {}
    for n, row in enumerate(rows, 1):
        if is_recovery(row):
            continue
        op, rid = row.get("op"), row.get("id")
        if op == "reserve" and isinstance(rid, str) and isinstance(row.get("usd"), (int, float)) and rid not in entries:
            entries[rid] = {"allocation": row["allocation"], "reserved": float(row["usd"]), "state": "open", "usd": None,
                            "ref": row.get("ref"), "execution_id": row.get("execution_id"), "journal": row.get("journal"),
                            "config_id": row.get("config_id")}
        elif op == "settle" and rid in entries and row.get("state") in ("charged", "zero", "ambiguous"):
            if entries[rid]["state"] == "open":          # the first settlement wins; a repeat changes nothing
                entries[rid].update(state=row["state"], usd=row.get("usd"))
        elif op == "reconcile" and rid in entries and isinstance(row.get("usd"), (int, float)):
            if entries[rid]["state"] in ("open", "ambiguous"):
                entries[rid].update(state="reconciled", usd=float(row["usd"]))
        else:
            raise JournalCorrupt(f"ledger record {n} is not a valid operation on a known reservation: {str(row)[:160]}")
    return entries


def liability(entry) -> float:
    return entry["reserved"] if entry["state"] in ("open", "ambiguous") else (entry["usd"] or 0.0)


class SpendGuard:
    def __init__(self, cap, allocation, ledger_path, project_cap=PROJECT_CAP):
        if ledger_path is None:
            raise ValueError("a spend guard needs a ledger file: reservations must survive a crash")
        self.cap, self.allocation, self.project_cap = float(cap), allocation, float(project_cap)
        self.path = Path(ledger_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lockfile = open(str(self.path) + ".lock", "w")
        try:
            fcntl.flock(self._lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lockfile.close()
            raise LedgerLocked(f"{self.path} is in use by another paid runner") from None
        self.lock = threading.Lock()
        try:        # under the lock: a valid append boundary, or refuse before anything can be authorized
            self.entries = fold(open_journal(self.path))
        except BaseException:
            self.close()
            raise

    # -- context manager: the lock is held until close() ----------------------------------------
    def close(self):
        if self._lockfile and not self._lockfile.closed:
            fcntl.flock(self._lockfile, fcntl.LOCK_UN)
            self._lockfile.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- totals -----------------------------------------------------------------------------
    def _sum(self, states=STATES, allocation=None, value=liability):
        return sum(value(e) for e in self.entries.values()
                   if e["state"] in states and (allocation is None or e["allocation"] == allocation))

    @property
    def spent(self):            # known charges in this allocation
        return self._sum(("charged", "reconciled"), self.allocation)

    @property
    def outstanding(self):      # reserved, outcome not recorded
        return self._sum(("open",), self.allocation)

    @property
    def ambiguous(self):        # liability held for possibly-billed requests
        return self._sum(("ambiguous",), self.allocation)

    @property
    def allocation_liability(self):
        return self._sum(allocation=self.allocation)

    @property
    def project_liability(self):
        return self._sum()

    def state(self, rid):
        e = self.entries.get(rid)
        return e["state"] if e else None

    def unresolved(self):
        return sorted(r for r, e in self.entries.items() if e["state"] in ("open", "ambiguous"))

    def open_ids(self):
        return sorted(r for r, e in self.entries.items() if e["state"] == "open")

    def ambiguous_ids(self):
        return sorted(r for r, e in self.entries.items() if e["state"] == "ambiguous")

    def recover(self):
        """Step 7b-7d of the policy: settle every open reservation whose response is already saved.

        Returns {"recovered": [...], "unknown": [...]}. Raises LedgerIntegrityError if a saved
        record for a reservation does not belong to the execution that reserved it. Safe to
        repeat and safe to interrupt: settlement is idempotent and nothing is sent."""
        recovered, unknown = [], []
        journals = {}
        for rid in self.open_ids():
            e = self.entries[rid]
            jp = e.get("journal")
            if not jp or not Path(jp).exists():
                unknown.append(rid)
                continue
            if jp not in journals:
                rows = [r for r in open_journal(Path(jp)) if not is_recovery(r)]      # repairs a torn response tail
                ident = Path(jp).parent / "execution.json"
                try:
                    owner = json.loads(ident.read_text(encoding="utf-8")).get("execution_id")
                except (OSError, json.JSONDecodeError):
                    owner = None
                journals[jp] = ({r.get("reservation_id"): r for r in rows}, owner)
            by_id, owner = journals[jp]
            rec = by_id.get(rid)
            if rec is None:
                unknown.append(rid)             # reserved, nothing saved: the provider outcome is unknown
                continue
            if owner != e["execution_id"] or rec.get("execution_id") != e["execution_id"]:
                raise LedgerIntegrityError(
                    f"{rid}: the response journal {jp} holds a record for this reservation, but it does not belong "
                    f"to the execution that reserved it (ledger {e['execution_id']}, journal directory {owner}, record "
                    f"{rec.get('execution_id')}). Nothing was settled. Investigate before spending.")
            if e.get("config_id") is not None and rec.get("config_id") != e["config_id"]:
                raise LedgerIntegrityError(f"{rid}: the saved record was made under another configuration than the one "
                                           "the reservation was made for. Nothing was settled. Investigate.")
            status = rec.get("charge_status")
            if status not in ("charged", "zero", "ambiguous") or (status == "charged" and not isinstance(rec.get("cost"), (int, float))):
                raise LedgerIntegrityError(f"{rid}: the saved record has no usable charge status. Nothing was settled.")
            self.settle(rid, status, rec.get("cost"), {"recovered_from": jp})
            recovered.append(rid)
        return {"recovered": recovered, "unknown": unknown}

    # -- operations ---------------------------------------------------------------------------
    def reserve(self, rid, usd, ref=None, pricing=None, execution_id=None, journal=None, config_id=None):
        usd = float(usd)
        with self.lock:
            if rid in self.entries:
                raise ValueError(f"reservation {rid} already exists ({self.entries[rid]['state']})")
            if self.allocation_liability + usd > self.cap + 1e-12:
                raise BudgetStop(f"{self.allocation} cap ${self.cap:.2f}: liability ${self.allocation_liability:.4f}, "
                                 f"this request needs up to ${usd:.4f}")
            if self.project_liability + usd > self.project_cap + 1e-12:
                raise BudgetStop(f"project cap ${self.project_cap:.2f}: liability ${self.project_liability:.4f}, "
                                 f"this request needs up to ${usd:.4f}")
            journal = str(Path(journal).resolve()) if journal else None
            append(self.path, {"op": "reserve", "id": rid, "allocation": self.allocation, "usd": usd, "ref": ref,
                               "execution_id": execution_id, "config_id": config_id, "journal": journal, "pricing": pricing,
                               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
            self.entries[rid] = {"allocation": self.allocation, "reserved": usd, "state": "open", "usd": None,
                                 "ref": ref, "execution_id": execution_id, "journal": journal, "config_id": config_id}

    def settle(self, rid, state, usd=None, meta=None):
        """Record the outcome of a reservation. Returns False if it was already settled."""
        if state not in ("charged", "zero", "ambiguous"):
            raise ValueError(state)
        if state == "charged" and usd is None:
            raise ValueError("a charged settlement needs the billed amount")
        with self.lock:
            e = self.entries.get(rid)
            if e is None:
                raise KeyError(f"no reservation {rid}")
            if e["state"] != "open":
                return False
            usd = 0.0 if state == "zero" else None if state == "ambiguous" else float(usd)
            append(self.path, {"op": "settle", "id": rid, "state": state, "usd": usd, "meta": meta,
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
            e.update(state=state, usd=usd)
            return True

    def reconcile(self, rid, usd, note=None):
        with self.lock:
            e = self.entries.get(rid)
            if e is None:
                raise KeyError(f"no reservation {rid}")
            if e["state"] not in ("open", "ambiguous"):
                raise ValueError(f"{rid} is {e['state']}; only open or ambiguous reservations are reconciled")
            append(self.path, {"op": "reconcile", "id": rid, "usd": float(usd), "note": note,
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
            e.update(state="reconciled", usd=float(usd))

    def summary(self):
        return {"allocation": self.allocation, "cap_usd": self.cap, "project_cap_usd": self.project_cap,
                "known_charges_usd": self.spent, "open_reservations_usd": self.outstanding,
                "ambiguous_liability_usd": self.ambiguous, "allocation_liability_usd": self.allocation_liability,
                "project_liability_usd": self.project_liability, "unresolved_reservations": self.unresolved(),
                "open_reservations": self.open_ids(), "ambiguous_reservations": self.ambiguous_ids()}


def main(argv):
    if len(argv) >= 2 and argv[0] == "status":
        with SpendGuard(float("inf"), "status", argv[1], float("inf")) as g:
            by = {}
            for e in g.entries.values():
                a = by.setdefault(e["allocation"], {s: 0.0 for s in STATES})
                a[e["state"]] += liability(e)
            print(json.dumps({"project_liability_usd": g.project_liability, "by_allocation": by,
                              "unresolved": [r for r, e in g.entries.items() if e["state"] in ("open", "ambiguous")]}, indent=1))
    elif len(argv) >= 2 and argv[0] == "recover":
        with SpendGuard(float("inf"), "recover", argv[1], float("inf")) as g:
            print(json.dumps(g.recover(), indent=1))
    elif len(argv) >= 4 and argv[0] == "reconcile":
        with SpendGuard(float("inf"), "reconcile", argv[1], float("inf")) as g:
            g.reconcile(argv[2], float(argv[3]), " ".join(argv[4:]) or None)
            print(f"{argv[2]} reconciled at ${float(argv[3]):.6f}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
