"""smoke_check.py: read-only checks for the development smoke test (review of 17 November 2026).

Run from testbed/swarm/. Nothing here sends a request, takes the ledger lock or writes a file.

    python -m netform.analysis.smoke_check smoke --ledger L --model terra      # one single-request smoke
    python -m netform.analysis.smoke_check row RUN_DIR --ledger L              # one community, whole or stopped

Exit status 0 only if every check passes. A field the provider did not supply is printed as
MISSING and fails its check: absence is never counted as verification.

RELIABILITY (the 98% development gate). Measured from the committed event log, not from the
response journal (the journal is written before validation, so it cannot say whether a reply was
valid).

  base request    one scheduled request: one lab, one phase, one round. It is ISSUED if at least
                  one attempt for it was sent (any committed usage or failure event). Labs never
                  asked because the run had already stopped are not issued and are not counted.
  denominator     every issued base request.
  valid           the first reply that came back for the base request passed validation.
  schema failure  the first reply that came back failed validation. It stays a failure whether or
                  not the repair request then succeeded.
  no output       no reply ever came back (transport failures through every permitted retry).
                  It is in the denominator and counts against the rate.
  rate            valid / denominator.  Gate: rate >= 0.98.

Transport failures, retry attempts, repair attempts and successful repairs are counted and
reported separately. A transport failure followed by a valid reply on retry is "valid": the gate
is about what the model wrote, and the transport failure is still listed.

INPUT TOKENS. The adapters normalise usage into three categories that do not overlap: uncached
input, cached input (cache reads) and cache writes. Total input is their sum.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

GATE = 0.98
USAGE_FIELDS = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens")
MISSING = "MISSING"


def read_jsonl(path):
    """Committed records of a journal, read without repairing it. An unreadable final line (a write in
    progress or a torn tail) is ignored; recovery markers are skipped."""
    from ..runner.journal import is_recovery
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not is_recovery(row):
            out.append(row)
    return out


def total_input(usage):
    """Uncached + cached + cache-write tokens, or None if any of the three is not a number."""
    parts = [(usage or {}).get(k) for k in USAGE_FIELDS[:3]]
    return None if any(not isinstance(p, int) for p in parts) else sum(parts)


def recomputed_cost(usage, pricing):
    """Token counts times the price table recorded with the request, by category."""
    u, p = usage or {}, pricing or {}
    if any(not isinstance(u.get(k), int) for k in USAGE_FIELDS) or "in" not in p or "out" not in p:
        return None
    return (u["input_tokens"] * p["in"] + u["cached_input_tokens"] * p.get("cache_read", p["in"])
            + u["cache_write_tokens"] * p.get("cache_write", p["in"]) + u["output_tokens"] * p["out"]) / 1e6


def model_agreement(requested, reported):
    """'same', 'resolved' (the provider reports a longer identifier that begins with the requested one,
    e.g. a dated snapshot), 'differs', or 'missing'. None of these says which weights answered."""
    if not reported:
        return "missing"
    if reported == requested:
        return "same"
    return "resolved" if requested and reported.startswith(requested) else "differs"


# ---------------------------------------------------------------------------------------------
# reliability, from events only

def reliability(events, gate=GATE):
    attempts = collections.defaultdict(dict)       # (round, phase, lab) -> {attempt: {...}}
    repaired = set()
    for e in events:
        p, t = e.get("payload", {}), e.get("type")
        if t not in ("usage_recorded", "request_failed", "request_repaired"):
            continue
        key = (e["round"], p["request_phase"], p["lab"])
        if t == "request_repaired":
            repaired.add(key)
            continue
        a = attempts[key].setdefault(p["attempt"], {"returned": False, "schema": False, "transport": False, "kind": None})
        if t == "usage_recorded":
            a["returned"], a["kind"] = True, p.get("attempt_kind")
        elif p.get("error_category") == "schema":
            a["schema"] = True
        else:
            a["transport"] = True
    r = collections.Counter()
    failures = []
    for key in sorted(attempts):
        r["base_requests_issued"] += 1
        seen_schema_failure, first = False, None
        for n in sorted(attempts[key]):
            a = attempts[key][n]
            is_repair = seen_schema_failure or a["kind"] == "repair"
            if a["transport"]:
                r["transport_failures"] += 1
            if is_repair:
                r["repair_attempts"] += 1
            elif n > 0:
                r["retry_attempts"] += 1
            if a["returned"] and not is_repair and first is None:
                first = a
            if a["schema"]:
                seen_schema_failure = True
        if first is None:
            r["no_output"] += 1
            failures.append((key, "no output"))
        elif first["schema"]:
            r["first_reply_schema_failures"] += 1
            r["repaired" if key in repaired else "not_repaired"] += 1
            failures.append((key, "schema failure, " + ("repaired" if key in repaired else "not repaired")))
        else:
            r["first_reply_valid"] += 1
    d = r["base_requests_issued"]
    returned = r["first_reply_valid"] + r["first_reply_schema_failures"]
    out = {k: r[k] for k in ("base_requests_issued", "first_reply_valid", "first_reply_schema_failures", "repaired",
                             "not_repaired", "no_output", "transport_failures", "retry_attempts", "repair_attempts")}
    out.update(rate=(r["first_reply_valid"] / d) if d else None,
               rate_among_returned=(r["first_reply_valid"] / returned) if returned else None,
               gate=gate, failures=failures)
    out["gate_passed"] = bool(d) and out["rate"] >= gate
    return out


# ---------------------------------------------------------------------------------------------
# ledger, read without the lock

def ledger_entries(path):
    from ..runner.spend import fold
    rows = read_jsonl(path)
    entries = fold(rows)
    for row in rows:
        if row.get("op") == "reserve" and row.get("id") in entries:
            entries[row["id"]].setdefault("ts", row.get("ts"))
            entries[row["id"]].setdefault("pricing", row.get("pricing"))
    return entries


def ledger_totals(entries):
    from ..runner.spend import liability
    by = collections.defaultdict(lambda: collections.Counter())
    for e in entries.values():
        by[e["allocation"]][e["state"]] += liability(e)
    return {a: dict(c) for a, c in by.items()}, sum(liability(e) for e in entries.values())


# ---------------------------------------------------------------------------------------------
# one community

class Report:
    def __init__(self):
        self.lines, self.failed = [], []

    def check(self, name, ok, detail=""):
        self.lines.append(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))
        if not ok:
            self.failed.append(name)
        return ok

    def note(self, text):
        self.lines.append(f"      {text}")

    @property
    def ok(self):
        return not self.failed


def check_row(run_dir, ledger=None, fixture=False, gate=GATE):
    d, rep = Path(run_dir), Report()
    events = read_jsonl(d / "events.jsonl")
    recs = [r for r in read_jsonl(d / "raw_calls.jsonl") if "reservation_id" in r]
    mf = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8"))["scientific"]
    want = "synthetic_fixture" if fixture else "recorded_agent_run"
    rep.check("data kind", mf["data_kind"] == want, f"{mf['data_kind']} (status {mf['status']}, "
              f"{mf['completed_rounds']} of {mf['rounds']} rounds complete)")

    # the journal and the event log describe the same attempts
    n_ev = sum(e["type"] == "usage_recorded" or (e["type"] == "request_failed" and e["payload"].get("error_category") == "transport")
               for e in events)
    rep.check("journal and event log agree on attempts", n_ev == len(recs), f"{len(recs)} saved attempts, {n_ev} in events")

    rel = reliability(events, gate)
    rate = "n/a" if rel["rate"] is None else f"{rel['rate']:.4f}"
    rep.check(f"first-reply schema validity >= {gate}", rel["gate_passed"],
              f"{rate} = {rel['first_reply_valid']} valid / {rel['base_requests_issued']} base requests issued")
    rep.note(f"first-reply schema failures {rel['first_reply_schema_failures']} (repaired {rel['repaired']}, "
             f"not repaired {rel['not_repaired']}); no output {rel['no_output']}")
    rep.note(f"transport failures {rel['transport_failures']}; retry attempts {rel['retry_attempts']}; "
             f"repair attempts {rel['repair_attempts']}")
    for key, what in rel["failures"][:12]:
        rep.note(f"round {key[0]} {key[1]} {key[2]}: {what}")

    # who answered: per lab, and per model
    lab_models = {l["id"]: {l["model_family"], l["model_snapshot"]} for l in mf["labs"]}
    wrong = [r["key"] for r in recs if r["model"] not in lab_models.get(r["lab"], set())]
    rep.check("each request went to its lab's assigned model", not wrong, f"{len(wrong)} mismatches {wrong[:3]}" if wrong else "")
    fam = {l["id"]: l["model_family"] for l in mf["labs"]}
    per = collections.defaultdict(collections.Counter)
    phases = collections.defaultdict(set)
    for r in recs:
        kind = "repair" if r.get("purpose") == "repair" else ("retry" if r.get("kind") == "retry" else "base")
        per[fam[r["lab"]]][kind] += 1
        if kind == "base":
            phases[(r["round"], r["phase"])].add(r["lab"])
    full = [k for k, labs in phases.items() if len(labs) == len(fam)]
    partial = sorted(k for k, labs in phases.items() if len(labs) != len(fam))
    for m in sorted(per):
        rep.note(f"{m}: {per[m]['base']} base requests, {per[m]['retry']} retries, {per[m]['repair']} repairs")
    rep.note(f"{len(full)} phases with all {len(fam)} labs asked; partial phases (a stop mid-phase): "
             f"{[f'round {t} {ph}: {len(phases[(t, ph)])} labs' for t, ph in partial] or 'none'}")

    # metadata on every reply that came back
    ok_recs = [r for r in recs if r.get("ok")]
    miss = collections.Counter()
    for r in ok_recs:
        u = r.get("usage") or {}
        miss["request ID"] += not r.get("request_id")
        for k in USAGE_FIELDS:
            miss[k] += not isinstance(u.get(k), int)
        if not fixture:
            miss["provider-reported model"] += not u.get("reported_model")
    bad = {k: v for k, v in miss.items() if v}
    rep.check("request ID and usage categories on every reply", not bad, f"{MISSING} {bad}" if bad else f"{len(ok_recs)} replies")
    if fixture:
        rep.note("provider-reported model: not applicable to the fake provider")
    else:
        pairs = collections.Counter(((r.get("pricing") or {}).get("model"), (r.get("usage") or {}).get("reported_model")) for r in ok_recs)
        verdicts = {pair: model_agreement(*pair) for pair in pairs}
        rep.check("provider-reported model agrees with the requested ID", all(v in ("same", "resolved") for v in verdicts.values()),
                  "; ".join(f"requested {a} -> reported {b or MISSING} ({verdicts[(a, b)]}, {n} replies)" for (a, b), n in sorted(pairs.items(), key=str)))

    # sizes
    totals = [total_input(r.get("usage")) for r in ok_recs]
    known = [t for t in totals if t is not None]
    from ..agents import prompts
    from ..engine.world import Protocol
    bound = prompts.capacity_envelope(Protocol(**cfg["protocol"]))["max_input_tokens_bound"]
    rep.check("total input (uncached + cached + cache writes) within the proven bound",
              len(known) == len(totals) and bool(known) and max(known) <= bound,
              f"largest {max(known) if known else MISSING} of {bound}" + ("" if len(known) == len(totals) else f"; {len(totals) - len(known)} replies lack a category"))
    caps = {m["max_output_tokens"] for m in cfg["models"].values()}
    outs = [(r.get("usage") or {}).get("output_tokens") for r in ok_recs]
    outs = [o for o in outs if isinstance(o, int)]
    cap = min(caps)
    rep.check("output below the cap on every reply", bool(outs) and max(outs) < cap,
              f"largest {max(outs) if outs else MISSING} of {cap} (headroom {cap - max(outs) if outs else MISSING})")

    # prompt caching: where the declared configuration says it is off, nothing may be read from or written to a cache
    cached = sum(((r.get("usage") or {}).get("cached_input_tokens") or 0) + ((r.get("usage") or {}).get("cache_write_tokens") or 0) for r in ok_recs)
    declared_off = [m for m in cfg["models"].values() if str(m.get("prompt_caching", "")).startswith("off")]
    if declared_off and len(declared_off) == len(cfg["models"]):
        rep.check("no cache reads or writes (caching is declared off)", cached == 0, f"{cached} cached or cache-write tokens")
    else:
        rep.note(f"prompt caching is not declared off in this run's configuration: {cached} cached or cache-write tokens")

    # money
    unknown = [r["key"] for r in recs if r["cost"] is None]
    saved = sum(r["cost"] or 0 for r in recs)
    logged = sum(e["payload"]["billed_estimate_usd"] for e in events if e["type"] == "usage_recorded")
    rep.check("billed cost agrees: saved responses and event log", abs(saved - logged) < 1e-9, f"${saved:.6f} and ${logged:.6f}")
    off = [r["key"] for r in ok_recs if recomputed_cost(r.get("usage"), r.get("pricing")) is None
           or abs(recomputed_cost(r.get("usage"), r.get("pricing")) - r["cost"]) > 1e-9]
    rep.check("each charge equals its tokens times the recorded prices", not off, f"{len(off)} differ {off[:3]}" if off else "")
    rep.check("no attempt with an unknown charge", not unknown, f"{len(unknown)}: {unknown[:4]}" if unknown else "")
    if ledger:
        entries = ledger_entries(ledger)
        eid = mf["execution_id"]
        mine = {k: e for k, e in entries.items() if e.get("execution_id") == eid}
        charged = sum(e["usd"] or 0 for e in mine.values() if e["state"] in ("charged", "reconciled"))
        held = sorted(k for k, e in mine.items() if e["state"] in ("open", "ambiguous"))
        rep.check("ledger holds one reservation per saved attempt", len(mine) == len(recs), f"{len(mine)} reservations, {len(recs)} attempts")
        rep.check("ledger charges agree with saved responses", abs(charged - saved) < 1e-9, f"${charged:.6f} and ${saved:.6f}")
        rep.check("no open or ambiguous reservation for this execution", not held, f"{len(held)}: {held[:3]}" if held else "")
        low = [k for k, e in mine.items() if e["state"] == "charged" and (e["usd"] or 0) > e["reserved"] + 1e-12]
        rep.check("every charge is within its reservation", not low, f"{len(low)} exceed {low[:3]}" if low else "")
        by, total = ledger_totals(entries)
        rep.note(f"ledger liability, all executions: ${total:.6f}; by allocation {json.dumps(by)}")
    else:
        rep.note("no ledger given: ledger checks not run")
    return rep, rel


# ---------------------------------------------------------------------------------------------
# one single-request smoke

def find_smokes(ledger):
    """Every smoke reservation in the ledger, oldest first, with its saved record if there is one."""
    out = []
    for rid, e in ledger_entries(ledger).items():
        if not rid.endswith(":smoke:a0"):
            continue
        rec = None
        if e.get("journal") and Path(e["journal"]).exists():
            rec = next((r for r in read_jsonl(e["journal"]) if r.get("reservation_id") == rid), None)
        out.append({"reservation_id": rid, "entry": e, "record": rec})
    return out


def check_smoke(ledger, model=None, reservation=None, cap=None):
    rep = Report()
    smokes = find_smokes(ledger)
    rep.note(f"smoke reservations in {ledger}: {len(smokes)}")
    for s in smokes:
        rep.note(f"  {s['entry'].get('ts')}  {(s['record'] or {}).get('model', '?'):8s} {s['entry']['state']:10s} {s['reservation_id']}")
    if reservation:
        pick = [s for s in smokes if s["reservation_id"] == reservation]
    else:
        pick = [s for s in smokes if s["record"] and s["record"].get("model") == model]
    if not rep.check("exactly one smoke request selected", len(pick) == 1,
                     f"{len(pick)} match " + (f"reservation {reservation}" if reservation else f"model {model!r}")
                     + ("" if len(pick) == 1 else ". Name one with --reservation.")):
        return rep
    s = pick[0]
    e, rec = s["entry"], s["record"]
    rep.note(f"reservation {s['reservation_id']}")
    rep.note(f"saved in {e.get('journal')}")
    if not rep.check("a response record was saved", rec is not None):
        return rep
    u, pr = rec.get("usage") or {}, rec.get("pricing") or {}
    show = lambda v: MISSING if v in (None, "") else v
    requested, reported = pr.get("model"), u.get("reported_model")
    rep.note(f"requested alias          {show(rec.get('model'))}")
    rep.note(f"requested model ID       {show(requested)}")
    rep.note(f"provider-reported model  {show(reported)}")
    rep.note(f"provider request ID      {show(rec.get('request_id'))}")
    rep.note(f"provider response ID     {rec.get('response_id') or 'not reported'}")
    for k in USAGE_FIELDS:
        rep.note(f"{k:24s} {show(u.get(k))}")
    rep.note(f"{'reasoning_tokens':24s} {u['reasoning_tokens'] if isinstance(u.get('reasoning_tokens'), int) else 'not reported apart (inside output_tokens)'}")
    rep.note(f"{'total input':24s} {show(total_input(u))}")
    rep.note(f"prices used              {json.dumps({k: pr.get(k) for k in ('in', 'cache_read', 'cache_write', 'out')})} USD per million tokens")
    rep.note(f"reserved                 ${e['reserved']:.6f}")
    rep.note(f"charged estimate         {show(None if rec.get('cost') is None else f'${rec['cost']:.6f}')}   (ledger state: {e['state']})")
    rep.check("the provider returned a response", bool(rec.get("ok")), "" if rec.get("ok") else str(rec.get("error"))[:200])
    rep.check("provider request ID present", bool(rec.get("request_id")))
    agree = model_agreement(requested, reported)
    rep.check("provider-reported model agrees with the requested ID", agree in ("same", "resolved"),
              f"{agree}: requested {show(requested)}, reported {show(reported)}")
    lacking = [k for k in USAGE_FIELDS if not isinstance(u.get(k), int)]
    rep.check("usage categories present", not lacking, f"{MISSING} {lacking}" if lacking else "")
    calc = recomputed_cost(u, pr)
    rep.check("charge equals tokens times the recorded prices", calc is not None and rec.get("cost") is not None and abs(calc - rec["cost"]) < 1e-9,
              f"recomputed {show(None if calc is None else f'${calc:.6f}')}")
    rep.check("ledger shows it charged at that amount", e["state"] == "charged" and rec.get("cost") is not None and abs((e["usd"] or 0) - rec["cost"]) < 1e-9,
              f"state {e['state']}, ${(e['usd'] or 0):.6f}")
    rep.check("charge within the reservation", rec.get("cost") is not None and rec["cost"] <= e["reserved"] + 1e-12)
    out = u.get("output_tokens")
    if cap:
        rep.check("output below the cap", isinstance(out, int) and out < cap,
                  f"{show(out)} of {cap} (headroom {cap - out if isinstance(out, int) else MISSING})")
    try:
        parsed = json.loads(rec.get("text") or "")
    except json.JSONDecodeError:
        parsed = None
    rep.check("visible reply is one JSON object", isinstance(parsed, dict), "" if isinstance(parsed, dict) else repr((rec.get("text") or "")[:120]))
    by, total = ledger_totals(ledger_entries(ledger))
    rep.note(f"ledger liability, all executions: ${total:.6f}; by allocation {json.dumps(by)}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--ledger", required=True)
    s.add_argument("--model", help="the roster alias of the request to read, e.g. terra or sonnet")
    s.add_argument("--reservation", help="the exact reservation ID, when --model matches more than one")
    s.add_argument("--max-output-tokens", type=int, default=16000)
    r = sub.add_parser("row")
    r.add_argument("run_dir")
    r.add_argument("--ledger", default=None)
    r.add_argument("--fixture", action="store_true", help="the run is a fake-provider fixture (for testing this checker)")
    a = ap.parse_args(argv)
    if a.cmd == "smoke":
        if not (a.model or a.reservation):
            ap.error("give --model or --reservation")
        rep = check_smoke(a.ledger, a.model, a.reservation, a.max_output_tokens)
    else:
        rep, _ = check_row(a.run_dir, a.ledger, a.fixture)
    print("\n".join(rep.lines))
    print(f"\n{'ALL CHECKS PASS' if rep.ok else 'FAILED: ' + '; '.join(rep.failed)}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
