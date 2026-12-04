"""journal.py: append-only JSON-lines journals that survive a crash mid-write (review round 2, finding 1).

Used for the spending ledger and for the response journals (raw_calls.jsonl, smoke_calls.jsonl).

TORN-JOURNAL POLICY

A record is COMMITTED once its line, newline included, is on disk. append() writes every byte of
the line (write_all: a short write is continued, a write that makes no progress is an error) and
then syncs, and only then returns; the caller acts (sends a request, settles a reservation) only
after that. If the write or the sync fails, append() raises and the caller does not act. So after a crash a journal can end in at most one unfinished line, and the action
that line would have authorized never happened.

open_journal() must be called, under the exclusive accounting lock, before anything is appended
or read. It establishes a valid append boundary or refuses:

  1. Every newline-terminated line must be a JSON object. If one is not, that is corruption of a
     committed record, not a torn tail: JournalCorrupt is raised and nothing is changed. A person
     has to look. Nothing is discarded as "recoverable" on the journal's say-so.
  2. Bytes after the last newline are an incomplete trailing write, whatever they look like (even
     if they happen to parse). They are copied to a quarantine file beside the journal
     (<journal>.torn-<sha256 prefix>), written completely and synced under a temporary name, read
     back, and renamed; only then is the journal truncated back to the last newline; then a
     recovery record naming the quarantine file is appended. Committed records are never touched.
  3. New records are therefore never joined onto damaged bytes. append() also refuses to write
     if the file does not end in a newline.

Recovery can itself be interrupted at any point and simply runs again: the quarantine file is
named by its content (writing it twice is harmless); truncation only ever removes the unfinished
tail; a quarantine file with no recovery record yet gets one on the next open; a torn recovery
record is itself an unfinished tail and is quarantined in turn. At no point does a committed
reservation disappear, so at no point is there permission to spend against missing liability.

What a quarantined record means for accounting (conservative in every case):
  torn reservation  the request was never sent (it is sent only after the reservation commits);
  torn settlement   the reservation stays open, counted in full, until recovered or reconciled;
  torn response     the response is not trusted; its reservation stays open and the run stops
                    until an operator reconciles it (the quarantine file may help them).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

RECOVERY_KEY = "journal_recovery"


# On macOS os.fsync() hands data to the drive but does not make the drive flush its cache;
# F_FULLFSYNC does. It is slow, so the paid entry point switches it on (runner/run.py) and the
# fake-provider tests leave it off. Where F_FULLFSYNC does not exist, fsync is used.
FULL_SYNC = False


# Seams for fault injection in tests: the three system calls a journal write depends on.
_raw_write = os.write
_fsync = os.fsync


def _full_fsync(fd):
    fcntl.fcntl(fd, fcntl.F_FULLFSYNC)


def sync(fd):
    if FULL_SYNC and hasattr(fcntl, "F_FULLFSYNC"):
        _full_fsync(fd)
    else:
        _fsync(fd)


class JournalCorrupt(Exception):
    """A committed journal record is unreadable. Fail closed: repair by hand before spending."""


class JournalWriteError(OSError):
    """A journal write did not complete. Whatever depended on it must not happen."""


def write_all(fd, data: bytes):
    """Write every byte of data to fd, or raise. THE COMPLETE-WRITE CONTRACT (review round 3):

    os.write() may accept only part of a buffer and still return normally. So the returned count is
    checked and the remainder is written until nothing is left. Each pass must make progress: a
    write that accepts zero bytes is a failure (JournalWriteError), never success and never a
    reason to spin. The loop is therefore bounded by the length of the data. An error from the
    operating system (disk full, I/O error) propagates as it is. Python already retries a write
    interrupted by a signal; if a signal handler raises instead, that exception propagates too.
    There is no retry of a failed write and no wait: persistent failure fails at once.

    Returning normally means all bytes were handed to the file. It does NOT yet mean the record is
    committed: the caller must also sync, and only then act."""
    view = memoryview(data)
    done = 0
    while done < len(view):
        n = _raw_write(fd, view[done:])
        if n is None or n <= 0:
            raise JournalWriteError(f"write accepted no bytes after {done} of {len(view)}")
        if n > len(view) - done:
            raise JournalWriteError(f"write reported {n} bytes for a {len(view) - done}-byte buffer")
        done += n
    return done


def _fsync_dir(path: Path):
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        sync(fd)
    finally:
        os.close(fd)


def _write_line(path: Path, row: dict):
    """One record: all of its bytes, newline included, then the sync. Returns only after both.
    If either fails the exception reaches the caller before it can act on the record. Bytes
    already written stay where they are, as an unfinished tail (or, if only the sync failed, as a
    whole line): the next open_journal() deals with them under the torn-journal policy. Until then
    append() refuses to add anything after an unfinished tail, so one failed write stops the
    process from journaling further rather than letting it write past the damage."""
    data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    new = not path.exists()
    fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        write_all(fd, data)
        sync(fd)
    finally:
        os.close(fd)
    if new:
        _fsync_dir(path)


def _preserve(q: Path, data: bytes):
    """Write a quarantine file completely before it gets its final name: written under a temporary
    name, every byte, synced, read back and compared, then renamed. A file called *.torn-<hash>
    therefore always holds the whole tail. If anything fails, the journal has not been touched."""
    tmp = q.with_name(q.name.replace(".torn-", ".quarantine-tmp-"))
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        write_all(fd, data)
        sync(fd)
    finally:
        os.close(fd)
    if tmp.read_bytes() != data:
        raise JournalWriteError(f"{tmp} does not hold the bytes it was given")
    os.replace(tmp, q)
    _fsync_dir(q)


def append(path: Path, row: dict):
    """Append one record durably. Refuses to join it onto an unfinished line."""
    path = Path(path)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                raise JournalCorrupt(f"{path} does not end at a record boundary; open_journal() must repair it first")
    _write_line(path, row)


def is_recovery(row) -> bool:
    return isinstance(row, dict) and RECOVERY_KEY in row


def open_journal(path: Path, _interrupt=None):
    """Validate, repair a torn tail if there is one, and return the committed records (recovery
    records included; filter with is_recovery). _interrupt(step) is a test seam."""
    path = Path(path)
    step = _interrupt or (lambda name: None)
    if not path.exists():
        return []
    raw = path.read_bytes()
    cut = raw.rfind(b"\n") + 1               # 0 if there is no newline at all
    body, tail = raw[:cut], raw[cut:]
    rows = []
    for n, line in enumerate(body.split(b"\n")[:-1], 1):
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise JournalCorrupt(f"{path} line {n}: a committed record is unreadable ({e}). This is not a torn "
                                 "final line. Nothing was changed; inspect and repair the file by hand.") from None
        if not isinstance(row, dict):
            raise JournalCorrupt(f"{path} line {n}: a committed record is not a JSON object. Nothing was changed.")
        rows.append(row)
    known = {r[RECOVERY_KEY]["quarantine"] for r in rows if is_recovery(r)}
    pending = []
    if tail:
        digest = hashlib.sha256(tail).hexdigest()
        q = path.with_name(f"{path.name}.torn-{digest[:16]}")
        _preserve(q, tail)                   # complete and synced, or an exception: only then may we truncate
        step("after_quarantine")
        fd = os.open(str(path), os.O_WRONLY)
        try:
            os.ftruncate(fd, cut)            # removes only the unfinished tail
            sync(fd)
        finally:
            os.close(fd)
        step("after_truncate")
    # any quarantine file not yet named by a recovery record (this repair, or one interrupted earlier)
    for q in sorted(path.parent.glob(path.name + ".torn-*")):
        if q.name not in known:
            pending.append(q)
    for q in pending:
        data = q.read_bytes()
        if hashlib.sha256(data).hexdigest()[:16] != q.name.rsplit(".torn-", 1)[1]:
            raise JournalCorrupt(f"{q} does not hold the bytes its name says it should. Nothing more was changed; "
                                 "inspect it by hand before spending.")
        rec = {RECOVERY_KEY: {"quarantine": q.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                              "meaning": "an unfinished final record was moved aside; it was never committed",
                              "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}}
        _write_line(path, rec)
        rows.append(rec)
        step("after_recovery_record")
    return rows
