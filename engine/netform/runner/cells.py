"""cells.py: the Shape of Inquiry cell registry and the immutable study plan (spec sections 2, 5, 7, 10).

THE FOUR CELLS. Agents never see a cell ID or a difficulty label: only the numerical rates and the
true description of the reading rule.

    cell-a  harder / chosen      delta_hard   chosen_sources
    cell-b  harder / universal   delta_hard   universal_reading
    cell-c  easier / chosen      delta_easy   chosen_sources
    cell-d  easier / universal   delta_easy   universal_reading

delta_hard and delta_easy are NOT written here. They come from the calibration artifact
(study/calibration/calibration.json, runner/soi_calibration.py), and only if that artifact verifies
against its own hash and both its selection and its confirmation passed. No calibration, no cells.

THE PLAN enumerates every scheduled (study, phase, block, cell) with the block's true state,
environmental seed, displayed label and execution order, before anything is run. It is built from
keyed streams, never from outcomes, and carries its own hash. Reports are built from the plan, so
a community that was never started is still a row.

Assignment rules (B blocks, B even):
  true state     a keyed shuffle of the block IDs; the first B/2 are better-U, the rest worse-U
  U label        B/2 blocks show U as Method A and B/2 as Method B overall. Within each state the
                 split is as even as possible, with complementary counts in the two states (B=10:
                 2/3 and 3/2; B=8: 2/2 and 2/2; B=6: 1/2 and 2/1). Which state gets which split,
                 and which blocks, are keyed draws
  roster slots   } functions of the block's environmental seed alone (engine/world.py), so they are
  directory      } the same in all four cells of a block
  cell order     the four rows of a Williams square (each cell first once, each ordered pair of
                 neighbours once), dealt to the blocks in a keyed order, so the rows are used as
                 equally often as B allows
  block order    a keyed permutation; complete blocks are executed one after another in it
"""
from __future__ import annotations

import json
from pathlib import Path

from ..engine.world import NAMESPACES, METHOD_LABELS, Protocol, World, canonical, sha256, stream

ROOT = Path(__file__).resolve().parents[1]
STUDY_ID = "shape-of-inquiry/v1"
PLAN_VERSION = "soi-plan/1"
CALIBRATION_PATH = ROOT / "study" / "calibration" / "calibration.json"
# Amended protocols (runner/amendment.py). Each has its own study ID, run-folder root and block numbers, so
# nothing made under it can collide with, or be mistaken for, anything made under the original protocol.
# The original protocol (STUDY_ID) keeps root "soi" and blocks numbered from 1, exactly as before.
AMENDED = {"shape-of-inquiry/v1+a1": {"amendment": "a1", "root": "soi-a1", "first_block": {"dev": 3, "main": 11, "fixture": 5}}}


def run_root(study_id):
    if study_id == STUDY_ID:
        return "soi"
    if study_id not in AMENDED:
        raise PlanError(f"unknown study {study_id!r}")
    return AMENDED[study_id]["root"]


def first_block(study_id, phase):
    return 1 if study_id == STUDY_ID else AMENDED[study_id]["first_block"][phase]
CELLS = {
    "cell-a": {"difficulty": "harder", "policy": "chosen_sources", "observer_label": "Harder / chosen"},
    "cell-b": {"difficulty": "harder", "policy": "universal_reading", "observer_label": "Harder / universal"},
    "cell-c": {"difficulty": "easier", "policy": "chosen_sources", "observer_label": "Easier / chosen"},
    "cell-d": {"difficulty": "easier", "policy": "universal_reading", "observer_label": "Easier / universal"},
}
PHASES = {"main": {"namespace": "soi_main", "allowed_blocks": (10, 8, 6)},
          "dev": {"namespace": "soi_dev", "allowed_blocks": (2, 4)},
          "fixture": {"namespace": "soi_fixture", "allowed_blocks": (2, 4)}}
WILLIAMS = [["cell-a", "cell-b", "cell-d", "cell-c"], ["cell-b", "cell-c", "cell-a", "cell-d"],
            ["cell-c", "cell-d", "cell-b", "cell-a"], ["cell-d", "cell-a", "cell-c", "cell-b"]]


class CalibrationError(Exception):
    pass


class PlanError(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------------------------
def load_calibration(path=CALIBRATION_PATH, check_sources=False):
    path = Path(path)
    if not path.exists():
        raise CalibrationError(f"no calibration artifact at {path}: the cells have no delta values yet")
    try:
        cal = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise CalibrationError(f"the calibration artifact is not valid JSON ({e})") from None
    if not isinstance(cal, dict) or cal.get("study_id") != STUDY_ID or not str(cal.get("calibration_version", "")).startswith("soi-calibration/"):
        raise CalibrationError("not a Shape of Inquiry calibration artifact")
    body = {k: v for k, v in cal.items() if k != "calibration_id"}
    if sha256(canonical(body)) != cal.get("calibration_id"):
        raise CalibrationError("the calibration artifact does not match its own hash (provenance mismatch)")
    if check_sources:
        from .config import source_hashes
        recorded = cal["reference"]["source_sha256"]
        now = source_hashes(list(recorded))
        changed = sorted(k for k in recorded if recorded[k] != now[k])
        if changed:
            raise CalibrationError("the reference implementation has changed since calibration (" + ", ".join(changed)
                                   + "): rerun the calibration before any paid main run")
    return cal


def registry(calibration=None, path=CALIBRATION_PATH, check_sources=False):
    """The four cells with their calibrated deltas, or CalibrationError."""
    cal = calibration if calibration is not None else load_calibration(path, check_sources)
    sel, conf = cal.get("selection") or {}, cal.get("confirmation") or {}
    if not (cal.get("passed") and sel.get("passed") and conf.get("passed")):
        raise CalibrationError("calibration did not pass selection and confirmation: no delta pair is available. "
                               + str(sel.get("reason") or conf.get("checks") or ""))
    hard, easy = sel["hard"], sel["easy"]
    if not (isinstance(hard, float) and isinstance(easy, float) and 0 < hard < easy < 0.5):
        raise CalibrationError("the calibrated pair violates 0 < delta_hard < delta_easy < 0.5")
    delta = {"harder": hard, "easier": easy}
    return {"study_id": STUDY_ID, "calibration_id": cal["calibration_id"], "delta_hard": hard, "delta_easy": easy,
            "cells": {cid: {**c, "delta": delta[c["difficulty"]]} for cid, c in CELLS.items()}}


def cell_protocol(reg, cell_id, state):
    """The task parameters of one (cell, true state) variant. Nothing else may be overridden."""
    if cell_id not in reg["cells"]:
        raise PlanError(f"unknown cell {cell_id!r}")
    c = reg["cells"][cell_id]
    return Protocol(delta=c["delta"], condition=c["policy"], state=state)


# ---------------------------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------------------------
def build_plan(phase, blocks, reg, roster):
    """roster: the eight model-family names (four of each of two), e.g. ["sonnet"] * 4 + ["terra"] * 4."""
    if phase not in PHASES:
        raise PlanError(f"unknown phase {phase!r}")
    if blocks not in PHASES[phase]["allowed_blocks"]:
        raise PlanError(f"{phase} plans have {PHASES[phase]['allowed_blocks']} blocks, not {blocks}")
    fams = sorted(roster)
    if len(fams) != 8 or len(set(fams)) != 2 or fams.count(fams[0]) != 4:
        raise PlanError("the roster must be four instances of each of two model families")
    ns = PHASES[phase]["namespace"]
    sid = reg["study_id"]
    if sid != STUDY_ID and sid not in AMENDED:
        raise PlanError(f"unknown study {sid!r}")
    first = first_block(sid, phase)
    key = (sid, PLAN_VERSION, phase, blocks)
    ids = list(range(first, first + blocks))
    half = blocks // 2
    order = ids[:]
    stream(*key, "true-state").shuffle(order)
    state = {b: ("better" if i < half else "worse") for i, b in enumerate(order)}
    # U labels: half A overall; near-even within each state, complementary across states
    lo, hi = half // 2, half - half // 2
    a_better = [lo, hi][stream(*key, "label-split").randrange(2)] if lo != hi else lo
    a_count = {"better": a_better, "worse": half - a_better}
    label = {}
    for st in ("better", "worse"):
        group = sorted(b for b in ids if state[b] == st)
        stream(*key, "label", st).shuffle(group)
        for i, b in enumerate(group):
            label[b] = METHOD_LABELS[0] if i < a_count[st] else METHOD_LABELS[1]
    exec_order = ids[:]
    stream(*key, "block-order").shuffle(exec_order)
    deal = ids[:]
    stream(*key, "cell-order").shuffle(deal)
    cell_order = {b: WILLIAMS[i % 4] for i, b in enumerate(deal)}
    block_rows, rows = [], []
    for pos, b in enumerate(exec_order, 1):
        w = World(Protocol(), ns, b, fams, u_label=label[b])        # assignments only: no outcome is generated
        block_rows.append({"block_id": b, "execution_position": pos, "true_state": state[b], "seed_namespace": ns,
                           "seed_index": b, "environmental_seed": NAMESPACES[ns] + b, "u_label": label[b],
                           "known_label": w.k_label, "cell_order": cell_order[b],
                           "assignments_sha256": sha256(canonical({"model_slots": w.family, "directory": w.directory,
                                                                   "label_mapping": {"K": w.k_label, "U": w.u_label}}))})
        for cpos, cid in enumerate(cell_order[b], 1):
            c = reg["cells"][cid]
            rows.append({"study_id": sid, "phase": phase, "block_id": b, "cell_id": cid, "true_state": state[b],
                         "environmental_seed": NAMESPACES[ns] + b, "delta": c["delta"], "policy": c["policy"],
                         "difficulty": c["difficulty"], "execution_order": (pos - 1) * 4 + cpos})
    plan = {"plan_version": PLAN_VERSION, "study_id": sid, "phase": phase, "blocks": blocks, "seed_namespace": ns,
            "calibration_id": reg["calibration_id"], "delta_hard": reg["delta_hard"], "delta_easy": reg["delta_easy"],
            "roster": {f: fams.count(f) for f in sorted(set(fams))},
            "requests_before_retries": blocks * 4 * 320,
            "block_table": block_rows, "rows": rows}
    if first != 1:                      # amended protocols only: the original plan format is unchanged
        plan["first_block"] = first
    plan["plan_hash"] = sha256(canonical(plan))
    return plan


def validate_plan(plan, reg=None):
    """Raises PlanError unless the plan is internally consistent, matches its hash, and satisfies the
    balance rules. With a registry, also that it was built from that calibration."""
    try:
        body = {k: v for k, v in plan.items() if k != "plan_hash"}
        if sha256(canonical(body)) != plan["plan_hash"]:
            raise PlanError("the plan does not match its own hash")
        if (plan["study_id"] != STUDY_ID and plan["study_id"] not in AMENDED) or plan["plan_version"] != PLAN_VERSION \
                or plan["phase"] not in PHASES:
            raise PlanError("not a Shape of Inquiry plan of a known version and phase")
        first = first_block(plan["study_id"], plan["phase"])
        if plan.get("first_block", 1) != first:
            raise PlanError("the plan's block numbering is not the one its protocol prescribes")
        B, bt, rows = plan["blocks"], plan["block_table"], plan["rows"]
        if B not in PHASES[plan["phase"]]["allowed_blocks"] or len(bt) != B or len(rows) != 4 * B:
            raise PlanError("wrong number of blocks or rows")
        ns = PHASES[plan["phase"]]["namespace"]
        if plan["seed_namespace"] != ns:
            raise PlanError("the plan uses the wrong seed namespace for its phase")
        if sorted(b["block_id"] for b in bt) != list(range(first, first + B)) or sorted(b["execution_position"] for b in bt) != list(range(1, B + 1)):
            raise PlanError("block IDs or execution positions are not a permutation")
        states = [b["true_state"] for b in bt]
        if states.count("better") != B // 2 or states.count("worse") != B // 2:
            raise PlanError("true states are not balanced")
        if [b["u_label"] for b in bt].count(METHOD_LABELS[0]) != B // 2:
            raise PlanError("displayed U labels are not balanced overall")
        per = {s: sum(b["u_label"] == METHOD_LABELS[0] for b in bt if b["true_state"] == s) for s in ("better", "worse")}
        if abs(per["better"] - (B // 2 - per["better"])) > 1:
            raise PlanError("displayed U labels are not split as evenly as possible within a state")
        seen = set()
        by_block = {b["block_id"]: b for b in bt}
        for r in rows:
            b = by_block[r["block_id"]]
            k = (r["block_id"], r["cell_id"])
            if k in seen or r["cell_id"] not in CELLS or r["true_state"] != b["true_state"] \
                    or r["environmental_seed"] != NAMESPACES[ns] + r["block_id"] \
                    or r["environmental_seed"] != b["environmental_seed"] \
                    or r["policy"] != CELLS[r["cell_id"]]["policy"] or r["difficulty"] != CELLS[r["cell_id"]]["difficulty"] \
                    or r["delta"] != (plan["delta_hard"] if r["difficulty"] == "harder" else plan["delta_easy"]):
                raise PlanError(f"row {k} is inconsistent with its block or cell")
            seen.add(k)
        for b in bt:
            if sorted(b["cell_order"]) != sorted(CELLS):
                raise PlanError("a block does not contain each cell exactly once")
        if sorted(r["execution_order"] for r in rows) != list(range(1, 4 * B + 1)):
            raise PlanError("execution order is not a permutation")
        if not 0 < plan["delta_hard"] < plan["delta_easy"] < 0.5:
            raise PlanError("the plan's deltas are out of order")
    except (KeyError, TypeError) as e:
        raise PlanError(f"malformed plan ({e!r})") from None
    if reg is not None and (plan["calibration_id"] != reg["calibration_id"] or plan["delta_hard"] != reg["delta_hard"]
                            or plan["delta_easy"] != reg["delta_easy"]):
        raise PlanError("the plan was built from a different calibration than the registry in use")
    if reg is not None and plan["study_id"] != reg["study_id"]:
        raise PlanError(f"the plan belongs to {plan['study_id']}, not to the protocol in use ({reg['study_id']})")
    return plan


def plan_row(plan, block_id, cell_id):
    for r in plan["rows"]:
        if r["block_id"] == block_id and r["cell_id"] == cell_id:
            return r
    raise PlanError(f"block {block_id} / {cell_id} is not a scheduled row of this plan")


def plan_block(plan, block_id):
    for b in plan["block_table"]:
        if b["block_id"] == block_id:
            return b
    raise PlanError(f"block {block_id} is not in this plan")
