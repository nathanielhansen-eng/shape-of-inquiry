"""main_package.py: the DRAFT main-study freeze, its dry checks, and (separately) its activation.

Three things are kept apart (handover of 17 November 2026):

    approving the plan            a review of the draft package. Nothing in the code changes.
    activating the live freeze    `activate`, below. It writes study/soi_frozen.json. NOT part of drafting.
    authorizing paid main runs    `study run --phase main ... --confirm-paid`. A separate decision again.

    python -m netform.runner.main_package draft --protocol a1        # writes the draft package; sends nothing
    python -m netform.runner.main_package check --protocol a1        # dry checks of the draft; sends nothing
    python -m netform.runner.main_package activate --protocol a1 --confirm-activate   # NOT to be run before approval

A DRAFT IS INERT. It is written with freeze_version "soi-freeze-draft/1", which the runner does not
recognise: copying a draft to the live path unlocks nothing. Its content is produced by the existing
freeze writer (runner/config.py write_study_freeze), so everything that writer refuses is refused here.

DRY CHECKS run the existing gate (check_study_freeze) against a temporary copy of the draft carrying the
live version string, in a temporary directory. The live path is never written by `draft` or `check`.

ACTIVATION re-derives everything from the code as it then stands (calibrated sources current, the plan on
disk, the eight configurations the current adapters and settings produce) and refuses unless all of it
equals the draft. It refuses if a live freeze exists. It never overwrites.

Building the configurations constructs the two provider clients (the keys must be present) and sends nothing.
"""
from __future__ import annotations

import argparse
import copy
import json
import tempfile
import time
from pathlib import Path

from ..engine.world import canonical, sha256
from . import study
from .cells import CELLS, CalibrationError, PlanError, plan_row, registry, validate_plan
from .config import (STUDY_FREEZE_PATH, STUDY_FREEZE_VERSION, FreezeError, check_study_freeze, variant_key, write_atomic,
                     write_study_freeze)

ROOT = Path(__file__).resolve().parents[1]
DRAFT_VERSION = "soi-freeze-draft/1"
DRAFT_NAME = "soi_frozen.DRAFT.json"
SETTINGS = {"roster": "terra:4,sonnet:4", "effort": "low", "max_output_tokens": 16000}


def draft_dir(protocol):
    return ROOT / "study" / f"main_{protocol}_draft"


def the_registry(protocol, check_sources=True):
    if protocol == "v1":
        return registry(check_sources=check_sources)
    from . import amendment
    return amendment.registry(protocol, check_sources=check_sources)


def main_plan(protocol, reg, blocks=10):
    plans = study.PLANS if protocol == "v1" else ROOT / "study" / f"plans_{protocol}"
    plan = study.load_plan(study.plan_path("main", blocks, plans), reg)
    if plan["phase"] != "main":
        raise FreezeError("not a main-phase plan")
    return plan


def llm_variants(plan, reg, settings=SETTINGS):
    """The eight (cell, true state) configurations the current code and these settings give. Nothing is sent."""
    from ..agents.llm import LLMProvider, roster_families
    fams = roster_families(settings["roster"])
    return study.expected_variants(plan, reg, fams, lambda w: {lab: LLMProvider(w.family[lab], settings["effort"], settings["max_output_tokens"])
                                                              for lab in w.labs})


def build_draft(plan, variants, reg, written_by, settings=SETTINGS, extra=None):
    """The draft document (not written). Made by the real freeze writer, then marked as a draft."""
    with tempfile.TemporaryDirectory() as tmp:
        doc = write_study_freeze(Path(tmp) / "f.json", plan, variants, reg, written_by)
    doc = dict(doc, freeze_version=DRAFT_VERSION,
               draft_note="DRAFT. Not a freeze: the runner does not recognise this version, so this file unlocks nothing, "
                          "wherever it is copied. Activation is a separate, explicitly authorized step.",
               settings=settings, **(extra or {}))
    doc.pop("frozen_at", None)
    doc.pop("frozen_by", None)
    doc["drafted_at"], doc["drafted_by"] = time.strftime("%Y-%m-%dT%H:%M:%S"), written_by
    body = {k: v for k, v in doc.items() if k not in ("draft_id", "drafted_at")}
    doc["draft_id"] = sha256(canonical(body))
    return doc


def load_draft(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("freeze_version") != DRAFT_VERSION:
        raise FreezeError("not a draft freeze")
    body = {k: v for k, v in doc.items() if k not in ("draft_id", "drafted_at")}
    if sha256(canonical(body)) != doc.get("draft_id"):
        raise FreezeError("the draft does not match its own hash")
    return doc


def as_live(draft, frozen_by):
    """What activation would write: the draft's plan and variants under the live version string."""
    return {"freeze_version": STUDY_FREEZE_VERSION, "study_id": draft["study_id"], "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "frozen_by": frozen_by, "calibration_id": draft["calibration_id"], "study_family_id": draft["study_family_id"],
            "plan": draft["plan"], "variants": draft["variants"], "activated_from_draft": draft["draft_id"], "settings": draft.get("settings")}


def dry_check(draft, reg, variants, other=None):
    """Run the real gate against a temporary live-versioned copy. Returns [(name, passed, detail)].
    variants: the configurations the current code gives. other: {"reg", "plan", "variants"} of another protocol."""
    out = []

    def expect_ok(name, fn):
        try:
            fn()
            out.append((name, True, ""))
        except (FreezeError, PlanError, CalibrationError) as e:
            out.append((name, False, f"refused: {e}"))

    def expect_refusal(name, fn):
        try:
            fn()
            out.append((name, False, "was ACCEPTED"))
        except (FreezeError, PlanError, CalibrationError) as e:
            out.append((name, True, str(e)[:110]))

    plan = draft["plan"]
    with tempfile.TemporaryDirectory() as tmp:
        live = Path(tmp) / "live.json"
        write_atomic(live, json.dumps(as_live(draft, "dry check")))
        rows = sorted(plan["rows"], key=lambda r: r["execution_order"])

        def cfg(r, v=variants):
            return v[variant_key(r["cell_id"], r["true_state"])]
        expect_ok(f"all {len(rows)} scheduled rows are accepted with their own variant",
                  lambda: [check_study_freeze(cfg(r), r["block_id"], r["cell_id"], reg, live) for r in rows])
        r0 = rows[0]
        flip = "worse" if r0["true_state"] == "better" else "better"
        expect_refusal("wrong true state", lambda: check_study_freeze(variants[variant_key(r0["cell_id"], flip)], r0["block_id"], r0["cell_id"], reg, live))
        other_cell = next(c for c in CELLS if CELLS[c]["difficulty"] != CELLS[r0["cell_id"]]["difficulty"] and CELLS[c]["policy"] == CELLS[r0["cell_id"]]["policy"])
        expect_refusal("wrong delta (the other difficulty's configuration)",
                       lambda: check_study_freeze(variants[variant_key(other_cell, r0["true_state"])], r0["block_id"], r0["cell_id"], reg, live))
        other_policy = next(c for c in CELLS if CELLS[c]["difficulty"] == CELLS[r0["cell_id"]]["difficulty"] and c != r0["cell_id"])
        expect_refusal("wrong reading policy",
                       lambda: check_study_freeze(variants[variant_key(other_policy, r0["true_state"])], r0["block_id"], r0["cell_id"], reg, live))
        expect_refusal("a block that is not in the plan", lambda: check_study_freeze(cfg(r0), 1, r0["cell_id"], reg, live))

        def changed(path, value):
            c = copy.deepcopy(cfg(r0))
            node = c["scientific"]
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = value
            c["scientific_id"] = sha256(canonical(c["scientific"]))
            return c
        fam = sorted(cfg(r0)["scientific"]["models"])[0]
        src = sorted(cfg(r0)["scientific"]["source_sha256"])[0]
        for name, path, value in (("wrong model effort", ("models", fam, "effort"), "high"),
                                  ("wrong output cap", ("models", fam, "max_output_tokens"), 32000),
                                  ("prompt caching switched back on", ("models", fam, "prompt_caching"), "on"),
                                  ("a changed source file", ("source_sha256", src), "0" * 64),
                                  ("a changed prompt template", ("prompt_templates_sha256",), "0" * 64),
                                  ("a different batch size", ("protocol", "batch"), 1),
                                  ("a different horizon", ("protocol", "rounds"), 10)):
            expect_refusal(name, lambda p=path, v=value: check_study_freeze(changed(p, v), r0["block_id"], r0["cell_id"], reg, live))
        # a wrong plan: the freeze must be for the plan in use (the runner compares plan hashes after the gate)
        edited = copy.deepcopy(as_live(draft, "dry check"))
        edited["plan"]["rows"][0]["true_state"] = flip
        bad = Path(tmp) / "bad.json"
        write_atomic(bad, json.dumps(edited))
        expect_refusal("an edited frozen plan", lambda: check_study_freeze(cfg(r0), r0["block_id"], r0["cell_id"], reg, bad))
        if other:
            orow = sorted(other["plan"]["rows"], key=lambda r: r["execution_order"])[0]
            expect_refusal("an original-protocol configuration against this freeze",
                           lambda: check_study_freeze(other["variants"][variant_key(r0["cell_id"], r0["true_state"])], r0["block_id"], r0["cell_id"], reg, live))
            expect_refusal("this freeze used under the original protocol's registry",
                           lambda: check_study_freeze(cfg(r0), r0["block_id"], r0["cell_id"], other["reg"], live))
            expect_refusal("an original-protocol row against this freeze",
                           lambda: check_study_freeze(other["variants"][variant_key(orow["cell_id"], orow["true_state"])], orow["block_id"], orow["cell_id"], reg, live))
        # the draft itself, placed where the live freeze goes, unlocks nothing
        as_is = Path(tmp) / "draft_in_live_place.json"
        write_atomic(as_is, json.dumps(draft))
        expect_refusal("the draft file itself used as a freeze", lambda: check_study_freeze(cfg(r0), r0["block_id"], r0["cell_id"], reg, as_is))
        expect_refusal("no freeze file at all", lambda: check_study_freeze(cfg(r0), r0["block_id"], r0["cell_id"], reg, Path(tmp) / "absent.json"))
    return out


def compare_with_development(variants, expected_path):
    """Differences between the eight main configurations and the development ones declared before the development
    runs. An empty list means the main study would run exactly what development validated."""
    if not Path(expected_path).exists():
        return [f"no development declaration at {expected_path}"]
    dev = json.loads(Path(expected_path).read_text(encoding="utf-8"))["variants"]
    out = []
    from .config import diff
    for k in sorted(variants):
        if k not in dev:
            out.append(f"{k}: not in the development declaration")
        elif dev[k]["scientific_id"] != variants[k]["scientific_id"]:
            out.append(f"{k}: differs at " + ", ".join(diff(dev[k]["scientific"], variants[k]["scientific"])[:8]))
    return out


def activate(protocol, draft_path, live_path=STUDY_FREEZE_PATH, frozen_by="", variants=None, reg=None):
    """Write the live freeze from an approved draft. Refuses unless the code as it now stands reproduces the draft."""
    live_path = Path(live_path)
    if live_path.exists():
        raise FreezeError(f"{live_path} exists. A live freeze is never overwritten.")
    if not frozen_by:
        raise FreezeError("activation needs the name of whoever authorized it")
    draft = load_draft(draft_path)
    reg = reg or the_registry(protocol, check_sources=True)
    if draft["calibration_id"] != reg["calibration_id"] or draft["study_id"] != reg["study_id"]:
        raise FreezeError("the draft was made under a different protocol or confirmation than the one now in force")
    plan = validate_plan(draft["plan"], reg)
    on_disk = main_plan(protocol, reg, plan["blocks"])
    if on_disk["plan_hash"] != plan["plan_hash"]:
        raise FreezeError("the main plan on disk is not the draft's plan")
    variants = variants if variants is not None else llm_variants(plan, reg, draft.get("settings") or SETTINGS)
    now = {k: {"scientific_id": v["scientific_id"], "scientific": v["scientific"]} for k, v in variants.items()}
    if now != draft["variants"]:
        changed = sorted(k for k in draft["variants"] if now.get(k) != draft["variants"][k])
        raise FreezeError("the code or settings no longer produce the drafted configurations (" + ", ".join(changed) + "): redraft and re-review")
    doc = as_live(draft, frozen_by)
    write_atomic(live_path, json.dumps(doc, indent=1))
    for r in plan["rows"][:1]:        # the written file passes the real gate
        check_study_freeze(variants[variant_key(r["cell_id"], r["true_state"])], r["block_id"], r["cell_id"], reg, live_path)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("draft", "check", "activate"):
        s = sub.add_parser(name)
        s.add_argument("--protocol", required=True, choices=["a1"])
        s.add_argument("--blocks", type=int, default=10)
    sub.choices["activate"].add_argument("--confirm-activate", action="store_true")
    sub.choices["activate"].add_argument("--authorized-by", default="")
    a = ap.parse_args(argv)
    d = draft_dir(a.protocol)
    try:
        reg = the_registry(a.protocol, check_sources=True)
        plan = main_plan(a.protocol, reg, a.blocks)
        if a.cmd == "draft":
            if (d / DRAFT_NAME).exists():
                raise FreezeError(f"{d / DRAFT_NAME} exists. A draft is not overwritten; move it aside deliberately.")
            variants = llm_variants(plan, reg)
            doc = build_draft(plan, variants, reg, "main_package draft",
                              extra={"amendment": reg.get("amendment"), "amendment_id": reg.get("amendment_id"),
                                     "base_calibration_id": reg.get("base_calibration_id")})
            d.mkdir(parents=True, exist_ok=True)
            write_atomic(d / DRAFT_NAME, json.dumps(doc, indent=1))
            print(f"{d / DRAFT_NAME}\ndraft {doc['draft_id']}  plan {plan['plan_hash']}  family {doc['study_family_id']}\n"
                  "DRAFT: inert. The live freeze was not written.")
        elif a.cmd == "check":
            draft = load_draft(d / DRAFT_NAME)
            variants = llm_variants(plan, reg)
            v1 = registry()
            from ..agents.llm import roster_families
            v1_plan = main_plan("v1", v1)
            other = {"reg": v1, "plan": v1_plan, "variants": llm_variants(v1_plan, v1)}
            results = dry_check(draft, reg, variants, other)
            results.append(("the draft equals what the current code and settings produce",
                            {k: {"scientific_id": v["scientific_id"], "scientific": v["scientific"]} for k, v in variants.items()} == draft["variants"], ""))
            dev = compare_with_development(variants, study.expected_path(study.RUNS, dict(plan, phase="dev")))
            results.append(("the eight main configurations equal the declared development ones", not dev, "; ".join(dev)[:300]))
            results.append(("the live freeze is absent", not STUDY_FREEZE_PATH.exists(), str(STUDY_FREEZE_PATH)))
            for name, ok, detail in results:
                print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))
            bad = [n for n, ok, _ in results if not ok]
            print("\n" + ("ALL DRY CHECKS PASS" if not bad else "FAILED: " + "; ".join(bad)))
            return 1 if bad else 0
        else:
            if not a.confirm_activate:
                raise SystemExit("refusing: activation writes the live main-study freeze. It needs --confirm-activate and --authorized-by, "
                                 "after the draft has been reviewed and Nat has approved activation.")
            doc = activate(a.protocol, d / DRAFT_NAME, frozen_by=a.authorized_by)
            print(f"{STUDY_FREEZE_PATH}: live freeze written from draft {doc['activated_from_draft']}. Paid main runs still need their own authorization.")
    except (FreezeError, PlanError, CalibrationError, study.StudyError) as e:
        raise SystemExit(f"refusing: {e}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
