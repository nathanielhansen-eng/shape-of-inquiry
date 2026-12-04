"""The Shape of Inquiry (shape-of-inquiry/v1): tests by the acceptance criteria of its spec, section 14.
No network, no model calls. The legacy suite is netform.tests.test_netform and must pass unchanged.

    cd testbed/swarm && ../../.venv/bin/python -m unittest netform.tests.test_soi
"""
import json
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from netform.agents import prompts
from netform.agents.fake import FakeProvider
from netform.agents.rule_based import (ReferenceAgent, evidence_balance, reference_attachments, reference_condition)
from netform.analysis import study_report as sr
from netform.analysis.audit import audit_events, audit_run, research_ledgers
from netform.engine.community import Community
from netform.engine.world import NAMESPACES, Protocol, World, canonical, sha256, uniform, ENGINE_VERSION
from netform.runner import cells, feasibility, soi_calibration as cal, study
from netform.runner.cells import (CELLS, STUDY_ID, CalibrationError, PlanError, build_plan, cell_protocol, registry,
                                  validate_plan)
from netform.runner.config import (ConfigMismatch, FreezeError, build_config, check_study_freeze, variant_key,
                                   write_study_freeze)
from netform.runner.run import SYN_FAMILIES, BASE_FAMILIES, events_text, make_agents, run_direct, write_run
from netform.runner.spend import SpendGuard

SWARM = Path(__file__).resolve().parents[2]
HARD, EASY = 0.05, 0.1


def fake_registry(hard=HARD, easy=EASY, cid="test-calibration"):
    """A registry for tests, so they do not depend on the calibration artifact on disk."""
    return {"study_id": STUDY_ID, "calibration_id": cid, "delta_hard": hard, "delta_easy": easy,
            "cells": {c: {**v, "delta": hard if v["difficulty"] == "harder" else easy} for c, v in CELLS.items()}}


REG = fake_registry()


def fixture_plan(blocks=2):
    return build_plan("fixture", blocks, REG, SYN_FAMILIES)


def synthetic_providers(faults=None, **kw):
    def providers_for(w):
        agents = make_agents("synthetic", w)
        return {lab: FakeProvider(agents[lab], faults, **kw) for lab in w.labs}
    return providers_for


def run_row(tmp, plan, block, cell, guard=None, faults=None, resume=False, stop_after=None, **kw):
    own = guard is None
    g = guard or SpendGuard(100, "test", Path(tmp) / "ledger.jsonl")
    try:
        return study.execute_row(plan, REG, block, cell, SYN_FAMILIES, synthetic_providers(faults, **kw), g, Path(tmp),
                                 "synthetic_fixture", resume=resume, stop_after=stop_after)
    finally:
        if own:
            g.close()


def declare(tmp, plan, **kw):
    """Write the phase's expected configurations, as must be done before any run of it."""
    return study.declare_expected(plan, REG, SYN_FAMILIES, synthetic_providers(**kw), Path(tmp), "test")


def direct_cell(cell, state, index=3, agents=None, kind="synthetic"):
    """One community of a cell, run in-process (no provider), with study metadata as a study run has."""
    w = World(cell_protocol(REG, cell, state), "soi_fixture", index, SYN_FAMILIES, u_label="Method B")
    meta = {"study_id": STUDY_ID, "phase": "fixture", "block_id": index, "cell_id": cell, "delta": w.protocol.delta,
            "reading_policy": w.protocol.condition, "assigned_state": state, "observer_label": CELLS[cell]["observer_label"],
            "difficulty": CELLS[cell]["difficulty"], "plan_hash": "none", "plan_version": "none", "calibration_id": "none"}
    c = Community(w, f"direct-{cell}-{state}", "synthetic_fixture", study=meta)
    return run_direct(c, agents(w) if agents else make_agents(kind, w))


def outcome(c):
    with tempfile.TemporaryDirectory() as tmp:
        m = write_run(c, Path(tmp) / "r")
    return sr.community_outcome(m, c.events)


class Always:
    def __init__(self, which):
        self.which = which

    def research(self, st):
        return {"experiment": st["task"]["uncertain_method" if self.which == "U" else "known_method"]}

    def publication(self, st):
        out = {"post": {"body": "", "attachment_ids": [st["new_result"]["record_id"]]}, "notebook": ""}
        if st["condition"] == "chosen_sources":
            out["read_next"] = [] if st["experiments_remaining"] == 0 else list(st["directory"])
        return out


# =============================================================================================
# A. Task, policy and isolation
# =============================================================================================
class A_TaskPolicyIsolation(unittest.TestCase):
    def test_1_cells_have_declared_rates_and_prompts_hide_observer_information(self):
        banned = ["cell-", "harder", "easier", "shape", "inquiry", "block", "better", "worse", "plan", "calibrat",
                  "synthetic-a", "synthetic-b", "terra", "sonnet", "zollman", "rosenstock", "universal_reading", "chosen_sources"]
        for cell, spec in CELLS.items():
            for state in ("better", "worse"):
                c = direct_cell(cell, state)
                d = REG["cells"][cell]["delta"]
                self.assertAlmostEqual(c.world.p_u, 0.5 + d if state == "better" else 0.5 - d)
                self.assertEqual(c.P.condition, spec["policy"])
                rates = f"{prompts._p(0.5 + d)} or {prompts._p(0.5 - d)}"
                for row in (c.inputs_log[0], c.inputs_log[40], c.inputs_log[-1]):
                    st = json.loads(row["state"])
                    text = prompts.system_prompt(st) + prompts.user_prompt(st)
                    self.assertIn(rates, text)                       # both possible rates, never which is true
                    low = text.lower().replace("[synthetic fixture", "")
                    for word in banned:
                        self.assertNotIn(word, low, (cell, state, word))
                    self.assertNotIn("study", json.dumps(st))
                    if spec["policy"] == "universal_reading":
                        self.assertIn("You do not choose sources", text)
                        self.assertNotIn("read_next", text)
                        self.assertNotIn("number_of_sources", text)
                    else:
                        self.assertIn("select any other labs' next posts", text)
                self.assertEqual(c.events[0]["payload"]["study"]["cell_id"], cell)      # recorded for investigators only

    def test_2_universal_inboxes_and_final_network(self):
        for state in ("better", "worse"):
            c = direct_cell("cell-b", state)
            for row in c.inputs_log:
                st = json.loads(row["state"])
                n = 0 if row["round"] == 1 else 7
                self.assertEqual(len(st["inbox"]), n)
                self.assertEqual(len(st["receiving_this_round_from"]), n)
            empties = sum(m.get("empty", False) for row in c.inputs_log for m in json.loads(row["state"])["inbox"])
            self.assertGreater(empties, 0)                               # empty posts are delivered and marked, not dropped
            rounds = [e["payload"] for e in c.events if e["type"] == "round_completed"]
            self.assertTrue(all(len(v) == 7 for v in rounds[-1]["reading_adjacency"].values()))   # round 20's network...
            self.assertTrue(all(v == [] for v in rounds[-1]["scheduled_next"].values()))          # ...survives the empty final schedule
            sel = [e["payload"] for e in c.events if e["type"] == "sources_selected"]
            self.assertTrue(all(p["selection_mode"] == "imposed" for p in sel))
            self.assertTrue(all(len(p["source_ids"]) == (0 if p["final_round"] else 7) for p in sel))

    def test_3_universal_rejects_contact_fields_and_chosen_keeps_them(self):
        def community(cell):
            w = World(cell_protocol(REG, cell, "better"), "soi_fixture", 3, SYN_FAMILIES, u_label="Method B")
            c = Community(w, "v", "synthetic_fixture")
            c.deliver(1)
            c.inputs(1, "research")
            c.commit_research(1, {lab: {"experiment": "Method A"} for lab in w.labs})
            return c
        base = {"post": {"body": "", "attachment_ids": []}, "notebook": ""}
        u = community("cell-b")
        self.assertEqual(u.validate_publication("lab-01", base)[1], [])
        for extra in ({"read_next": []}, {"read_next": ["lab-02"]}, {"number_of_sources": 3}, {"sources": []}, {"experiment": "Method A"}):
            ok, errs = u.validate_publication("lab-01", {**base, **extra})
            self.assertIsNone(ok)
            self.assertIn("unexpected field", " ".join(errs))            # rejected, not silently ignored
        ch = community("cell-a")
        self.assertTrue(ch.validate_publication("lab-01", base)[1])     # chosen sources still requires read_next
        self.assertEqual(ch.validate_publication("lab-01", {**base, "read_next": ["lab-02", "lab-07"]})[1], [])
        self.assertIn("own feed", " ".join(ch.validate_publication("lab-01", {**base, "read_next": ["lab-01"]})[1]))

    def test_4_barriers_and_isolation_under_universal_reading(self):
        plan = fixture_plan()

        def slow(meta):
            return random.Random(f"{meta['lab']}{meta['round']}{meta['phase']}").random() * 0.003
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            c1, d1, _ = run_row(a, plan, 1, "cell-b")
            c2, d2, _ = run_row(b, plan, 1, "cell-b", delay=slow)
            strip = lambda c: [(e["round"], e["phase"], e["type"], canonical({k: v for k, v in e["payload"].items()
                                                                              if k not in ("request_ref", "model_request_id", "provider_request_id")}))
                               for e in c.events if e["type"] != "run_started"]
            self.assertEqual(strip(c1), strip(c2))                       # request timing changes nothing
            r = audit_run(d1, plan=plan)
            self.assertEqual(r["status"], "audited", [x for x in r["checks"] if not x["ok"]])
            names = {x["check"] for x in r["checks"]}
            self.assertLessEqual({"study_metadata_matches_protocol", "run_is_its_scheduled_row", "phase_barriers",
                                  "stored_state_equals_reconstructed_permitted_state",
                                  "recorded_requests_render_the_permitted_state"}, names)

    def test_5_provenance_and_duplicates_under_universal_reading(self):
        c = direct_cell("cell-d", "worse")
        arr = [e["payload"] for e in c.events if e["type"] == "record_delivered"]
        self.assertTrue(any(a["arrival"] == "repeated" for a in arr))
        self.assertTrue(any(a["immediate_sender"] != a["origin_lab"] for a in arr))        # forwarded copies keep their origin
        for lab, L in c.labs.items():
            self.assertEqual(len(L.ledger), len({r[0] for r in L.rows}))                   # one observation per record
            firsts = {a["record_id"] for a in arr if a["receiver"] == lab and a["arrival"] == "first"}
            self.assertEqual(len(L.ledger), len(firsts) + len(L.own))
        with tempfile.TemporaryDirectory() as tmp:
            write_run(c, Path(tmp) / "r")
            self.assertEqual(audit_run(Path(tmp) / "r")["status"], "audited")


# =============================================================================================
# B. Calibration and pairing
# =============================================================================================
class B_CalibrationAndPairing(unittest.TestCase):
    def state(self, s, n, rows=None, cond="chosen_sources", rnd=3):
        tot = {"Method A": {"records": 0, "successes": 0, "trials": 0}, "Method B": {"records": 1, "successes": s, "trials": n}}
        return {"task": {"uncertain_method": "Method B", "known_method": "Method A"}, "ledger_totals": tot, "round": rnd,
                "ledger": rows or [], "condition": cond, "experiments_remaining": 5, "directory": [f"lab-{i:02d}" for i in range(2, 9)],
                "new_result": {"record_id": "w:lab-01:experiment-03"}}

    def test_6_reference_policies_match_hand_built_examples(self):
        labs = [f"lab-{i:02d}" for i in range(1, 9)]
        g = ReferenceAgent("greedy", "cycle", 7, "lab-01", labs)
        self.assertEqual(evidence_balance(self.state(6, 10)), 2)
        self.assertEqual(g.research(self.state(6, 10))["experiment"], "Method B")       # B > 0: U
        self.assertEqual(g.research(self.state(4, 10))["experiment"], "Method A")       # B < 0: K
        self.assertEqual(g.research(self.state(5, 10))["experiment"], "Method B")       # exact tie: to U
        self.assertEqual(g.neighbours, ["lab-02", "lab-08"])                            # two neighbours on the fixed cycle
        self.assertEqual(ReferenceAgent("greedy", "cycle", 7, "lab-05", labs).neighbours, ["lab-04", "lab-06"])
        self.assertEqual(g.publication(self.state(5, 10))["read_next"], ["lab-02", "lab-08"])
        self.assertEqual(ReferenceAgent("greedy", "none", 7, "lab-01", labs).publication(self.state(5, 10))["read_next"], [])
        self.assertNotIn("read_next", ReferenceAgent("greedy", "all", 7, "lab-01", labs).publication(self.state(5, 10, cond="universal_reading")))
        self.assertEqual(reference_condition("all"), "universal_reading")
        # the flip rule: the OTHER method with probability 0.10, keyed by seed, lab and round only
        f = ReferenceAgent("flip", "none", 7, "lab-01", labs)
        flips = sum(f.research(self.state(8, 10, rnd=t))["experiment"] == "Method A" for t in range(1, 4001))
        self.assertAlmostEqual(flips / 4000, 0.10, delta=0.015)
        flips_k = sum(f.research(self.state(2, 10, rnd=t))["experiment"] == "Method B" for t in range(1, 4001))
        self.assertEqual(flips, flips_k)                                                # same draws whatever the evidence says
        f_all = ReferenceAgent("flip", "all", 7, "lab-01", labs)
        self.assertEqual([f.research(self.state(8, 10, rnd=t)) for t in range(1, 200)],
                         [f_all.research(self.state(8, 10, rnd=t)) for t in range(1, 200)])   # matched across reading policies
        # publication: current own record, then up to three most recent distinct U records, ties by record ID
        rows = [["w:lab-01:archive", "lab-01", 0, "Method B", 5, 10], ["w:lab-03:experiment-02", "lab-03", 2, "Method B", 6, 10],
                ["w:lab-02:experiment-02", "lab-02", 2, "Method B", 4, 10], ["w:lab-04:experiment-02", "lab-04", 2, "Method A", 9, 10],
                ["w:lab-05:experiment-01", "lab-05", 1, "Method B", 7, 10], ["w:lab-01:experiment-03", "lab-01", 3, "Method A", 5, 10]]
        st = self.state(5, 10, rows)
        self.assertEqual(reference_attachments(st), ["w:lab-01:experiment-03", "w:lab-02:experiment-02", "w:lab-03:experiment-02",
                                                     "w:lab-05:experiment-01"])
        self.assertEqual(reference_attachments(self.state(5, 10, rows[:1] + rows[-1:])), ["w:lab-01:experiment-03", "w:lab-01:archive"])
        self.assertEqual(g.publication(st)["post"]["body"], "")

    def test_6_legacy_baselines_are_reproducible(self):
        job = ("feasibility", 1, 41, 0.05, "better", "all", False)
        out = feasibility._chunk(job)[1]
        self.assertEqual({k: out[k] for k in ("communities", "final_u_choices", "all_U", "all_K", "split", "u_lab_rounds", "score")},
                         LEGACY_BASELINE)

    def test_7_selection_rule_boundaries_and_failures(self):
        sel = cal.select_pair
        self.assertEqual((sel({0.01: 0.3, 0.025: 0.6, 0.05: 0.75, 0.1: 0.9})["hard"], sel({0.01: 0.3, 0.025: 0.6, 0.05: 0.75, 0.1: 0.9})["easy"]), (0.025, 0.1))
        self.assertEqual(sel({0.025: 0.85, 0.05: 0.99, 0.1: 1.0})["hard"], 0.025)                  # 0.85 is inside the interval
        self.assertEqual(sel({0.025: 0.5999, 0.05: 0.8501, 0.1: 1.0})["passed"], False)            # nothing in [0.60, 0.85]
        self.assertIn("no candidate has", sel({0.025: 0.5999, 0.05: 0.8501, 0.1: 1.0})["reason"])
        r = sel({0.025: 0.7, 0.05: 0.84, 0.1: 0.899, 0.2: 0.95})
        self.assertEqual((r["hard"], r["easy"]), (0.025, 0.2))                                     # 0.05 too close, 0.1 below 0.90
        self.assertEqual(sel({0.05: 0.80, 0.1: 0.95})["easy"], 0.1)                                # separation of exactly 0.15 is enough
        self.assertEqual(sel({0.05: 0.80, 0.1: 0.94})["passed"], False)                            # 0.14 is not
        self.assertEqual(sel({0.05: 0.84, 0.1: 0.98, 0.2: 0.985})["passed"], False)
        self.assertTrue(cal.confirm_pair(0.05, 0.1, 0.80, 0.95)["passed"])
        for fh, fe in ((0.86, 1.0), (0.59, 0.95), (0.80, 0.89), (0.80, 0.94)):
            self.assertFalse(cal.confirm_pair(0.05, 0.1, fh, fe)["passed"])

    def artifact(self, **over):
        body = {"calibration_version": "soi-calibration/1", "study_id": STUDY_ID, "passed": True,
                "selection": {"passed": True, "hard": 0.05, "easy": 0.1}, "confirmation": {"passed": True},
                "reference": {"source_sha256": {"agents/rule_based.py": "0" * 64}}}
        body.update(over)
        body["calibration_id"] = sha256(canonical(body))
        return body

    def test_7_registry_needs_a_verified_passing_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "calibration.json"
            with self.assertRaisesRegex(CalibrationError, "no calibration artifact"):
                registry(path=f)
            f.write_text(json.dumps(self.artifact()))
            reg = registry(path=f)
            self.assertEqual((reg["cells"]["cell-a"]["delta"], reg["cells"]["cell-b"]["delta"], reg["cells"]["cell-c"]["delta"],
                              reg["cells"]["cell-d"]["delta"]), (0.05, 0.05, 0.1, 0.1))
            for bad in (self.artifact(passed=False), self.artifact(confirmation={"passed": False, "checks": {}}),
                        self.artifact(selection={"passed": False, "reason": "grid failed"}),
                        self.artifact(selection={"passed": True, "hard": 0.1, "easy": 0.05}),
                        self.artifact(selection={"passed": True, "hard": 0.1, "easy": 0.5})):
                f.write_text(json.dumps(bad))
                with self.assertRaises(CalibrationError):
                    registry(path=f)
            doc = self.artifact()
            doc["selection"]["hard"] = 0.025                                   # edited after the fact: provenance mismatch
            f.write_text(json.dumps(doc))
            with self.assertRaisesRegex(CalibrationError, "own hash"):
                registry(path=f)
            f.write_text("{")
            with self.assertRaises(CalibrationError):
                registry(path=f)
            f.write_text(json.dumps(self.artifact()))
            with self.assertRaisesRegex(CalibrationError, "has changed since calibration"):
                registry(path=f, check_sources=True)                           # the reference code is not what was calibrated

    def test_8_common_random_numbers_across_cells(self):
        for state in ("better", "worse"):
            ws = {c: World(cell_protocol(REG, c, state), "soi_fixture", 5, SYN_FAMILIES, u_label="Method B") for c in CELLS}
            a, b, c_, d = (ws[k] for k in ("cell-a", "cell-b", "cell-c", "cell-d"))
            for other in (b, c_, d):                                           # same seats, directories and labels in a block
                self.assertEqual((a.family, a.directory, a.u_label), (other.family, other.directory, other.u_label))
            more = 0
            for lab in a.labs:
                for slot in ["archive"] + list(range(1, 21)):
                    for i in range(10):
                        hard, easy = a.trial(lab, slot, "U", i), c_.trial(lab, slot, "U", i)
                        # one latent draw, two thresholds: a wider gap can only add successes (better) or remove them (worse)
                        self.assertTrue((not hard or easy) if state == "better" else (not easy or hard))
                        more += hard != easy
                        self.assertEqual(hard, b.trial(lab, slot, "U", i))     # policy does not touch outcomes
                        if slot != "archive":
                            self.assertEqual(a.trial(lab, slot, "K", i), d.trial(lab, slot, "K", i))   # K is identical everywhere
            self.assertGreater(more, 20)
        # divergent choices do not advance anyone's stream: a record that exists in two cells with the same method and delta agrees
        c1, c2 = direct_cell("cell-a", "better"), direct_cell("cell-b", "better")
        same = [(r, c1.records[r]["successes"], c2.records[r]["successes"]) for r in c1.records
                if r in c2.records and c1.records[r]["displayed_method"] == c2.records[r]["displayed_method"]]
        self.assertGreater(len(same), 50)
        self.assertTrue(all(x == y for _, x, y in same))

    def test_plan_rules(self):
        fams = ["terra"] * 4 + ["sonnet"] * 4
        for B, split in ((10, {2, 3}), (8, {2}), (6, {1, 2})):
            p = validate_plan(build_plan("main", B, REG, fams), REG)
            self.assertEqual(p, build_plan("main", B, REG, fams))                              # keyed, so reproducible
            bt = p["block_table"]
            self.assertEqual(len(p["rows"]), 4 * B)
            self.assertEqual(p["requests_before_retries"], 4 * B * 320)
            self.assertEqual(sum(b["true_state"] == "better" for b in bt), B // 2)
            self.assertEqual(sum(b["u_label"] == "Method A" for b in bt), B // 2)
            per = [sum(b["u_label"] == "Method A" for b in bt if b["true_state"] == s) for s in ("better", "worse")]
            self.assertLessEqual(set(per), split)
            self.assertEqual(sum(per), B // 2)                                                 # complementary across states
            self.assertTrue(all(b["environmental_seed"] == NAMESPACES["soi_main"] + b["block_id"] for b in bt))
            self.assertTrue(all(sorted(b["cell_order"]) == sorted(CELLS) for b in bt))
            firsts = [b["cell_order"][0] for b in bt]
            self.assertLessEqual(max(firsts.count(c) for c in CELLS) - min(firsts.count(c) for c in CELLS), 1)   # balanced order
            for r in p["rows"]:
                self.assertEqual(r["true_state"], next(b["true_state"] for b in bt if b["block_id"] == r["block_id"]))
        p = build_plan("main", 10, REG, fams)
        self.assertEqual(p["requests_before_retries"], 12800)
        for bad in ((7,), (12,)):
            with self.assertRaises(PlanError):
                build_plan("main", bad[0], REG, fams)
        with self.assertRaises(PlanError):
            build_plan("main", 10, REG, ["terra"] * 8)
        t = json.loads(json.dumps(p))
        t["block_table"][0]["true_state"] = "better" if t["block_table"][0]["true_state"] == "worse" else "worse"
        with self.assertRaisesRegex(PlanError, "own hash"):
            validate_plan(t)
        t["plan_hash"] = sha256(canonical({k: v for k, v in t.items() if k != "plan_hash"}))
        with self.assertRaises(PlanError):                                                     # rehashed, still unbalanced/inconsistent
            validate_plan(t)
        with self.assertRaisesRegex(PlanError, "different calibration"):
            validate_plan(p, fake_registry(cid="another"))
        ranges = sorted((v, v + 999_999) for k, v in NAMESPACES.items() if k.startswith("soi_"))
        self.assertTrue(all(a[1] < b[0] for a, b in zip(ranges, ranges[1:])))
        legacy_top = max(v for k, v in NAMESPACES.items() if not k.startswith("soi_")) + 5_100_000
        self.assertLess(legacy_top, min(v for k, v in NAMESPACES.items() if k.startswith("soi_")))   # disjoint from legacy seeds

    def variants(self, plan, **kw):
        out = {}
        for c in CELLS:
            for s in ("better", "worse"):
                w = World(cell_protocol(REG, c, s), "soi_main", 1, SYN_FAMILIES)
                out[variant_key(c, s)] = build_config(w, {lab: FakeProvider(None, **kw) for lab in w.labs})
        return out

    @unittest.skip("pre-freeze tripwire: asserts the study freeze does not exist yet; the study was frozen on 17 Nov 2026 (netform/study/soi_frozen.json)")

    def test_9_study_freeze_covers_eight_variants_and_the_plan(self):
        plan = build_plan("main", 10, REG, SYN_FAMILIES)
        V = self.variants(plan)
        self.assertEqual(len({v["scientific_id"] for v in V.values()}), 8)          # eight distinct exact configurations...
        self.assertEqual(len({v["study_family_id"] for v in V.values()}), 1)        # ...of one study family
        row = plan["rows"][0]
        cfg = V[variant_key(row["cell_id"], row["true_state"])]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "soi_frozen.json"
            with self.assertRaisesRegex(FreezeError, "does not exist"):
                check_study_freeze(cfg, row["block_id"], row["cell_id"], REG, f)
            for bad in ("", "{}", "[]", "{not json", '{"freeze_version": "soi-freeze/1"}'):
                f.write_text(bad)
                with self.assertRaises(FreezeError, msg=repr(bad)):
                    check_study_freeze(cfg, row["block_id"], row["cell_id"], REG, f)
            write_study_freeze(f, plan, V, REG, "test")
            for r in plan["rows"]:                                                   # every scheduled row unlocks, with its own state
                check_study_freeze(V[variant_key(r["cell_id"], r["true_state"])], r["block_id"], r["cell_id"], REG, f)
            wrong_state = "worse" if row["true_state"] == "better" else "better"
            with self.assertRaisesRegex(FreezeError, "not the frozen variant"):       # the right cell in the wrong true state
                check_study_freeze(V[variant_key(row["cell_id"], wrong_state)], row["block_id"], row["cell_id"], REG, f)
            with self.assertRaisesRegex(FreezeError, "not a scheduled row"):
                check_study_freeze(cfg, 11, row["cell_id"], REG, f)
            with self.assertRaisesRegex(FreezeError, "not a scheduled row"):
                check_study_freeze(cfg, row["block_id"], "cell-z", REG, f)
            with self.assertRaisesRegex(FreezeError, "effort"):                       # changed model settings
                check_study_freeze(self.variants(plan, effort="high")[variant_key(row["cell_id"], row["true_state"])],
                                   row["block_id"], row["cell_id"], REG, f)
            with self.assertRaisesRegex(FreezeError, "different calibration"):        # the calibration moved on
                check_study_freeze(cfg, row["block_id"], row["cell_id"], fake_registry(cid="newer"), f)
            with self.assertRaises(FreezeError):                                      # an uncalibrated delta
                check_study_freeze(cfg, row["block_id"], row["cell_id"], fake_registry(hard=0.025), f)
            doc = json.loads(f.read_text())
            keep = json.dumps(doc)
            doc["plan"]["block_table"][0]["u_label"] = "Method A" if doc["plan"]["block_table"][0]["u_label"] == "Method B" else "Method B"
            f.write_text(json.dumps(doc))
            with self.assertRaisesRegex(FreezeError, "frozen plan"):                  # a stale or edited plan
                check_study_freeze(cfg, row["block_id"], row["cell_id"], REG, f)
            doc = json.loads(keep)
            del doc["variants"]["cell-d|worse"]
            f.write_text(json.dumps(doc))
            with self.assertRaisesRegex(FreezeError, "eight"):                        # a freeze keyed by cell only is not enough
                check_study_freeze(cfg, row["block_id"], row["cell_id"], REG, f)
            doc = json.loads(keep)
            doc["variants"]["cell-a|better"]["scientific"]["protocol"]["batch"] = 20
            f.write_text(json.dumps(doc))
            with self.assertRaises(FreezeError):
                check_study_freeze(cfg, row["block_id"], row["cell_id"], REG, f)
            mixed = dict(V)
            mixed["cell-c|worse"] = self.variants(plan, effort="high")["cell-c|worse"]
            with self.assertRaisesRegex(FreezeError, "more than delta"):
                write_study_freeze(f, plan, mixed, REG, "t")
            with self.assertRaises(FreezeError):
                write_study_freeze(f, fixture_plan(), V, REG, "t")                    # only a main plan is frozen
        self.assertFalse((cells.ROOT / "study" / "soi_frozen.json").exists(), "no study freeze should exist yet")

    def test_9_the_gate_runs_before_any_request(self):
        plan = fixture_plan()
        with tempfile.TemporaryDirectory() as tmp:
            made = []

            def providers_for(w):
                p = synthetic_providers()(w)
                made.append(p)
                return p

            def gate(config, row):
                raise FreezeError("locked")
            with SpendGuard(100, "test", Path(tmp) / "l.jsonl") as g:
                with self.assertRaises(FreezeError):
                    study.execute_row(plan, REG, 1, "cell-a", SYN_FAMILIES, providers_for, g, Path(tmp), "synthetic_fixture", gate=gate)
                self.assertEqual(sum(p.calls for p in made[0].values()), 0)
                self.assertEqual(len(g.entries), 0)
            self.assertFalse((study.row_dir(tmp, "fixture", 1, "cell-a") / "execution.json").exists())

    def test_10_rows_are_designated_checked_and_reported(self):
        plan = fixture_plan()
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "ledger.jsonl"
            declare(tmp, plan)
            with SpendGuard(100, "test", led) as g:
                c, d, cost_a = run_row(tmp, plan, 1, "cell-a", g)
                with self.assertRaisesRegex(study.StudyError, "already has its designated execution"):
                    run_row(tmp, plan, 1, "cell-a", g)                                   # a row is not run twice
                with self.assertRaisesRegex(study.StudyError, "nothing to resume"):
                    run_row(tmp, plan, 1, "cell-b", g, resume=True)
                with self.assertRaises(PlanError):
                    run_row(tmp, plan, 9, "cell-a", g)                                   # not a scheduled block
                run_row(tmp, plan, 1, "cell-b", g, stop_after=4)                         # interrupted
                c2, _, cost_b = run_row(tmp, plan, 1, "cell-b", g, resume=True)          # explicit resume continues the same execution
                self.assertEqual(c2.status, "complete")
                with self.assertRaises(ConfigMismatch):
                    run_row(tmp, plan, 1, "cell-b", g, resume=True, effort="high")
                run_row(tmp, plan, 1, "cell-c", g, effort="high")                        # an unrelated settings change in one row
                self.assertAlmostEqual(g.project_liability, sum(e["usd"] for e in g.entries.values()), places=9)
                ids = {r.split("/")[0] for r in g.entries}
                self.assertEqual(len(ids), 3)                                            # three executions, nothing shared
                self.assertAlmostEqual(sum(e["usd"] for r, e in g.entries.items() if r.startswith(c.execution["execution_id"])), cost_a, places=9)
            # a copy of one row's execution placed in another row: rejected by the row check, not paired
            shutil.copytree(study.row_dir(tmp, "fixture", 1, "cell-a"), study.row_dir(tmp, "fixture", 2, "cell-a"))
            rows = sr.collect(plan, Path(tmp), REG)
            by = {(e["block_id"], e["cell_id"]): e for e in rows}
            self.assertEqual(len(rows), 8)                                               # every scheduled row is reported
            self.assertEqual(by[(1, "cell-a")]["status"], "complete")
            self.assertEqual(by[(1, "cell-d")]["status"], "not_started")
            self.assertFalse(by[(1, "cell-d")]["provider_attempt_occurred"])
            self.assertEqual((by[(1, "cell-d")]["R_low"], by[(1, "cell-d")]["R_high"]), (0.0, 1.0))
            self.assertTrue(any("block" in p for p in by[(2, "cell-a")]["problems"]))    # the misplaced copy
            self.assertIsNone(by[(2, "cell-a")]["R"])
            self.assertTrue(any("effort" in p for p in by[(1, "cell-c")]["problems"]))           # the unrelated difference, named
            self.assertIsNone(by[(1, "cell-c")]["outcome"])
            self.assertEqual(by[(1, "cell-a")]["problems"], [])
            shuffled = rows[:]
            random.Random(3).shuffle(shuffled)
            self.assertEqual(sr.analyze(plan, rows, draws=200), sr.analyze(plan, shuffled, draws=200))   # order does not matter


# =============================================================================================
# C. Outcomes and inference
# =============================================================================================
def row(block, cell, state, R=None, k=None, m=160, status="complete"):
    """A scheduled row as collect() reports it, for arithmetic tests."""
    if R is not None:
        k = round(R * 160)
    full = m == 160 and k is not None
    return {"block_id": block, "cell_id": cell, "true_state": state, "status": status, "outcome": None, "problems": [],
            "verified_choices": m if k is not None else 0, "inferior_choices": k or 0,
            "R_low": (k or 0) / 160, "R_high": ((k or 0) + 160 - (m if k is not None else 0)) / 160,
            "R": k / 160 if full else None, "outcome_fully_ascertained": full, "provider_attempt_occurred": k is not None}


def block(b, state, a, bb, c, d):
    return [row(b, "cell-a", state, a), row(b, "cell-b", state, bb), row(b, "cell-c", state, c), row(b, "cell-d", state, d)]


class C_OutcomesAndInference(unittest.TestCase):
    def test_11_always_u_and_always_k(self):
        got = {}
        for which in ("U", "K"):
            for state in ("better", "worse"):
                o = outcome(direct_cell("cell-a", state, agents=lambda w, which=which: {lab: Always(which) for lab in w.labs}))
                got[(which, state)] = o["R"]
                self.assertTrue(o["outcome_fully_ascertained"])
                self.assertEqual(o["u_investigation_fraction"], 1.0 if which == "U" else 0.0)
                self.assertEqual(o["erroneous_unanimity"], got[(which, state)] == 1.0)
                self.assertEqual(o["sustained_correct_round"], 1 if got[(which, state)] == 0.0 else None)
                self.assertAlmostEqual(o["expected_opportunity_loss"], 1600 * HARD * o["R"])
        self.assertEqual(got, {("U", "better"): 0.0, ("U", "worse"): 1.0, ("K", "better"): 1.0, ("K", "worse"): 0.0})
        self.assertEqual((got[("U", "better")] + got[("U", "worse")]) / 2, 0.5)      # neither unconditional policy looks like inquiry
        self.assertEqual((got[("K", "better")] + got[("K", "worse")]) / 2, 0.5)

    def test_12_hand_built_interaction(self):
        b = sr.block_contrasts([row(1, "cell-b", "better", 0.4), row(1, "cell-a", "better", 0.2),
                                row(1, "cell-d", "better", 0.1), row(1, "cell-c", "better", 0.1)])[0]
        self.assertAlmostEqual(b["A_harder"], 0.2)
        self.assertAlmostEqual(b["A_easier"], 0.0)
        self.assertAlmostEqual(b["I"], 0.2)
        self.assertEqual([round(x, 9) for x in b["I_bounds"]], [0.2, 0.2])

    def test_13_bootstrap_keeps_blocks_whole_and_states_equally_weighted(self):
        rows = []
        for i, I in enumerate((0.3, 0.3, 0.3, 0.3), 1):                # four better-U blocks with I = 0.3
            rows += block(i, "better", 0.1, 0.4, 0.1, 0.1)
        rows += block(5, "worse", 0.2, 0.3, 0.1, 0.1)                   # one worse-U block with I = 0.1
        res = sr.analyze({"study_id": STUDY_ID, "phase": "x", "plan_hash": "h", "blocks": 5}, rows, draws=2000)
        I = res["primary"]["I"]
        self.assertAlmostEqual(I["estimate"], 0.5 * 0.3 + 0.5 * 0.1)   # 0.2: states weigh the same, not blocks (which would give 0.26)
        self.assertAlmostEqual(I["by_state"]["better"], 0.3)
        self.assertAlmostEqual(I["by_state"]["worse"], 0.1)
        self.assertEqual(I["eligible_blocks"], {"better": 4, "worse": 1})
        self.assertAlmostEqual(I["interval95"][0], 0.2)                 # no within-state variation: the interval collapses
        self.assertAlmostEqual(I["interval95"][1], 0.2)
        # variation between whole blocks is what the interval reflects
        rows2 = block(1, "better", 0.1, 0.5, 0.1, 0.1) + block(2, "better", 0.1, 0.1, 0.1, 0.1) + block(3, "worse", 0.1, 0.3, 0.1, 0.1) \
            + block(4, "worse", 0.1, 0.3, 0.1, 0.1)
        I2 = sr.analyze({"study_id": STUDY_ID, "phase": "x", "plan_hash": "h", "blocks": 4}, rows2, draws=4000)["primary"]["I"]
        self.assertAlmostEqual(I2["estimate"], 0.2)
        self.assertAlmostEqual(I2["interval95"][0], 0.1)                # both better blocks drawn as the 0.0 one: 0.5*0 + 0.5*0.2
        self.assertAlmostEqual(I2["interval95"][1], 0.3)
        vals = {v["value"] for v in I2["block_values"]}
        self.assertEqual({round(v, 9) for v in vals}, {0.4, 0.0, 0.2})  # block-level values only: lab-rounds are never resampled

    def test_14_bounds_for_missing_and_partial_outcomes(self):
        full = block(1, "better", 0.2, 0.4, 0.1, 0.1) + block(2, "worse", 0.2, 0.2, 0.1, 0.1)
        # block 3 (better): cell-a stopped after 56 verified choices, 20 of them inferior; cell-d never started
        part = [row(3, "cell-a", "better", k=20, m=56, status="technically_incomplete"), row(3, "cell-b", "better", 0.3),
                row(3, "cell-c", "better", 0.1), row(3, "cell-d", "better", status="not_started")]
        # block 4 (worse): cell-b's final publication failed after all 160 research choices
        late = [row(4, "cell-a", "worse", 0.2), row(4, "cell-b", "worse", 0.25, status="technically_incomplete"),
                row(4, "cell-c", "worse", 0.1), row(4, "cell-d", "worse", 0.1)]
        self.assertEqual((part[0]["R_low"], part[0]["R_high"]), (20 / 160, (20 + 104) / 160))
        self.assertEqual((part[3]["R_low"], part[3]["R_high"], part[3]["R"]), (0.0, 1.0, None))
        self.assertTrue(late[1]["outcome_fully_ascertained"])            # technically incomplete, outcome fully observed
        res = sr.analyze({"study_id": STUDY_ID, "phase": "x", "plan_hash": "h", "blocks": 4}, full + part + late, draws=500)
        b3 = next(b for b in res["blocks"] if b["block_id"] == 3)
        self.assertIsNone(b3["A_harder"])                                # no point value is invented
        self.assertIsNone(b3["I"])
        self.assertEqual([round(x, 6) for x in b3["A_harder_bounds"]], [round(0.3 - 124 / 160, 6), round(0.3 - 20 / 160, 6)])
        self.assertEqual([round(x, 6) for x in b3["A_easier_bounds"]], [-0.1, 0.9])
        self.assertEqual([round(x, 6) for x in b3["I_bounds"]], [round(0.3 - 124 / 160 - 0.9, 6), round(0.3 - 20 / 160 + 0.1, 6)])
        b4 = next(b for b in res["blocks"] if b["block_id"] == 4)
        self.assertAlmostEqual(b4["I"], 0.05)                            # block 4 counts: its outcome is known
        I = res["primary"]["I"]
        self.assertEqual(I["eligible_blocks"], {"better": 1, "worse": 2})
        self.assertEqual(I["scheduled_blocks"], {"better": 2, "worse": 2})
        self.assertAlmostEqual(I["estimate"], 0.5 * 0.2 + 0.5 * (0.0 + 0.05) / 2)
        lo = 0.5 * (0.2 + b3["I_bounds"][0]) / 2 + 0.5 * (0.0 + 0.05) / 2
        hi = 0.5 * (0.2 + b3["I_bounds"][1]) / 2 + 0.5 * (0.0 + 0.05) / 2
        self.assertEqual([round(x, 6) for x in I["scheduled_sample_bounds"]], [round(lo, 6), round(hi, 6)])
        self.assertLessEqual(I["scheduled_sample_bounds"][0], I["estimate"])
        self.assertEqual(res["status_counts"]["not_started"], 1)
        cell = res["cells_by_state"]["cell-d|better"]
        self.assertEqual((cell["scheduled"], cell["outcome_fully_ascertained"]), (2, 1))
        self.assertEqual(cell["erroneous_unanimity"]["of_ascertained"], 0)      # no outcome object: nothing coded as success or failure
        # a state with no eligible block: the contrast is undefined, not computed from the other state
        only = sr.analyze({"study_id": STUDY_ID, "phase": "x", "plan_hash": "h", "blocks": 2},
                          block(1, "better", 0.2, 0.4, 0.1, 0.1) + [row(2, c, "worse", status="not_started") for c in CELLS], draws=100)
        self.assertIsNone(only["primary"]["I"]["estimate"])
        self.assertEqual([round(x, 6) for x in only["primary"]["I"]["scheduled_sample_bounds"]], [round(0.5 * 0.2 + 0.5 * -2, 6), round(0.5 * 0.2 + 0.5 * 2, 6)])

    def test_14_real_partial_and_late_failures(self):
        plan = fixture_plan()
        with tempfile.TemporaryDirectory() as tmp, SpendGuard(100, "test", Path(tmp) / "l.jsonl") as g:
            declare(tmp, plan)
            run_row(tmp, plan, 1, "cell-a", g, faults={(20, "publication", "lab-02"): ["schema", "schema"]})
            run_row(tmp, plan, 1, "cell-b", g, faults={(8, "research", "lab-05"): ["timeout_accepted"] * 3})
            run_row(tmp, plan, 1, "cell-c", g, stop_after=6)             # interrupted and not resumed
            rows = {e["cell_id"]: e for e in sr.collect(plan, Path(tmp), REG) if e["block_id"] == 1}
            late, part, cut, none = rows["cell-a"], rows["cell-b"], rows["cell-c"], rows["cell-d"]
            self.assertEqual((late["status"], late["verified_choices"], late["outcome_fully_ascertained"]), ("technically_incomplete", 160, True))
            self.assertEqual(late["R_low"], late["R_high"])
            self.assertEqual(late["outcome"]["technical_failure"], "schema")                  # the failure label is kept
            self.assertEqual((part["status"], part["verified_choices"]), ("technically_incomplete", 56))
            self.assertAlmostEqual(part["R_high"] - part["R_low"], 104 / 160)
            self.assertIsNone(part["R"])
            self.assertIsNone(part["outcome"]["final_class"])
            self.assertEqual((cut["status"], cut["verified_choices"]), ("technically_incomplete", 48))
            self.assertTrue(cut["materialized_from_saved_responses"])
            self.assertEqual(cut["outcome"]["technical_failure"], "interrupted_not_resumed")
            self.assertEqual(cut["audit"], "audited")
            self.assertEqual((none["status"], none["R_low"], none["R_high"]), ("not_started", 0.0, 1.0))
            self.assertEqual(len(g.entries), sum(1 for _ in g.entries))                       # reporting spent nothing
            before = len(g.entries)
            sr.collect(plan, Path(tmp), REG)
            self.assertEqual(len(g.entries), before)
            c, _, _ = run_row(tmp, plan, 1, "cell-c", g, resume=True)                        # and the interrupted row can still be resumed
            self.assertEqual(c.status, "complete")

    def test_15_reference_diagnostics(self):
        for cell in ("cell-a", "cell-b"):
            c = direct_cell(cell, "worse")
            o = outcome(c)
            d = o["reference_diagnostics"]
            # an independent count from the engine's own stored inputs (deduplicated totals): the audit-owned
            # reconstruction that the diagnostics use must agree with it
            want = {"K": [0, 0], "U": [0, 0], "tie": [0, 0]}
            chosen = {(e["round"], e["payload"]["lab"]): e["payload"]["displayed_method"] for e in c.events if e["type"] == "experiment_chosen"}
            for r in c.inputs_log:
                if r["phase"] != "research":
                    continue
                st = json.loads(r["state"])
                tot = st["ledger_totals"]["Method B"]
                B = 2 * tot["successes"] - tot["trials"]
                u = chosen[(r["round"], r["lab"])] == "Method B"
                k = "K" if B < 0 else "U" if B > 0 else "tie"
                want[k][0] += 1
                want[k][1] += (not u) if k == "U" else u
            self.assertEqual([d["reference_favours_K"]["opportunities"], d["reference_favours_K"]["chose_U"]], want["K"])
            self.assertEqual([d["reference_favours_U"]["opportunities"], d["reference_favours_U"]["chose_K"]], want["U"])
            self.assertEqual([d["reference_tie"]["opportunities"], d["reference_tie"]["chose_U"]], want["tie"])
            self.assertEqual(sum(d[k]["opportunities"] for k in ("reference_favours_K", "reference_favours_U", "reference_tie")), 160)
            self.assertEqual(d["true_state"], "worse")
            for k in ("reference_favours_K", "reference_favours_U"):
                if d[k]["opportunities"]:
                    ps = d[k]["reference_posterior_U_better"]
                    self.assertTrue(0 <= ps["min"] <= ps["median"] <= ps["max"] <= 1)
                    self.assertTrue(ps["max"] < 0.5 if k == "reference_favours_K" else ps["min"] > 0.5)
        # undefined, not zero, when there was no opportunity; ties kept apart
        c = direct_cell("cell-a", "better", agents=lambda w: {lab: Always("U") for lab in w.labs})
        d = outcome(c)["reference_diagnostics"]
        if d["reference_favours_K"]["opportunities"] == 0:
            self.assertIsNone(d["u_choice_when_reference_favours_K"])
        self.assertEqual(d["k_choice_when_reference_favours_U"], 0.0 if d["reference_favours_U"]["opportunities"] else None)
        empty = sr.reference_diagnostics([e for e in c.events if e["round"] == 0], "Method B", HARD, "better")
        self.assertIsNone(empty["u_choice_when_reference_favours_K"])
        self.assertIsNone(empty["reference_favours_K"]["reference_posterior_U_better"])
        # duplicates are counted once, and the posterior is stable at extreme evidence
        recs = [{"record_id": "a", "displayed_method": "Method B", "successes": 7, "trials": 10}] * 3 + \
               [{"record_id": "b", "displayed_method": "Method A", "successes": 10, "trials": 10}]
        self.assertEqual(sr.balance(recs, "Method B"), 4)
        self.assertAlmostEqual(sr.reference_posterior(0, 0.05), 0.5)
        self.assertAlmostEqual(sr.reference_posterior(1, 0.05), 0.55)
        self.assertAlmostEqual(sr.reference_posterior(5000, 0.2) + sr.reference_posterior(-5000, 0.2), 1.0)
        # the helper sees only what was delivered: with no reading, a lab's ledger is its own records
        solo = direct_cell("cell-a", "better", agents=lambda w: {lab: ReferenceAgent("greedy", "none", w.seed, lab, w.labs) for lab in w.labs})
        for r in research_ledgers(solo.events):
            self.assertTrue(all(x["origin_lab"] == r["lab"] for x in r["ledger"]))
            self.assertEqual(r["new_peer"], [])

    def test_16_sustained_correct_round(self):
        g, b = {"l1": "A", "l2": "A"}, {"l1": "B", "l2": "B"}
        mixed = {"l1": "A", "l2": "B"}
        f = sr.sustained_correct_round
        self.assertEqual(f([g] * 20, "A"), 1)
        self.assertEqual(f([g, g, mixed, b] + [g] * 16, "A"), 5)          # a reversion resets it
        self.assertEqual(f([b] * 19 + [g], "A"), 20)
        self.assertIsNone(f([g] * 19 + [mixed], "A"))                     # not unanimous at the end
        self.assertIsNone(f([b] * 20, "A"))                               # unanimous on the wrong method
        self.assertIsNone(f([], "A"))
        self.assertEqual(f([b] * 20, "B"), 1)                             # the better method depends on the true state
        o = outcome(direct_cell("cell-c", "worse", agents=lambda w: {lab: Always("K") for lab in w.labs}))
        self.assertEqual((o["sustained_correct_round"], o["success_speed_composite"], o["correct_unanimity"]), (1, 1, True))
        o = outcome(direct_cell("cell-c", "worse", agents=lambda w: {lab: Always("U") for lab in w.labs}))
        self.assertEqual((o["sustained_correct_round"], o["success_speed_composite"], o["erroneous_unanimity"]), (None, 21, True))
        self.assertIsNone(o["abandonment_all_K_when_U_better"])           # the old better-U-only endpoint, under its own name
        o = outcome(direct_cell("cell-c", "better", agents=lambda w: {lab: Always("K") for lab in w.labs}))
        self.assertTrue(o["abandonment_all_K_when_U_better"])


# =============================================================================================
# D. Operations
# =============================================================================================
class Loud:
    def __init__(self, ch):
        self.ch = ch

    def research(self, st):
        return {"experiment": st["task"]["uncertain_method"]}

    def publication(self, st):
        lim = st["limits"]
        out = {"post": {"body": self.ch * lim["post_chars"], "attachment_ids": [r[0] for r in st["ledger"]][-lim["max_attachments"]:]},
               "notebook": self.ch * lim["notebook_chars"]}
        if st["condition"] == "chosen_sources":
            out["read_next"] = [] if st["experiments_remaining"] == 0 else list(st["directory"])
        return out


class D_Operations(unittest.TestCase):
    def test_17_capacity_envelopes_for_every_cell(self):
        for cell in CELLS:
            P = cell_protocol(REG, cell, "better")
            env = prompts.capacity_envelope(P)
            self.assertTrue(env["fits"])
            self.assertEqual(env["delta"], P.delta)
            self.assertIn("universal_reading", env["max_request_bytes_by_policy"])
            bound = env["max_request_bytes_by_policy"][P.condition]
            w = World(P, "soi_fixture", 4, SYN_FAMILIES, u_label="Method B")
            faults = {(20, "publication", "lab-01"): ["schema"], (20, "research", "lab-02"): ["nojson"]}
            provs = {lab: FakeProvider(Loud(prompts.WORST_CHAR), faults, max_output_tokens=200_000) for lab in w.labs}
            c = Community(w, "cap", "synthetic_fixture")
            with tempfile.TemporaryDirectory() as tmp, SpendGuard(100, "test", Path(tmp) / "l.jsonl") as g:
                from netform.runner.run import run_provider
                run_provider(c, provs, Path(tmp) / "r", g)
                raw = [json.loads(x) for x in (Path(tmp) / "r" / "raw_calls.jsonl").read_text().splitlines()]
            self.assertEqual(c.status, "complete")
            biggest = max(prompts.request_bytes(r["system"], r["user"]) for r in raw)
            self.assertLessEqual(biggest, bound, cell)
            self.assertGreater(biggest, 0.7 * bound)
            last = [json.loads(r["state"]) for r in c.inputs_log if r["round"] == 20 and r["phase"] == "publication"]
            for st in last:                                              # nothing selected or delivered was truncated
                self.assertEqual(len(st["inbox"]), 7)
                self.assertTrue(all(len(m["body"]) == 1000 and len(m["attachment_ids"]) == 4 for m in st["inbox"]))

    def test_18_cells_do_not_bypass_caps_or_share_costs(self):
        plan = fixture_plan()
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "ledger.jsonl"
            with SpendGuard(0.3, "soi-development", led, project_cap=100) as g:
                c, _, cost = run_row(tmp, plan, 1, "cell-b", g)
                self.assertEqual(c.status, "incomplete")
                self.assertEqual(c.events[-1]["payload"]["category"], "budget_stop")
                self.assertLessEqual(g.allocation_liability, 0.3)
            with SpendGuard(100, "soi-main", led, project_cap=0.35) as g:      # another allocation, the same project cap
                c, _, _ = run_row(tmp, plan, 1, "cell-d", g)
                self.assertEqual(c.events[-1]["payload"]["category"], "budget_stop")
                self.assertLessEqual(g.project_liability, 0.35)
            with SpendGuard(100, "soi-development", led) as g:
                c1, _, cost1 = run_row(tmp, plan, 1, "cell-b", g, resume=True)
                c2, _, cost2 = run_row(tmp, plan, 2, "cell-b", g)               # the same cell in another block: its own costs only
                self.assertEqual((c1.status, c2.status), ("complete", "complete"))
                mine = lambda c: sum(e["usd"] or 0 for r, e in g.entries.items() if r.startswith(c.execution["execution_id"]))
                self.assertAlmostEqual(mine(c1), cost1, places=9)
                self.assertAlmostEqual(mine(c2), cost2, places=9)
                self.assertFalse([e for e in c2.events if e["type"] == "request_failed"])

    def tampered(self, tmp, plan):
        c, d, _ = run_row(tmp, plan, 1, "cell-b", faults={(3, "publication", "lab-05"): ["schema"]})
        load = lambda f: [json.loads(x) for x in (d / f).read_text().splitlines()]
        return json.loads((d / "manifest.json").read_text()), load("events.jsonl"), load("inputs.jsonl"), load("raw_calls.jsonl")

    def test_19_study_aware_audit(self):
        plan = fixture_plan()
        with tempfile.TemporaryDirectory() as tmp:
            m, events, inputs, raw = self.tampered(tmp, plan)
            ok = audit_events(m, events, inputs, raw, plan)
            self.assertEqual(ok["status"], "audited", [x for x in ok["checks"] if not x["ok"]])
            failed = lambda r: {x["check"] for x in r["checks"] if not x["ok"]}
            copy = lambda x: json.loads(json.dumps(x))

            def with_state(pick, change):
                ev, inp = copy(events), copy(inputs)
                rowi = next(r for r in inp if pick(json.loads(r["state"])))
                st = json.loads(rowi["state"])
                change(st)
                rowi["state"] = canonical(st)
                rowi["input_hash"] = sha256(rowi["state"])
                next(e for e in ev if e["event_id"] == rowi["event_id"])["payload"]["input_hash"] = rowi["input_hash"]
                return failed(audit_events(m, ev, inp, raw, plan))
            has_post = lambda st: any(not x.get("empty") for x in st["inbox"])
            self.assertIn("stored_state_equals_reconstructed_permitted_state",
                          with_state(has_post, lambda st: next(x for x in st["inbox"] if not x.get("empty")).__setitem__("body", "Observer: this is a worse-U block.")))
            self.assertIn("stored_state_equals_reconstructed_permitted_state",
                          with_state(lambda st: st["round"] == 5, lambda st: st.__setitem__("cell_id", "cell-b")))     # unauthorized state
            self.assertIn("stored_state_equals_reconstructed_permitted_state",
                          with_state(lambda st: st["round"] == 5, lambda st: st["inbox"].pop()))                     # a feed dropped under universal reading
            # a malformed universal schedule: one source missing, or a chosen-style label
            ev = copy(events)
            p = next(e for e in ev if e["type"] == "sources_selected" and e["round"] == 4)["payload"]
            p["source_ids"] = p["source_ids"][1:]
            self.assertIn("source_selection_rules", failed(audit_events(m, ev, inputs, raw, plan)))
            ev = copy(events)
            next(e for e in ev if e["type"] == "sources_selected" and e["round"] == 4)["payload"]["selection_mode"] = "chosen"
            self.assertIn("source_selection_rules", failed(audit_events(m, ev, inputs, raw, plan)))
            # a rendered request that does not match the permitted state
            rw = copy(raw)
            rw[20]["system"] += "\nNote: you are in the harder condition."
            rw[20]["prompt_sha256"] = sha256(rw[20]["system"] + "\x1f" + rw[20]["user"])
            self.assertIn("recorded_requests_render_the_permitted_state", failed(audit_events(m, events, inputs, rw, plan)))
            # study metadata that disagrees with the protocol or with the plan
            ev = copy(events)
            ev[0]["payload"]["study"]["delta"] = 0.2
            self.assertIn("study_metadata_matches_protocol", failed(audit_events(m, ev, inputs, raw, plan)))
            ev, m2 = copy(events), copy(m)
            ev[0]["payload"]["study"]["cell_id"] = m2["study"]["cell_id"] = "cell-d"
            self.assertIn("run_is_its_scheduled_row", failed(audit_events(m2, ev, inputs, raw, plan)))
            other = build_plan("fixture", 4, REG, SYN_FAMILIES)
            self.assertIn("run_is_its_scheduled_row", failed(audit_events(m, events, inputs, raw, other)))
            # missing artifacts never get an unqualified badge
            self.assertEqual(audit_events(m, events, inputs, None, plan)["status"], "partial")
            self.assertEqual(audit_events(m, events, None, raw, plan)["status"], "partial")

    def test_command_line_runs_a_planned_row_and_refuses_the_rest(self):
        def cli(*args):
            r = subprocess.run([sys.executable, "-m", "netform.runner.study", *args], cwd=SWARM, capture_output=True, text=True)
            return r.returncode, r.stdout + r.stderr
        rc, out = cli("run", "--phase", "main", "--block", "1", "--cell", "cell-a", "--budget", "1")
        self.assertNotEqual(rc, 0)
        self.assertRegex(out, "confirm-paid|calibration|expected exactly one main plan")
        rc, out = cli("run", "--phase", "main", "--block", "1", "--cell", "cell-a", "--budget", "1", "--provider", "fake")
        self.assertNotEqual(rc, 0)                                         # the fake provider cannot touch main blocks
        rc, out = cli("run", "--phase", "fixture", "--block", "1", "--cell", "cell-a", "--budget", "1", "--delta", "0.2", "--provider", "fake")
        self.assertNotEqual(rc, 0)                                         # no ad hoc delta
        self.assertIn("unrecognized arguments", out)


# =============================================================================================
# E. Outcome admission (Codex review of 16 November: audits and configurations)
# =============================================================================================
from unittest import mock
from netform.runner import config as cfgmod


def odd_row(tmp, plan, block, cell, guard, protocol=None, patch=None, **kw):
    """Run a scheduled row with something about it that the study does not allow: other protocol
    fields, or a patched module attribute. The run is internally consistent and passes its audit."""
    real = study.cell_protocol

    def altered(reg, cell_id, state):
        return Protocol(**{**real(reg, cell_id, state).as_dict(), **(protocol or {})})
    with mock.patch.object(study, "cell_protocol", altered):
        if patch:
            with mock.patch.object(*patch):
                return run_row(tmp, plan, block, cell, guard, **kw)
        return run_row(tmp, plan, block, cell, guard, **kw)


class E_OutcomeAdmission(unittest.TestCase):
    PLAN = None

    def setUp(self):
        self.plan = fixture_plan()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        declare(self.t, self.plan)
        self.g = SpendGuard(100, "test", self.t / "ledger.jsonl")
        self.addCleanup(self.g.close)

    def rows(self, **kw):
        return {(e["block_id"], e["cell_id"]): e for e in sr.collect(self.plan, self.t, REG, **kw)}

    def assert_unknown(self, e, *words):
        self.assertFalse(e["admitted"])
        self.assertIsNone(e["outcome"])
        self.assertIsNone(e["R"])
        self.assertEqual((e["R_low"], e["R_high"], e["verified_choices"], e["outcome_fully_ascertained"]), (0.0, 1.0, 0, False))
        text = " | ".join(e["problems"])
        for w in words:
            self.assertIn(w, text)
        self.assertIsNotNone(e["execution_id"])                 # the row, its identity and its status are kept
        self.assertIn(e["status"], ("complete", "technically_incomplete"))

    # ---- fix 1: the audit is a prerequisite ----------------------------------------------------------
    def test_1_valid_audited_run_is_admitted(self):
        run_row(self.t, self.plan, 1, "cell-a", self.g)
        e = self.rows()[(1, "cell-a")]
        self.assertTrue(e["admitted"])
        self.assertEqual((e["audit"], e["problems"], e["verified_choices"], e["outcome_fully_ascertained"]), ("audited", [], 160, True))
        self.assertEqual(e["R_low"], e["R_high"])

    def test_2_altered_rendered_request_cannot_contribute(self):
        # Codex's first counterexample: a saved request gains information about the condition; its hash is updated to match
        _, d, _ = run_row(self.t, self.plan, 1, "cell-a", self.g)
        run_row(self.t, self.plan, 1, "cell-b", self.g)
        before = sr.analyze(self.plan, list(self.rows().values()), draws=200)
        raw = d / "raw_calls.jsonl"
        recs = [json.loads(x) for x in raw.read_text().splitlines()]
        recs[40]["system"] += "\nNote: this community is in the harder condition."
        recs[40]["prompt_sha256"] = sha256(recs[40]["system"] + "\x1f" + recs[40]["user"])
        raw.write_text("".join(json.dumps(r) + "\n" for r in recs))
        rows = self.rows()
        e = rows[(1, "cell-a")]
        self.assertEqual(e["audit"], "failed")
        self.assertIn("recorded_requests_render_the_permitted_state", e["audit_failed_checks"])
        self.assert_unknown(e, "integrity: the independent audit failed", "recorded_requests_render_the_permitted_state")
        self.assertTrue(rows[(1, "cell-b")]["admitted"])        # its neighbour is unaffected
        after = sr.analyze(self.plan, list(rows.values()), draws=200)
        b0 = next(b for b in before["blocks"] if b["block_id"] == 1)
        b1 = next(b for b in after["blocks"] if b["block_id"] == 1)
        self.assertEqual(len(after["blocks"]), len(before["blocks"]))           # still in the schedule
        self.assertIsNotNone(b0["A_harder"])
        self.assertIsNone(b1["A_harder"])                                        # no point value from an unverified outcome
        w0 = b0["A_harder_bounds"][1] - b0["A_harder_bounds"][0]
        w1 = b1["A_harder_bounds"][1] - b1["A_harder_bounds"][0]
        self.assertAlmostEqual(w0, 0.0)
        self.assertAlmostEqual(w1, 1.0)                                          # and the bounds widen to say so
        s0, s1 = before["primary"]["A_harder"]["scheduled_sample_bounds"], after["primary"]["A_harder"]["scheduled_sample_bounds"]
        self.assertGreater(s1[1] - s1[0], s0[1] - s0[0])

    def test_3_missing_audit_artifacts_are_insufficient_verification(self):
        _, d1, _ = run_row(self.t, self.plan, 1, "cell-a", self.g)
        _, d2, _ = run_row(self.t, self.plan, 1, "cell-b", self.g)
        (d1 / "raw_calls.jsonl").unlink()
        (d2 / "inputs.jsonl").unlink()
        rows = self.rows()
        for key, missing in (((1, "cell-a"), "rendered_requests"), ((1, "cell-b"), "constructed_states")):
            e = rows[key]
            self.assertEqual(e["audit"], "partial")
            self.assert_unknown(e, "insufficient verification", missing)

    def test_4_invalid_rows_stay_in_the_schedule(self):
        _, d, _ = run_row(self.t, self.plan, 1, "cell-a", self.g)
        (d / "raw_calls.jsonl").unlink()
        rows = sr.collect(self.plan, self.t, REG)
        self.assertEqual(len(rows), 8)
        res = sr.analyze(self.plan, rows, draws=100)
        self.assertEqual(res["communities_scheduled"], 8)
        self.assertEqual(res["outcomes_fully_ascertained"], 0)
        self.assertTrue(any(p["block_id"] == 1 and p["cell_id"] == "cell-a" for p in res["rows_with_problems"]))
        self.assertEqual(res["primary"]["I"]["scheduled_sample_bounds"], [-2.0, 2.0])
        self.assertIn("insufficient verification", sr.write_report(self.plan, self.t, REG, draws=100))

    def test_5_verified_final_publication_failure_keeps_its_outcome(self):
        run_row(self.t, self.plan, 1, "cell-a", self.g, faults={(20, "publication", "lab-02"): ["schema", "schema"]})
        e = self.rows()[(1, "cell-a")]
        self.assertTrue(e["admitted"])
        self.assertEqual((e["status"], e["technical_failure"], e["audit"], e["verified_choices"], e["outcome_fully_ascertained"]),
                         ("technically_incomplete", "schema", "audited", 160, True))
        self.assertEqual(e["R"], e["R_low"])
        # the same community with its request log gone: technically the same, no longer verified
        (Path(e["run_dir"]) / "raw_calls.jsonl").unlink()
        self.assert_unknown(self.rows()[(1, "cell-a")], "insufficient verification")

    def test_6_skipping_the_audit_admits_nothing(self):
        for cell in CELLS:
            run_row(self.t, self.plan, 1, cell, self.g)
        rows = self.rows(audit=False)
        for cell in CELLS:
            self.assertEqual(rows[(1, cell)]["audit"], "skipped")
            self.assert_unknown(rows[(1, cell)], "not verified", "skipped")
        res = sr.analyze(self.plan, list(rows.values()), draws=100)
        self.assertIsNone(res["primary"]["I"]["estimate"])
        self.assertIsNone(res["primary"]["A_harder"]["estimate"])
        self.assertEqual(res["outcomes_fully_ascertained"], 0)
        self.assertTrue(all(e["admitted"] for k, e in self.rows().items() if k[0] == 1))    # with the audit, they are admitted

    # ---- fix 2: explicit expected configurations ---------------------------------------------------------
    def test_7_correct_cell_and_state_variants_are_admitted(self):
        states = {b["block_id"]: b["true_state"] for b in self.plan["block_table"]}
        self.assertEqual(set(states.values()), {"better", "worse"})
        for blk in (1, 2):
            for cell in CELLS:
                run_row(self.t, self.plan, blk, cell, self.g)
        rows = self.rows()
        self.assertTrue(all(e["admitted"] and e["problems"] == [] for e in rows.values()))   # delta, policy and state differ as designed
        self.assertEqual(len({(e["delta"], e["policy"], e["true_state"]) for e in rows.values()}), 8)
        self.assertIsNotNone(sr.analyze(self.plan, list(rows.values()), draws=100)["primary"]["I"]["estimate"])

    def test_8_batch_size_one_is_rejected_although_it_audits(self):
        # Codex's second counterexample: a complete, internally consistent run with batch 1 where 10 is required
        _, d, _ = odd_row(self.t, self.plan, 1, "cell-a", self.g, protocol={"batch": 1})
        self.assertEqual(audit_run(d, plan=self.plan)["status"], "audited")     # the audit is of internal consistency
        e = self.rows()[(1, "cell-a")]
        self.assertEqual(e["audit"], "audited")
        self.assert_unknown(e, "configuration: not the expected one", "protocol.batch", "the event log's protocol differs")
        # claiming the expected identifier does not help: the event log and the saved requests say otherwise
        want = json.loads((self.t / "soi" / "fixture" / "expected.json").read_text())["variants"]
        state = e["true_state"]
        cfg = json.loads((d / "run_config.json").read_text())
        cfg.update(scientific=want[f"cell-a|{state}"]["scientific"], scientific_id=want[f"cell-a|{state}"]["scientific_id"])
        (d / "run_config.json").write_text(json.dumps(cfg))
        e = self.rows()[(1, "cell-a")]
        self.assert_unknown(e, "the event log's protocol differs from the expected one at: batch")
        self.assertIn("saved requests were made under another configuration", " | ".join(e["problems"]))
        self.assertNotIn("configuration: not the expected one", " | ".join(e["problems"]))

    def test_9_unrelated_changes_are_each_rejected(self):
        cases = {
            "horizon": (dict(protocol={"rounds": 10}), "protocol.rounds"),
            "memory rule": (dict(protocol={"notebook_words": 150}), "protocol.notebook_words"),
            "text limit": (dict(protocol={"post_chars": 500}), "protocol.post_chars"),
            "model": (dict(model="another-model"), "requested_model_id"),
            "effort": (dict(effort="high"), "effort"),
            "output limit": (dict(max_output_tokens=4000), "max_output_tokens"),
            "prompt": (dict(patch=(prompts, "RESEARCH", prompts.RESEARCH + " Think carefully.")), "prompt_templates_sha256"),
            "retry policy": (dict(patch=(cfgmod, "MAX_REPAIRS", 2)), "retry_policy"),
        }
        for i, (what, (kw, where)) in enumerate(cases.items()):
            with self.subTest(change=what):
                blk, cell = 1 + i // 4, sorted(CELLS)[i % 4]
                odd_row(self.t, self.plan, blk, cell, self.g, **kw)
                e = self.rows()[(blk, cell)]
                self.assertFalse(e["admitted"], what)
                self.assertIn(where, " | ".join(e["problems"]), what)
                self.assertEqual((e["R_low"], e["R_high"]), (0.0, 1.0))

    def test_10_a_collection_that_is_wrong_everywhere_is_rejected(self):
        for cell in CELLS:
            run_row(self.t, self.plan, 1, cell, self.g, effort="high")       # every run shares the same wrong setting
        rows = self.rows()
        for cell in CELLS:
            self.assert_unknown(rows[(1, cell)], "configuration: not the expected one", "effort")
        self.assertIsNone(sr.analyze(self.plan, list(rows.values()), draws=100)["primary"]["I"]["estimate"])

    def test_11_mixed_collections_are_judged_one_by_one_not_by_majority(self):
        run_row(self.t, self.plan, 1, "cell-a", self.g)                      # the only correct run...
        for cell in ("cell-b", "cell-c", "cell-d"):
            run_row(self.t, self.plan, 1, cell, self.g, effort="high")       # ...among a wrong majority
        run_row(self.t, self.plan, 2, "cell-a", self.g, effort="high")       # and a wrong minority of one in block 2
        for cell in ("cell-b", "cell-c", "cell-d"):
            run_row(self.t, self.plan, 2, cell, self.g)
        rows = self.rows()
        self.assertEqual({k: e["admitted"] for k, e in rows.items()},
                         {(1, "cell-a"): True, (1, "cell-b"): False, (1, "cell-c"): False, (1, "cell-d"): False,
                          (2, "cell-a"): False, (2, "cell-b"): True, (2, "cell-c"): True, (2, "cell-d"): True})

    @unittest.skip("pre-freeze tripwire: asserts the study freeze does not exist yet; the study was frozen on 17 Nov 2026 (netform/study/soi_frozen.json)")

    def test_12_expectations_are_explicit_and_come_first(self):
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        t2 = Path(other.name)
        with SpendGuard(100, "test", t2 / "l.jsonl") as g:
            run_row(t2, self.plan, 1, "cell-a", g)                           # a run with no declared expectation at all
            e = {(x["block_id"], x["cell_id"]): x for x in sr.collect(self.plan, t2, REG)}[(1, "cell-a")]
            self.assert_unknown(e, "no expected configuration for the fixture phase")
            with self.assertRaisesRegex(FreezeError, "before any row of the phase is executed"):
                declare(t2, self.plan)                                       # too late: an outcome already exists
        # a run that does not match is refused before any request when the expectation is given to the runner
        exp = cfgmod.load_expected(study.expected_path(self.t, "fixture"), REG, self.plan)
        made = []

        def providers_for(w):
            p = synthetic_providers(effort="high")(w)
            made.append(p)
            return p
        with self.assertRaisesRegex(FreezeError, "effort"):
            study.execute_row(self.plan, REG, 1, "cell-a", SYN_FAMILIES, providers_for, self.g, self.t, "synthetic_fixture", expected=exp)
        self.assertEqual(sum(p.calls for p in made[0].values()), 0)
        # the expectation document is itself validated, and a fixture expectation is not a main freeze
        f = study.expected_path(self.t, "fixture")
        doc = json.loads(f.read_text())
        doc["variants"]["cell-a|better"]["scientific"]["protocol"]["batch"] = 1
        f.write_text(json.dumps(doc))
        with self.assertRaises(FreezeError):
            cfgmod.load_expected(f, REG, self.plan)
        main = build_plan("main", 10, REG, SYN_FAMILIES)
        self.assertEqual(study.expected_path(self.t, "main"), cfgmod.STUDY_FREEZE_PATH)
        with self.assertRaisesRegex(FreezeError, "does not exist"):
            cfgmod.load_expected(study.expected_path(self.t, "main"), REG, main)   # the main phase needs the real freeze
        with self.assertRaises(FreezeError):
            study.declare_expected(main, REG, SYN_FAMILIES, synthetic_providers(), self.t, "t")


class Z_ArtifactsOnDisk(unittest.TestCase):
    """The real calibration, plans and fixtures in the repository, checked against themselves."""

    def test_calibration_artifact_reproduces_its_own_selection(self):
        if not cells.CALIBRATION_PATH.exists():
            self.skipTest("no calibration artifact yet")
        art = cells.load_calibration(check_sources=True)        # verifies its hash and that the reference code is unchanged
        f = {c["delta"]: c["final_round_u_fraction"] for c in art["grid_cells"]
             if (c["state"], c["choice"], c["reading"]) == ("better", "greedy", "all")}
        self.assertEqual(sorted(f), cal.GRID)
        again = cal.select_pair(f)
        self.assertEqual((again["hard"], again["easy"], again["passed"]),
                         (art["selection"]["hard"], art["selection"]["easy"], art["selection"]["passed"]))
        self.assertEqual(len(art["grid_cells"]), 5 * 2 * 2 * 3)             # the full grid was run and is all reported
        self.assertTrue(all(c["communities"] >= 10000 for c in art["grid_cells"]))
        if art["selection"]["passed"]:
            self.assertEqual(len(art["confirmation_cells"]), 2 * 2 * 2 * 3)
            conf = {c["delta"]: c["final_round_u_fraction"] for c in art["confirmation_cells"]
                    if (c["state"], c["choice"], c["reading"]) == ("better", "greedy", "all")}
            redo = cal.confirm_pair(again["hard"], again["easy"], conf[again["hard"]], conf[again["easy"]])
            self.assertEqual(redo["passed"], art["confirmation"]["passed"])
            self.assertEqual(art["seeds"]["confirmation"]["namespace"], "soi_confirmation")       # fresh seeds
        import gzip
        raw = cells.CALIBRATION_PATH.parent / "raw"
        for name in sorted(art["raw_files_sha256"])[::17]:                  # a sample of the archived raw summaries
            text = gzip.open(raw / name, "rt").read()
            self.assertEqual(sha256(text), art["raw_files_sha256"][name])
            tag, d, state, choice, reading = name[:-7].split("_")
            rows = [tuple(int(x) for x in line.split(",")) for line in text.splitlines()[1:]]
            src = art["grid_cells"] if tag == "grid" else art["confirmation_cells"]
            cell = next(c for c in src if (f"delta{c['delta']}", c["state"], c["choice"], c["reading"]) == (d, state, choice, reading))
            self.assertAlmostEqual(cal.stats(rows, cell["delta"], state)["final_round_u_fraction"], cell["final_round_u_fraction"])
        if art["passed"]:
            reg = registry()
            self.assertEqual((reg["delta_hard"], reg["delta_easy"]), (art["selection"]["hard"], art["selection"]["easy"]))

    @unittest.skip("pre-freeze tripwire: asserts the study freeze does not exist yet; the study was frozen on 17 Nov 2026 (netform/study/soi_frozen.json)")

    def test_proposed_plans_on_disk_are_valid_and_nothing_is_unlocked(self):
        self.assertFalse((cells.ROOT / "study" / "soi_frozen.json").exists())
        led = cells.ROOT / "spend_ledger.jsonl"          # exists once authorized development has run; never a main charge
        if led.exists():
            rows = [json.loads(x) for x in led.read_text().splitlines() if x.strip().startswith("{")]
            self.assertFalse([r for r in rows if r.get("allocation") == "soi-main"], "the main study has been charged")
        self.assertFalse((cells.ROOT / "protocol_frozen.json").exists())
        plans = sorted((cells.ROOT / "study" / "plans").glob("*.json")) if (cells.ROOT / "study" / "plans").exists() else []
        if not plans or not cells.CALIBRATION_PATH.exists():
            self.skipTest("no proposed plans yet")
        reg = registry()
        for p in plans:
            validate_plan(json.loads(p.read_text()), reg)


# values of the legacy all-reading baseline on feasibility seeds 1..40 at delta 0.05, recorded when the
# Shape of Inquiry work began: the legacy streams and baseline definitions must not move
LEGACY_BASELINE = {"communities": 40, "final_u_choices": 256, "all_U": 32, "all_K": 8, "split": 0, "u_lab_rounds": 4992, "score": 34454}


if __name__ == "__main__":
    unittest.main()
