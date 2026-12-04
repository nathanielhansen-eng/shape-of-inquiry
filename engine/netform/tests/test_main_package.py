"""Tests for the draft main-study freeze package (runner/main_package.py).

    python -m unittest netform.tests.test_main_package        (from testbed/swarm/)

No model is called. Configurations are built with the fake provider; live freezes are written only to temporary paths.
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from netform.agents.fake import FakeProvider
from netform.runner import amendment as am
from netform.runner import main_package as mp
from netform.runner import study
from netform.runner.cells import registry
from netform.runner.config import STUDY_FREEZE_PATH, FreezeError, check_study_freeze, variant_key
from netform.runner.run import make_agents

ROSTER = ["sonnet"] * 4 + ["terra"] * 4


def fake(effort="none"):
    return lambda w: {lab: FakeProvider(make_agents("synthetic", w)[lab], effort=effort) for lab in w.labs}


@unittest.skipUnless((am.confirmation_dir("a1") / "confirmation.json").exists(), "amendment 1 is not confirmed")
class A_Draft(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = am.registry("a1")
        cls.plan = mp.main_plan("a1", cls.reg)
        cls.variants = study.expected_variants(cls.plan, cls.reg, ROSTER, fake())
        cls.draft = mp.build_draft(cls.plan, cls.variants, cls.reg, "test")

    def test_1_the_main_plan_is_the_amended_ten_block_plan(self):
        p = self.plan
        self.assertEqual((p["study_id"], p["blocks"], len(p["rows"]), p["first_block"]), ("shape-of-inquiry/v1+a1", 10, 40, 11))
        self.assertEqual(sorted(b["block_id"] for b in p["block_table"]), list(range(11, 21)))
        self.assertEqual(sorted({r["environmental_seed"] for r in p["rows"]}), list(range(51000011, 51000021)))
        self.assertEqual([b["true_state"] for b in p["block_table"]].count("better"), 5)
        self.assertEqual([b["u_label"] for b in p["block_table"]].count("Method A"), 5)
        self.assertEqual((p["delta_hard"], p["delta_easy"], p["roster"]), (0.025, 0.1, {"sonnet": 4, "terra": 4}))
        for b in p["block_table"]:
            self.assertEqual(sorted(r["cell_id"] for r in p["rows"] if r["block_id"] == b["block_id"]), ["cell-a", "cell-b", "cell-c", "cell-d"])
        v1 = json.loads((study.PLANS / "main_B10.json").read_text())
        self.assertFalse({r["environmental_seed"] for r in p["rows"]} & {r["environmental_seed"] for r in v1["rows"]})

    def test_2_a_draft_is_inert_wherever_it_is_put(self):
        self.assertEqual(self.draft["freeze_version"], mp.DRAFT_VERSION)
        self.assertNotIn("frozen_at", self.draft)
        r = self.plan["rows"][0]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "soi_frozen.json"
            f.write_text(json.dumps(self.draft))
            with self.assertRaises(FreezeError):
                check_study_freeze(self.variants[variant_key(r["cell_id"], r["true_state"])], r["block_id"], r["cell_id"], self.reg, f)

    def test_3_dry_checks_accept_the_intended_rows_and_refuse_everything_else(self):
        v1 = registry()
        v1_plan = mp.main_plan("v1", v1)
        other = {"reg": v1, "plan": v1_plan, "variants": study.expected_variants(v1_plan, v1, ROSTER, fake())}
        results = mp.dry_check(self.draft, self.reg, self.variants, other)
        self.assertEqual([n for n, ok, _ in results if not ok], [])
        self.assertGreaterEqual(len(results), 17)
        self.assertTrue(results[0][0].startswith("all 40 scheduled rows"))

    def test_4_a_dry_check_can_fail(self):
        wrong = study.expected_variants(self.plan, self.reg, ROSTER, fake(effort="high"))       # not the drafted settings
        results = mp.dry_check(self.draft, self.reg, wrong)
        self.assertFalse(results[0][1])

    def test_5_activation_writes_only_what_was_drafted_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, live = Path(tmp) / mp.DRAFT_NAME, Path(tmp) / "live.json"
            d.write_text(json.dumps(self.draft))
            with self.assertRaises(FreezeError):                         # nobody named
                mp.activate("a1", d, live, variants=self.variants, reg=self.reg)
            with self.assertRaises(FreezeError):                         # the code now gives different configurations
                mp.activate("a1", d, live, "t", variants=study.expected_variants(self.plan, self.reg, ROSTER, fake(effort="high")), reg=self.reg)
            self.assertFalse(live.exists())
            doc = mp.activate("a1", d, live, "test", variants=self.variants, reg=self.reg)
            self.assertEqual((doc["plan"], doc["variants"], doc["activated_from_draft"]), (self.draft["plan"], self.draft["variants"], self.draft["draft_id"]))
            for r in self.plan["rows"]:
                check_study_freeze(self.variants[variant_key(r["cell_id"], r["true_state"])], r["block_id"], r["cell_id"], self.reg, live)
            with self.assertRaises(FreezeError):                         # a live freeze is never overwritten
                mp.activate("a1", d, live, "test", variants=self.variants, reg=self.reg)

    def test_6_an_edited_draft_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / mp.DRAFT_NAME
            doc = copy.deepcopy(self.draft)
            doc["plan"]["rows"][0]["delta"] = 0.05
            d.write_text(json.dumps(doc))
            with self.assertRaises(FreezeError):
                mp.activate("a1", d, Path(tmp) / "live.json", "t", variants=self.variants, reg=self.reg)

    def test_7_a_draft_cannot_be_activated_under_the_original_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / mp.DRAFT_NAME
            d.write_text(json.dumps(self.draft))
            with self.assertRaises(FreezeError):
                mp.activate("v1", d, Path(tmp) / "live.json", "t", variants=self.variants, reg=registry())


class Z_OnDisk(unittest.TestCase):
    @unittest.skip("pre-freeze tripwire: asserts the study freeze does not exist yet; the study was frozen on 17 Nov 2026 (netform/study/soi_frozen.json)")
    def test_1_the_live_freeze_is_absent(self):
        self.assertFalse(STUDY_FREEZE_PATH.exists(), "the live main-study freeze exists: has activation been authorized?")

    def test_2_the_draft_on_disk_verifies_and_matches_the_plan_on_disk(self):
        f = mp.draft_dir("a1") / mp.DRAFT_NAME
        if not f.exists():
            self.skipTest("no draft package yet")
        draft = mp.load_draft(f)
        reg = am.registry("a1", check_sources=True)
        self.assertEqual(draft["plan"]["plan_hash"], mp.main_plan("a1", reg)["plan_hash"])
        self.assertEqual((draft["calibration_id"], draft["amendment_id"]), (reg["calibration_id"], reg["amendment_id"]))
        self.assertEqual(len(draft["variants"]), 8)
        self.assertEqual(draft["settings"], mp.SETTINGS)
        dev = json.loads((study.RUNS / "soi-a1" / "dev" / "expected.json").read_text())["variants"]
        self.assertEqual({k: v["scientific_id"] for k, v in draft["variants"].items()}, {k: v["scientific_id"] for k, v in dev.items()})

    def test_3_no_main_run_folder_exists(self):
        self.assertFalse((study.RUNS / "soi-a1" / "main").exists())
        self.assertFalse((study.RUNS / "soi" / "main").exists())


if __name__ == "__main__":
    unittest.main()
