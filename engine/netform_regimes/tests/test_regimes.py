"""Focused offline checks for the three-regimes pilot. Free: scripted agents, fake provider, fixture seeds.

    ../../.venv/bin/python -m unittest netform_regimes.tests.test_regimes -v
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from netform.agents import prompts as PR
from netform.engine.community import Community
from netform.engine.world import Protocol, World, canonical, sha256
from netform.runner.run import run_direct
from netform.runner.spend import SpendGuard

from netform_regimes import pilot, regimes as R
from netform_regimes.audit import _jsonl, audit_run, regime_checks

SWARM = Path(__file__).resolve().parents[2]


def direct(arm, index=901, rounds=8, label="Method A"):
    w = pilot.make_world("fixture", index, arm, label, rounds=rounds)
    c = R.RegimeCommunity(w, f"t-{arm}", "synthetic_fixture")
    return run_direct(c, {lab: pilot.ScriptedAgent(w.seed, lab) for lab in w.labs})


class ParentUntouched(unittest.TestCase):
    def test_parent_templates_are_the_frozen_ones(self):
        """With the added texts removed, the template hash is the one the parent study froze."""
        freeze = json.loads((SWARM / "netform/study/soi_frozen.json").read_text())
        want = {v["scientific"]["prompt_templates_sha256"] for v in _configs(freeze)}
        self.assertEqual(len(want), 1)
        strip = lambda d: {k: v for k, v in d.items() if k not in R.IMPOSED}
        got = sha256(canonical({"TASK": PR.TASK, "COMMUNICATION": strip(PR.COMMUNICATION), "RESEARCH": PR.RESEARCH,
                                "PUBLICATION": strip(PR.PUBLICATION), "FINAL": strip(PR.FINAL), "REPAIR": PR.REPAIR,
                                "STATE_ORDER": PR.STATE_ORDER, "REPAIR_QUOTE_CHARS": PR.REPAIR_QUOTE_CHARS}))
        self.assertEqual({got}, want)

    def test_imposed_texts_differ_only_in_the_number_assigned(self):
        a, b = PR.COMMUNICATION["imposed_all"], PR.COMMUNICATION["imposed_ring"]
        self.assertEqual(a.replace("assigned 7 of", "assigned N of"), b.replace("assigned 2 of", "assigned N of"))
        self.assertEqual(PR.PUBLICATION["imposed_all"], PR.PUBLICATION["imposed_ring"])
        for word in ("explor", "consensus", "groupthink", "divers", "independent", "ring", "neighbo"):
            self.assertNotIn(word, a.lower() + b.lower())


def _configs(node):
    if isinstance(node, dict):
        if isinstance(node.get("scientific"), dict) and "prompt_templates_sha256" in node["scientific"]:
            yield node
        for v in node.values():
            yield from _configs(v)
    elif isinstance(node, list):
        for v in node:
            yield from _configs(v)


class ImposedAllIsUniversal(unittest.TestCase):
    def test_same_trajectory_as_the_parents_universal_reading(self):
        new = direct("universal")
        w = World(Protocol(**{**pilot.PROTOCOL, "rounds": 8, "condition": "universal_reading"}), R.FIXTURE_NAMESPACE, 901,
                  pilot.ROSTER, u_label="Method A")
        old = run_direct(Community(w, "t-parent", "synthetic_fixture"),
                         {lab: pilot.ScriptedAgent(w.seed, lab) for lab in w.labs})

        def view(c):
            keep = []
            for e in c.events[1:]:
                p = {k: v for k, v in e["payload"].items() if k not in ("selection_mode", "assignment", "input_hash")}
                if e["type"] == "input_committed":
                    continue                        # states name their condition; compared field by field below
                keep.append((e["round"], e["phase"], e["type"], canonical(p)))
            return keep
        self.assertEqual(view(new), view(old))
        for a, b in zip(new.inputs_log, old.inputs_log):
            sa, sb = json.loads(a["state"]), json.loads(b["state"])
            self.assertEqual((sa.pop("condition"), sb.pop("condition")), ("imposed_all", "universal_reading"))
            self.assertEqual(sa, sb)

    def test_validation_matches_the_parents_universal_validator(self):
        new = direct("universal", rounds=2)
        w = World(Protocol(**{**pilot.PROTOCOL, "rounds": 2, "condition": "universal_reading"}), R.FIXTURE_NAMESPACE, 901,
                  pilot.ROSTER, u_label="Method A")
        old = run_direct(Community(w, "t", "synthetic_fixture"), {lab: pilot.ScriptedAgent(w.seed, lab) for lab in w.labs})
        rid = sorted(new.labs["lab-01"].ledger)[0]
        cases = [None, [], "x", {}, {"post": {"body": "", "attachment_ids": []}, "notebook": ""},
                 {"post": {"body": "hi", "attachment_ids": [rid]}, "notebook": "n"},
                 {"post": {"body": "hi", "attachment_ids": [rid, rid]}, "notebook": "n"},
                 {"post": {"body": "hi", "attachment_ids": ["nope"]}, "notebook": "n"},
                 {"post": {"body": "hi", "attachment_ids": []}, "notebook": "n", "read_next": ["lab-02"]},
                 {"post": {"body": "hi", "attachment_ids": []}, "notebook": "n", "read_next": []},
                 {"post": {"body": "hi", "attachment_ids": []}, "notebook": "n", "number_of_sources": 2, "zzz": 1},
                 {"post": {"body": "w " * 500, "attachment_ids": []}, "notebook": 5},
                 {"post": "text", "notebook": "n"}, {"notebook": "n"}, {"post": {"body": 3, "attachment_ids": "a"}}]
        for resp in cases:
            self.assertEqual(new.validate_publication("lab-01", copy.deepcopy(resp)),
                             old.validate_publication("lab-01", copy.deepcopy(resp)), resp)


class MatchedWorlds(unittest.TestCase):
    def test_arms_share_archives_assignments_and_potential_outcomes(self):
        ws = {arm: pilot.make_world("fixture", 902, arm, "Method B") for arm in R.ARMS}
        base = ws["universal"]
        for w in ws.values():
            self.assertEqual((w.seed, w.family, w.directory, w.u_label, w.ring_order),
                             (base.seed, base.family, base.directory, base.u_label, base.ring_order))
            for lab in w.labs:
                self.assertEqual(w.successes(lab, "archive", "U"), base.successes(lab, "archive", "U"))
                for t in (1, 7, 20, 40):
                    for m in ("U", "K"):
                        self.assertEqual([w.trial(lab, t, m, i) for i in range(10)], [base.trial(lab, t, m, i) for i in range(10)])

    def test_same_action_gives_the_same_record_in_every_arm(self):
        runs = {arm: direct(arm, 902, 12, "Method B") for arm in R.ARMS}
        seen, shared, differing = {}, 0, 0
        for arm, c in runs.items():
            for rec in c.records.values():
                key = (rec["origin_lab"], rec["generated_round"], rec["displayed_method"])
                if key in seen:
                    shared += 1
                    self.assertEqual(seen[key], (rec["successes"], rec["trials"], rec["record_id"]))
                seen[key] = (rec["successes"], rec["trials"], rec["record_id"])
        for lab in runs["ring"].labs:
            differing += runs["ring"].labs[lab].choices != runs["universal"].labs[lab].choices
        self.assertGreater(shared, 50)
        self.assertGreater(differing, 0, "the arms never diverged, so this fixture checks nothing")


class RingAssignment(unittest.TestCase):
    def test_one_cycle_two_mutual_neighbours_independent_of_arm_and_label(self):
        orders = set()
        for index in range(901, 921):
            w = pilot.make_world("fixture", index, "ring", "Method A")
            self.assertEqual(sorted(w.ring_order), w.labs)
            for lab, src in w.sources.items():
                self.assertEqual(len(src), 2)
                self.assertNotIn(lab, src)
                for s in src:
                    self.assertIn(lab, w.sources[s])
            seen, cur, prev = [w.labs[0]], w.labs[0], None            # walking the neighbours visits all eight
            while True:
                nxt = next(s for s in w.sources[cur] if s != prev)
                if nxt == seen[0]:
                    break
                seen.append(nxt)
                prev, cur = cur, nxt
            self.assertEqual(len(seen), 8)
            self.assertEqual(w.ring_order, pilot.make_world("fixture", index, "chosen", "Method B").ring_order)
            orders.add(tuple(w.ring_order))
        self.assertGreater(len(orders), 15)

    def test_density(self):
        self.assertAlmostEqual(R.realized_density(direct("ring").events), 2 / 7)
        self.assertAlmostEqual(R.realized_density(direct("universal").events), 1.0)


class ProviderPath(unittest.TestCase):
    """Through the parent's run loop, journal, reservations and audit, with a fake provider and fake prices."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.plan = pilot.build_plan("fixture", rounds=6)
        cls.runs = {}
        with SpendGuard(1000.0, "regimes-fixture", cls.out / "ledger.jsonl", project_cap=10000.0) as g:
            for arm in R.ARMS:
                cls.runs[arm] = pilot.execute(cls.plan, 901, arm, pilot.fake_providers, g, cls.out, "synthetic_fixture")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_arms_complete_and_audited(self):
        for arm, (c, d, cost, res) in self.runs.items():
            self.assertEqual((c.status, res["status"]), ("complete", "audited"), [x for x in res["checks"] if not x["ok"]])
            names = {x["check"] for x in res["checks"]}
            self.assertIn("regime_is_recorded", names)
            self.assertEqual("requests_carry_no_unassigned_post" in names, arm != "chosen")

    def test_no_request_contains_an_unpermitted_post_or_notebook(self):
        """Every post and notebook carries a unique marker. A lab's request may contain a marker only if it is its
        own notebook's, or the post of a lab it received from in that round."""
        for arm, (c, d, cost, res) in self.runs.items():
            raw = _jsonl(d / "raw_calls.jsonl")
            active = {(e["round"] - 0, lab): set(src) for e in c.events if e["type"] == "round_completed"
                      for lab, src in e["payload"]["reading_adjacency"].items()}
            checked = 0
            for rec in raw:
                lab, t = rec["lab"], rec["round"]
                for other in c.world.labs:
                    for r in range(1, t + 1):
                        post = pilot.ScriptedAgent(c.world.seed, other).marker("post", r)
                        note = pilot.ScriptedAgent(c.world.seed, other).marker("notebook", r)
                        ok_post = other in active[(t, lab)] and r == t - 1
                        ok_note = other == lab and r == t - 1        # the notebook shown is last round's
                        checked += 1
                        self.assertEqual(post in rec["user"], ok_post, (arm, rec["key"], other, r))
                        self.assertEqual(note in rec["user"], ok_note, (arm, rec["key"], other, r))
            self.assertGreater(checked, 1000)
            if arm == "ring":
                for (t, lab), src in active.items():
                    self.assertEqual(sorted(src), [] if t == 1 else c.world.sources[lab])

    def test_tampering_is_caught(self):
        c, d, cost, res = self.runs["ring"]
        manifest = json.loads((d / "manifest.json").read_text())
        events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
        inputs, raw = _jsonl(d / "inputs.jsonl"), _jsonl(d / "raw_calls.jsonl")

        def failed(ev=events, inp=inputs, rw=raw):
            return {x["check"] for x in regime_checks(manifest, ev, inp, rw) if not x["ok"]}
        self.assertEqual(failed(), set())
        w = c.world
        outsider = next(x for x in w.labs if x != "lab-01" and x not in w.sources["lab-01"])
        ev = copy.deepcopy(events)                                   # a schedule that adds a non-neighbour
        e = next(x for x in ev if x["type"] == "sources_selected" and x["payload"]["receiver"] == "lab-01" and x["round"] == 2)
        e["payload"]["source_ids"] = sorted(e["payload"]["source_ids"] + [outsider])
        self.assertIn("imposed_schedule_is_the_assignment", failed(ev=ev))
        ev = copy.deepcopy(events)                                   # a delivery from a non-neighbour
        e = next(x for x in ev if x["type"] == "post_delivered" and x["payload"]["receiver"] == "lab-01")
        e["payload"]["source"] = outsider
        self.assertIn("deliveries_only_from_assigned_sources", failed(ev=ev))
        inp = copy.deepcopy(inputs)                                  # a stored input listing a non-neighbour
        row = next(x for x in inp if x["lab"] == "lab-01" and x["round"] == 3)
        st = json.loads(row["state"])
        st["inbox"].append({"from": outsider, "empty": True})
        row["state"] = canonical(st)
        self.assertIn("inputs_show_only_assigned_sources", failed(inp=inp))
        rw = copy.deepcopy(raw)                                      # a request carrying a non-neighbour's post text
        rec = next(x for x in rw if x["lab"] == "lab-01" and x["round"] == 3)
        rec["user"] += pilot.ScriptedAgent(w.seed, outsider).marker("post", 2)
        self.assertIn("requests_carry_no_unassigned_post", failed(rw=rw))
        ev = copy.deepcopy(events)                                   # a recorded ring that is not the seed's
        ev[0]["payload"]["study"]["ring_order"] = list(reversed(ev[0]["payload"]["study"]["ring_order"]))[1:] + ["lab-01"]
        self.assertIn("regime_is_recorded", failed(ev=ev))

    def test_resume_completes_without_a_second_execution(self):
        with SpendGuard(1000.0, "regimes-fixture", self.out / "ledger2.jsonl", project_cap=10000.0) as g:
            pilot.execute(self.plan, 902, "ring", pilot.fake_providers, g, self.out, "synthetic_fixture", stop_after=3)
            with self.assertRaises(pilot.RowError):
                pilot.execute(self.plan, 902, "ring", pilot.fake_providers, g, self.out, "synthetic_fixture")
            provs = {}

            def make(w):
                provs.update(pilot.fake_providers(w))
                return provs
            c, d, cost, res = pilot.execute(self.plan, 902, "ring", make, g, self.out, "synthetic_fixture", resume=True)
            self.assertEqual((c.status, res["status"]), ("complete", "audited"))
            self.assertEqual(sum(p.calls for p in provs.values()), 8 * 2 * 3)      # rounds 4 to 6 only


def fixture_freeze(plan):
    """A freeze document for a FIXTURE plan, with the fake provider's configurations. It unlocks nothing real."""
    from netform.runner.config import build_config
    configs = {}
    for arm in R.ARMS:
        w = pilot.make_world("fixture", plan["worlds"][0]["world_index"], arm, plan["worlds"][0]["u_label"],
                             rounds=plan["protocol"]["rounds"])
        configs[arm] = {"scientific_id": build_config(w, pilot.fake_providers(w))["scientific_id"]}
    return {"plan": plan, "configs": configs}


class Forbidden:
    """Stands in for the ledger and the providers where neither may be touched."""
    def __init__(self):
        self.touched = []

    def guard(self):
        self.touched.append("guard")
        raise AssertionError("the spend guard was opened")

    def make(self, w):
        self.touched.append("providers")
        raise AssertionError("providers were built")


class StagesAndReports(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.plan = pilot.build_plan("fixture", rounds=4)
        (self.out / "fixture_plan.json").write_text(json.dumps(self.plan))
        self.freeze = fixture_freeze(self.plan)
        self.args = (1000.0, 10000.0, 5.0, "synthetic_fixture")

    def tearDown(self):
        self.tmp.cleanup()

    def guard(self):
        return SpendGuard(1000.0, "regimes-fixture", self.out / "ledger.jsonl", project_cap=10000.0)

    def stage(self, lo, hi, make=pilot.fake_providers, open_guard=None):
        return pilot.run_stage(self.freeze, lo, hi, self.out, open_guard or self.guard, make, *self.args, log=lambda *a, **k: None)

    def test_an_audited_but_incomplete_predecessor_blocks_before_anything_is_reserved_or_sent(self):
        broken = lambda w: pilot.fake_providers(w, {(2, "publication", "lab-03"): ["schema", "schema"]})
        self.assertEqual(self.stage(1, 2, make=broken), 5)                    # row 1 fails; the stage stops there
        first, second = self.plan["rows"][0], self.plan["rows"][1]
        self.assertEqual(pilot.row_state(self.out, "fixture", first), ("incomplete", "audited"))   # audited AND incomplete
        self.assertEqual(pilot.row_state(self.out, "fixture", second), ("not started", None))
        ledger_before = (self.out / "ledger.jsonl").read_bytes()
        no = Forbidden()
        with self.assertRaises(SystemExit) as cm:
            self.stage(2, 3, make=no.make, open_guard=no.guard)
        self.assertIn("is incomplete, audit audited", str(cm.exception))
        self.assertEqual(no.touched, [])
        self.assertEqual((self.out / "ledger.jsonl").read_bytes(), ledger_before)
        self.assertFalse(pilot.row_dir(self.out, "fixture", second["world_index"], second["arm"]).exists())

    def test_an_unstarted_predecessor_and_a_changed_plan_also_block(self):
        no = Forbidden()
        with self.assertRaises(SystemExit):
            self.stage(2, 2, make=no.make, open_guard=no.guard)
        other = {**self.freeze, "plan": {**self.plan, "plan_hash": "0" * 64}}
        with self.assertRaises(SystemExit):
            pilot.run_stage(other, 1, 1, self.out, no.guard, no.make, *self.args)
        wrong = {**self.freeze, "configs": {arm: {"scientific_id": "x"} for arm in R.ARMS}}
        with self.guard() as g:                                              # a configuration that is not the frozen one
            with self.assertRaises(pilot.RowError):
                pilot.execute(self.plan, self.plan["rows"][0]["world_index"], self.plan["rows"][0]["arm"],
                              pilot.fake_providers, g, self.out, "synthetic_fixture", gate=pilot.frozen_gate(wrong))
        self.assertEqual(no.touched, [])
        self.assertFalse((self.out / "ledger.jsonl").exists())            # nothing was ever reserved

    def test_report_keeps_every_scheduled_community_in_both_formats(self):
        self.assertEqual(self.stage(1, 2), 0)
        import argparse, contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            rows = pilot.cmd_report(argparse.Namespace(phase="fixture", out=str(self.out)))
        doc = json.loads((self.out / "fixture" / "report.json").read_text())
        md = (self.out / "fixture" / "report.md").read_text().splitlines()[2:]
        n = len(self.plan["rows"])
        self.assertEqual((doc["scheduled"], len(doc["communities"]), len(md), len(rows)), (n, n, n, n))
        self.assertEqual({(c["world_index"], c["arm"]) for c in doc["communities"]},
                         {(r["world_index"], r["arm"]) for r in self.plan["rows"]})
        ran = [c for c in doc["communities"] if c["status"] == "complete"]
        rest = [c for c in doc["communities"] if c["status"] == "not started"]
        self.assertEqual((len(ran), len(rest)), (2, n - 2))
        for c in rest:
            self.assertEqual((c["source_density"], c["cost_usd"], c["audit"], c["completed_rounds"]), (None, None, None, 0))
            self.assertEqual(set(c["class_at"]), {"4"})
            self.assertTrue(all(v == "not ascertained" for v in c["class_at"].values()))
            self.assertTrue(all(v is None for v in c["better_method_share"].values()))
        self.assertEqual(sum("not started" in line for line in md), n - 2)

    def test_paid_report_refuses_without_the_frozen_plan(self):
        if (pilot.STUDY / "regimes_frozen.json").exists():
            self.skipTest("a freeze exists")
        with self.assertRaises(SystemExit):
            pilot.load_schedule("pilot", self.out)

    def test_smoke_sends_one_request_per_model_and_never_a_second(self):
        import contextlib, io
        every = []

        def make(w):
            provs = pilot.fake_providers(w)
            every.extend(provs.values())
            return provs
        buf = io.StringIO()
        with self.guard() as g, contextlib.redirect_stdout(buf):
            pilot.smoke_stage(make, g, self.out, "synthetic_fixture")
            calls = sum(p.calls for p in every)
            charged = sum(1 for e in g.entries.values() if e["state"] == "charged")
            pilot.smoke_stage(make, g, self.out, "synthetic_fixture")           # repeated on the same folders
            self.assertEqual((calls, charged, sum(p.calls for p in every)), (2, 2, 2))
            self.assertEqual(sum(1 for e in g.entries.values() if e["state"] == "charged"), 2)
            self.assertEqual(g.unresolved(), [])
        for fam in ("sonnet", "terra"):
            rec = _jsonl(self.out / "smoke" / fam / "smoke_calls.jsonl")
            self.assertEqual(len(rec), 1)
            self.assertTrue(rec[0]["ok"])
            self.assertIn("You are assigned 2 of the 7 other labs", rec[0]["system"])
            ex = json.loads((self.out / "smoke" / fam / "execution.json").read_text())
            self.assertEqual((ex["seed_namespace"], ex["seed_index"]), (R.FIXTURE_NAMESPACE, pilot.SMOKE_WORLD[0]))
        self.assertIn("smoke: sonnet", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
