"""Focused offline checks for the rescue branches. Free: scripted or reference agents, fake provider, fixture seeds.

    ../../.venv/bin/python -m unittest netform_regimes.tests.test_branch -v
"""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from netform.agents import prompts as PR
from netform.agents.fake import FakeProvider
from netform.analysis import audit as parent_audit
from netform.analysis.audit import _jsonl, research_ledgers
from netform.engine.world import canonical
from netform.runner.spend import SpendGuard

from netform_regimes import branch as B
from netform_regimes import branch_audit as BA
from netform_regimes import branch_rules as BR
from netform_regimes import pilot, regimes as R

LOCKED_WORLD = (910, "Method B")       # a fixture world in which the reference community is all on the known method by round 3


def guard(out, name):
    return SpendGuard(1000.0, "regimes-rescue-fixture", out / name, project_cap=10000.0)


def events_of(d):
    return [json.loads(x) for x in (Path(d) / "events.jsonl").read_text().splitlines()]


def u_by_round(d):
    return [e["payload"]["u_investigators"] for e in events_of(d) if e["type"] == "round_completed"]


@contextlib.contextmanager
def locked_fixture():
    """Point the fixture at the locked world for the duration."""
    old_w, old_b = pilot.WORLDS["fixture"], B.BASE["fixture"]["world_index"]
    pilot.WORLDS["fixture"], B.BASE["fixture"]["world_index"] = [LOCKED_WORLD], LOCKED_WORLD[0]
    try:
        yield
    finally:
        pilot.WORLDS["fixture"], B.BASE["fixture"]["world_index"] = old_w, old_b


REFERENCE = B.fake_inner(lambda w, lab: B.ReferenceAgent())


class Branches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        # 1. scripted base and four scripted branches (the labs keep moving, so every path is exercised)
        cls.out = root / "scripted"
        B.ensure_fixture_base(cls.out)
        cls.plan, cls.base = B.build_plan("fixture", cls.out)
        cls.runs = {}
        with guard(cls.out, "branches.jsonl") as g:
            for row in cls.plan["rows"]:
                cls.runs[row["branch"]] = B.execute(cls.plan, cls.base, row["branch"], B.SCRIPTED, g, cls.out, "synthetic_fixture")
        # 2. a base in which the reference community has locked onto the known method, and its four reference branches
        cls.lout = root / "locked"
        with locked_fixture():
            lp = pilot.build_plan("fixture")
            cls.lout.mkdir()
            make = lambda w: {lab: FakeProvider(B.ReferenceAgent(), effort="low", max_output_tokens=16000) for lab in w.labs}
            with SpendGuard(1000.0, "regimes-fixture", cls.lout / "base.jsonl", project_cap=10000.0) as g:
                pilot.execute(lp, LOCKED_WORLD[0], "universal", make, g, cls.lout, "synthetic_fixture")
            cls.lplan, cls.lbase = B.build_plan("fixture", cls.lout)
            cls.locked = {}
            with guard(cls.lout, "branches.jsonl") as g:
                for k in BR.KINDS:
                    cls.locked[k] = B.execute(cls.lplan, cls.lbase, k, REFERENCE, g, cls.lout, "synthetic_fixture")
        BR.install(cls.plan["rules"]["protected"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def raw(self, kind):
        return _jsonl(self.runs[kind][1] / "raw_calls.jsonl")

    def states(self, kind):
        return [json.loads(r["state"]) for r in _jsonl(self.runs[kind][1] / "inputs.jsonl")]

    def test_parent_templates_are_unchanged_with_the_branch_texts_registered(self):
        """With every added condition and both added state fields removed, the template hash is the parent freeze's."""
        freeze = json.loads((Path(B.ROOT).parent / "netform/study/soi_frozen.json").read_text())

        def configs(node):
            if isinstance(node, dict):
                if isinstance(node.get("scientific"), dict) and "prompt_templates_sha256" in node["scientific"]:
                    yield node["scientific"]["prompt_templates_sha256"]
                for v in node.values():
                    yield from configs(v)
        want = set(configs(freeze))
        self.assertEqual(len(want), 1)
        added = set(R.IMPOSED) | {k for k in PR.COMMUNICATION if k.startswith("branch_")}
        self.assertEqual(added - set(R.IMPOSED), {"branch_ring", "branch_bonus", "branch_protected_self", "branch_protected_other"})
        strip = lambda d: {k: v for k, v in d.items() if k not in added}
        from netform.engine.world import sha256
        got = sha256(canonical({"TASK": PR.TASK, "COMMUNICATION": strip(PR.COMMUNICATION), "RESEARCH": PR.RESEARCH,
                                "PUBLICATION": strip(PR.PUBLICATION), "FINAL": strip(PR.FINAL), "REPAIR": PR.REPAIR,
                                "STATE_ORDER": [k for k in PR.STATE_ORDER if k not in BR.STATE_FIELDS],
                                "REPAIR_QUOTE_CHARS": PR.REPAIR_QUOTE_CHARS}))
        self.assertEqual({got}, want)
        self.assertEqual(PR.COMMUNICATION["imposed_all"], BR.BASE)            # the pilot's universal paragraph, untouched

    # ---- the derived audit --------------------------------------------------------------------
    def test_derived_audit_is_current_and_equals_the_parent_on_a_run_without_a_branch(self):
        self.assertEqual(BA.DERIVED.read_text(), BA.derive())
        self.assertEqual(BA.DERIVED.read_text().count("# PATCH"), 3)
        d = B.base_dir("fixture", self.out)
        m, ev = json.loads((d / "manifest.json").read_text()), events_of(d)
        inp, raw = _jsonl(d / "inputs.jsonl"), _jsonl(d / "raw_calls.jsonl")
        self.assertEqual(BA.ensure_derived().audit_events(m, ev, inp, raw), parent_audit.audit_events(m, ev, inp, raw))

    def test_all_branches_complete_and_audited(self):
        for group in (self.runs, self.locked):
            for kind, (c, d, cost, res, provs) in group.items():
                self.assertEqual((c.status, res["status"]), ("complete", "audited"), [x for x in res["checks"] if not x["ok"]])
                names = {x["check"] for x in res["checks"]}
                for n in ("branch_rule_is_the_plans", "branch_point_is_the_base_run", "schedule_follows_the_rule",
                          "ledgers_never_lose_records", "assigned_choices_are_the_rule", "bonus_is_recomputed", "score_excludes_bonus"):
                    self.assertIn(n, names)

    # ---- the branch point ---------------------------------------------------------------------
    def test_saved_rounds_are_the_base_runs_and_cost_nothing(self):
        base_raw = {(r["round"], r["phase"], r["lab"]): r for r in _jsonl(B.base_dir("fixture", self.out) / "raw_calls.jsonl")}
        for kind, (c, d, cost, res, provs) in self.runs.items():
            early = [r for r in self.raw(kind) if r["round"] <= BR.BRANCH_AFTER]
            self.assertEqual(len(early), 80)
            for r in early:
                b = base_raw[(r["round"], r["phase"], r["lab"])]
                self.assertEqual((r["system"], r["user"], r["text"], r["cost"]), (b["system"], b["user"], b["text"], 0.0))
            self.assertEqual(sum(p.replayed for p in provs.values()), 80)
            self.assertEqual(sum(p.inner.calls for p in provs.values()), sum(p.live for p in provs.values()))

    def test_branches_share_the_state_at_the_branch_point_and_every_potential_outcome(self):
        strip = lambda st: {k: v for k, v in st.items() if k not in ("condition", *BR.STATE_FIELDS)}
        at6 = {k: {s["lab"]: strip(s) for s in self.states(k) if s["round"] == 6 and s["phase"] == "research"} for k in BR.KINDS}
        for k in BR.KINDS:
            self.assertEqual(at6[k], at6["unchanged"], k)
            self.assertEqual(len(at6[k]), 8)
        seen, shared = {}, 0
        for k, (c, d, *_rest) in self.runs.items():
            for rec in c.records.values():
                key = (rec["origin_lab"], rec["generated_round"], rec["displayed_method"])
                if key in seen:
                    shared += 1
                    self.assertEqual(seen[key], rec["successes"])
                seen[key] = rec["successes"]
        self.assertGreater(shared, 300)
        self.assertNotEqual(u_by_round(self.runs["ring"][1]), u_by_round(self.runs["unchanged"][1]))   # the branches did diverge

    def test_a_base_with_a_repair_in_the_saved_rounds_is_refused(self):
        saved = dict(self.base["saved"])
        k = next(iter(saved))
        bad = dict(saved[k], attempt=1)
        w = B.base_world("fixture", self.base, 40)
        prov = B.BranchProvider(FakeProvider(pilot.ScriptedAgent(w.seed, "lab-01")), {**saved, k: bad}, self.plan["rules"]["unchanged"])
        from netform.runner.base import PreSubmitError
        with self.assertRaises(PreSubmitError):
            prov.complete("not the saved system text", "x", {"round": k[0], "phase": k[1], "lab": k[2], "attempt": 0})
        c = B.BranchCommunity(w, "x", "synthetic_fixture", self.plan["rules"]["unchanged"], log=False)
        tampered = {**saved, k: dict(saved[k], prompt_sha256="0" * 64)}
        with self.assertRaises(B.BranchError):
            B.drive_to_branch_point(c, tampered)

    # ---- ring -----------------------------------------------------------------------------------
    def test_ring_starts_with_the_round_7_delivery_and_ledgers_keep_everything(self):
        ring = self.plan["rules"]["ring"]["ring_sources"]
        ledgers = {}
        for s in self.states("ring"):
            lab, t = s["lab"], s["round"]
            want = [] if t == 1 else sorted(x for x in ring if x != lab) if t <= 6 else ring[lab]
            self.assertEqual(s["receiving_this_round_from"], want, (lab, t))
            now = {row[0] for row in s["ledger"]}
            self.assertLessEqual(ledgers.get(lab, set()), now)
            ledgers[lab] = now
            self.assertEqual("From round 7 your sources are changed" in PR.COMMUNICATION[s["condition"]], t >= 6)
        self.assertEqual(R.realized_density([e for e in events_of(self.runs["unchanged"][1])]), 1.0)

    # ---- protected exploration ------------------------------------------------------------------
    def test_protected_lab_is_the_keyed_draw_is_assigned_without_a_model_call_and_is_released(self):
        rule = self.plan["rules"]["protected"]
        c, d, cost, res, provs = self.runs["protected"]
        lab = rule["protected_lab"]
        self.assertEqual(lab, BR.protected_lab(c.world.seed, c.world.labs))
        self.assertEqual(self.base["round_counts"][rule["assigned_method"]], 0)
        chosen = {(e["payload"]["lab"], e["round"]): e["payload"]["displayed_method"] for e in events_of(d) if e["type"] == "experiment_chosen"}
        for t in range(6, 16):
            self.assertEqual(chosen[(lab, t)], rule["assigned_method"])
        self.assertEqual((provs[lab].assigned, sum(p.assigned for p in provs.values())), (10, 10))
        unchanged = {(r["round"], r["phase"], r["lab"]): r for r in self.raw("unchanged")}
        for r in self.raw("protected"):
            t, text = r["round"], r["system"]
            self.assertEqual("your lab's method is assigned by the institute" in text, r["lab"] == lab and 6 <= t <= 15)
            self.assertEqual(f"{lab} runs {rule['assigned_method']}" in text, r["lab"] != lab and 6 <= t <= 15)
            if t >= 16:                                   # the original instruction text again, word for word
                self.assertEqual(text, unchanged[(t, r["phase"], r["lab"])]["system"])
            if r["lab"] == lab and r["phase"] == "research" and 6 <= t <= 15:
                self.assertTrue(r["usage"]["institute_assignment"])
                self.assertIsNone(r["request_id"])
                self.assertEqual(r["cost"], 0.0)

    # ---- bonus ----------------------------------------------------------------------------------
    def test_bonus_rule_arithmetic(self):
        rule, labs = self.plan["rules"]["bonus"], [f"lab-{i:02d}" for i in range(1, 9)]
        a, b = PR.METHOD_LABELS

        def table(prev, now):
            return lambda lab, r: (prev if r == 9 else now)[labs.index(lab)]
        split = table([a] * 4 + [b] * 4, [a] * 8)
        self.assertEqual([BR.bonus_for(rule, split, labs, x, 10) for x in labs], [0] * 8)             # 4-4: no bonus
        lean = table([a] * 6 + [b] * 2, [b, b, b, a, a, a, a, b])
        self.assertEqual([BR.bonus_for(rule, lean, labs, x, 10) for x in labs], [1, 1, 1, 0, 0, 0, 0, 1])
        allk = table([a] * 8, [b] * 8)
        self.assertEqual(sum(BR.bonus_for(rule, allk, labs, x, 10) for x in labs), 8)                 # flat: not divided
        for t in (5, 16, 40):
            self.assertEqual(BR.bonus_for(rule, lambda lab, r: b if r == t else a, labs, "lab-01", t), 0)   # outside the window
        self.assertEqual(BR.bonus_for(self.plan["rules"]["unchanged"], allk, labs, "lab-01", 10), 0)

    def test_bonus_state_fields_text_and_score(self):
        c, d, *_ = self.runs["bonus"]
        ev = events_of(d)
        succ = {}
        total = 0
        for s in self.states("bonus"):
            t = s["round"]
            self.assertEqual("bonus_points" in s, t >= 6)
            self.assertEqual("last_round_method_counts" in s, 6 <= t <= 15)
            if "last_round_method_counts" in s:
                self.assertEqual(sum(s["last_round_method_counts"].values()), 8)
            self.assertEqual("This changes the objective stated above" in PR.COMMUNICATION[s["condition"]], t >= 6)
        final = {s["lab"]: s for s in self.states("bonus") if s["round"] == 40 and s["phase"] == "publication"}
        for e in ev:
            if e["type"] == "experiment_completed":
                lab = e["payload"]["record"]["origin_lab"]
                succ[lab] = succ.get(lab, 0) + e["payload"]["score_increment"]
        for lab, s in final.items():
            self.assertEqual(s["score"], succ[lab])                              # the score is successes only
            total += s["bonus_points"]
        self.assertGreater(total, 0)
        self.assertEqual(B.summary(self.out, "fixture", self.plan, "bonus")["bonus_points"], total)
        self.assertEqual(B.summary(self.out, "fixture", self.plan, "bonus")["experimental_successes"], sum(succ.values()))
        for k in ("unchanged", "ring", "protected"):
            self.assertTrue(all(not set(BR.STATE_FIELDS) & set(s) for s in self.states(k)))
        rec = next(r for r in self.raw("bonus") if r["round"] == 6 and r["phase"] == "research")
        self.assertIn('"bonus_points":0', rec["user"])
        self.assertIn('"last_round_method_counts":', rec["user"])

    # ---- tampering ------------------------------------------------------------------------------
    def test_tampering_is_caught(self):
        def failed(kind, ev=None, inp=None, raw=None):
            d = self.runs[kind][1]
            m = json.loads((d / "manifest.json").read_text())
            return {x["check"] for x in BA.branch_checks(m, ev or events_of(d), inp or _jsonl(d / "inputs.jsonl"),
                                                         raw or _jsonl(d / "raw_calls.jsonl"), self.base) if not x["ok"]}
        for k in BR.KINDS:
            self.assertEqual(failed(k), set())
        ev = events_of(self.runs["ring"][1])                                    # a ring schedule that names a third lab
        e = next(x for x in ev if x["type"] == "sources_selected" and x["round"] == 8)
        other = next(x for x in sorted(self.plan["rules"]["ring"]["ring_sources"]) if x != e["payload"]["receiver"] and x not in e["payload"]["source_ids"])
        e["payload"]["source_ids"] = sorted(e["payload"]["source_ids"] + [other])
        self.assertIn("schedule_follows_the_rule", failed("ring", ev=ev))
        ev = events_of(self.runs["ring"][1])                                    # the ring applied one round early
        for e in ev:
            if e["type"] == "sources_selected" and e["round"] == 5:
                e["payload"]["source_ids"] = self.plan["rules"]["ring"]["ring_sources"][e["payload"]["receiver"]]
        self.assertIn("schedule_follows_the_rule", failed("ring", ev=ev))
        inp = _jsonl(self.runs["bonus"][1] / "inputs.jsonl")                    # a bonus point that was not earned
        row = next(x for x in inp if x["round"] == 9)
        st = json.loads(row["state"])
        st["bonus_points"] += 1
        row["state"] = canonical(st)
        self.assertIn("bonus_is_recomputed", failed("bonus", inp=inp))
        inp = _jsonl(self.runs["bonus"][1] / "inputs.jsonl")                    # a bonus folded into the score
        row = next(x for x in inp if x["round"] == 9)
        st = json.loads(row["state"])
        st["score"] += 1
        row["state"] = canonical(st)
        self.assertIn("score_excludes_bonus", failed("bonus", inp=inp))
        lab = self.plan["rules"]["protected"]["protected_lab"]
        ev = events_of(self.runs["protected"][1])                               # the protected lab off its assignment
        e = next(x for x in ev if x["type"] == "experiment_chosen" and x["round"] == 9 and x["payload"]["lab"] == lab)
        e["payload"]["displayed_method"] = next(m for m in PR.METHOD_LABELS if m != e["payload"]["displayed_method"])
        self.assertIn("assigned_choices_are_the_rule", failed("protected", ev=ev))
        raw = _jsonl(self.runs["protected"][1] / "raw_calls.jsonl")             # an assigned round answered by a model
        rec = next(x for x in raw if x["key"] == f"r09:research:{lab}")
        rec["usage"].pop("institute_assignment")
        self.assertIn("assigned_choices_are_the_rule", failed("protected", raw=raw))
        raw = _jsonl(self.runs["unchanged"][1] / "raw_calls.jsonl")             # a saved round with a different reply
        raw[3]["text"] = raw[3]["text"] + " "
        self.assertIn("branch_point_is_the_base_run", failed("unchanged", raw=raw))
        ev = events_of(self.runs["protected"][1])                               # a rule that is not the seed's
        ev[0]["payload"]["study"]["branch_rule"]["protected_lab"] = next(x for x in sorted(self.plan["model_slots"]) if x != lab)
        self.assertIn("branch_rule_is_the_plans", failed("protected", ev=ev))

    # ---- the posterior-greedy reference, through the engine ---------------------------------------
    def test_reference_locked_base_and_its_branches(self):
        self.assertEqual(u_by_round(pilot.row_dir(self.lout, "fixture", LOCKED_WORLD[0], "universal"))[2:5], [0, 0, 0])
        self.assertEqual(self.lbase["round_counts"][LOCKED_WORLD[1]], 0)
        u = {k: u_by_round(v[1]) for k, v in self.locked.items()}
        self.assertEqual(u["unchanged"][5:], [0] * 35)                           # nothing restarts it
        self.assertEqual(u["ring"][5:], [0] * 35)                                # a sparse network creates no experiment
        self.assertEqual(u["bonus"][5:15], [8, 0, 8, 0, 8, 0, 8, 0, 8, 0])       # synchronized alternation in the window
        rule = self.lplan["rules"]["protected"]
        d = self.locked["protected"][1]
        ev = events_of(d)
        label = LOCKED_WORLD[1]
        joined = 0
        for r in research_ledgers(ev):                                           # feedback: the others join exactly when favourable
            if r["round"] < 6:
                continue
            s = sum(x["successes"] for x in r["ledger"] if x["displayed_method"] == label)
            n = sum(x["trials"] for x in r["ledger"] if x["displayed_method"] == label)
            if r["lab"] == rule["protected_lab"] and r["round"] <= 15:
                self.assertEqual(r["choice"], label)
            else:
                self.assertEqual(r["choice"] == label, 2 * s - n >= 0, (r["lab"], r["round"], s, n))
                joined += r["choice"] == label
        self.assertGreaterEqual(min(u["protected"][5:15]), 1)
        self.assertEqual(sum(u["protected"][5:15]) * 10, 100 + 10 * sum(1 for r in research_ledgers(ev) if 6 <= r["round"] <= 15
                         and r["lab"] != rule["protected_lab"] and r["choice"] == label))

    def test_reference_monte_carlo(self):
        res = B.reference_monte_carlo(60_000, seed=7)
        b, p = res["bonus"], res["protected"]
        self.assertEqual((b["min_B_trials_in_window"], b["max_B_trials_in_window"]), (400, 400))
        self.assertAlmostEqual(b["evidence_favourable_at_withdrawal"], 0.48, delta=0.02)       # the fixed 400-trial figure
        self.assertEqual(p["min_B_trials_in_window"], 100)
        self.assertGreater(p["mean_B_trials_in_window"], 100)                                   # others can join
        self.assertGreaterEqual(p["evidence_favourable_at_some_decision_by_round_15"], p["evidence_favourable_at_withdrawal"] - 0.02)
        self.assertGreater(p["evidence_favourable_at_withdrawal"], 0.03)
        self.assertLess(p["evidence_favourable_at_withdrawal"], 0.12)

    # ---- stages, report, smoke ------------------------------------------------------------------
    def test_stage_refusals_come_before_the_ledger_is_opened(self):
        out = Path(self.tmp.name) / "stage"
        B.ensure_fixture_base(out)
        plan, base = B.build_plan("fixture", out)
        w = B.base_world("fixture", base, 40)
        from netform.runner.config import build_config
        cfg = lambda k: build_config(w, {lab: B.BranchProvider(p, base["saved"], plan["rules"][k]) for lab, p in B.SCRIPTED(w).items()})
        freeze = {"plan": plan, "configs": {k: {"scientific_id": cfg(k)["scientific_id"]} for k in BR.KINDS}}
        touched = []

        def no_guard():
            touched.append("guard")
            raise AssertionError("the spend guard was opened")
        args = (1000.0, 10000.0, 5.0, "synthetic_fixture")
        with self.assertRaises(SystemExit):                                    # a later branch before the first has run
            B.run_stage(freeze, 2, 2, out, no_guard, B.SCRIPTED, *args)
        with self.assertRaises(SystemExit):                                    # a plan that is not the frozen one
            B.run_stage({**freeze, "plan": {**plan, "plan_hash": "0" * 64}}, 1, 1, out, no_guard, B.SCRIPTED, *args)
        self.assertEqual(touched, [])
        wrong = {**freeze, "configs": {k: {"scientific_id": "x"} for k in BR.KINDS}}
        with guard(out, "stage.jsonl") as g:
            with self.assertRaises(B.BranchError):                             # a configuration that is not the frozen one
                B.execute(plan, base, plan["rows"][0]["branch"], B.SCRIPTED, g, out, "synthetic_fixture", gate=B.frozen_gate(wrong))
        self.assertFalse((out / "stage.jsonl").exists())
        self.assertEqual(B.run_stage(freeze, 1, 1, out, lambda: guard(out, "stage.jsonl"), B.SCRIPTED, *args, log=lambda *a, **k: None), 0)
        with self.assertRaises(B.BranchError):                                 # a branch is not run twice
            with guard(out, "stage.jsonl") as g:
                B.execute(plan, base, plan["rows"][0]["branch"], B.SCRIPTED, g, out, "synthetic_fixture")
        import argparse
        (out / "rescue_fixture_plan.json").write_text(json.dumps(plan))
        with contextlib.redirect_stdout(io.StringIO()):
            rows = B.cmd_report(argparse.Namespace(phase="fixture", out=str(out)))
        doc = json.loads((out / "fixture" / "rescue_report.json").read_text())
        self.assertEqual((doc["scheduled"], len(doc["branches"]), len(rows)), (4, 4, 4))
        self.assertEqual(sorted(x["status"] for x in doc["branches"]), ["complete", "not started", "not started", "not started"])
        for x in doc["branches"]:
            if x["status"] == "not started":
                self.assertEqual((x["class_at_round_40"], x["experimental_successes"], x["bonus_points"]), ("not ascertained", None, None))

    def test_smoke_sends_one_fixture_request_per_model_and_never_a_second(self):
        out = Path(self.tmp.name) / "smoke"
        every = []

        def make(w):
            provs = B.SCRIPTED(w)
            every.extend(provs.values())
            return provs
        buf = io.StringIO()
        with guard(out, "smoke.jsonl") as g, contextlib.redirect_stdout(buf):
            B.smoke_stage(make, g, self.out, out)
            first = sum(p.calls for p in every)
            B.smoke_stage(make, g, self.out, out)
            self.assertEqual((first, sum(p.calls for p in every), g.unresolved()), (2, 2, []))
            self.assertEqual(sum(1 for e in g.entries.values() if e["state"] == "charged"), 2)
        for fam in ("sonnet", "terra"):
            rec = _jsonl(out / "rescue_smoke" / fam / "smoke_calls.jsonl")
            self.assertEqual(len(rec), 1)
            self.assertIn("This changes the objective stated above", rec[0]["system"])
            self.assertIn('"last_round_method_counts":', rec[0]["user"])
            self.assertEqual(rec[0]["round"], 6)
            ex = json.loads((out / "rescue_smoke" / fam / "execution.json").read_text())
            self.assertEqual(ex["seed_namespace"], R.FIXTURE_NAMESPACE)


if __name__ == "__main__":
    unittest.main()
