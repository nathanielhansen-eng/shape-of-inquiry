"""Runner tests, organised by the acceptance criteria of spec section 16. No network, no model calls.

    cd testbed/swarm && ../../.venv/bin/python -m unittest netform.tests.test_netform -v
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from netform.agents import prompts
from netform.agents.fake import FakeProvider
from netform.analysis.audit import audit_events, audit_run
from netform.analysis.metrics import (CohortError, clopper_pearson, cohort, endpoint_bounds, jaccard, paired_bootstrap,
                                      paired_comparison, run_metrics)
from netform.contracts.validate import validate_manifest, validate_run
from netform.engine.bayes import evidence_balance, posterior_better
from netform.engine.community import MAX_ERROR_CHARS, MAX_ERRORS, Community, EngineError
from netform.engine.world import NAMESPACES, Protocol, World, label_for, sha256
from netform.export.build_replay import build, export_run
from netform.runner import config as cfgmod
from netform.runner import feasibility
from netform.runner.base import UNAVAILABLE, AmbiguousError, PreSubmitError, ProviderResult
from netform.runner import journal
from netform.runner.config import (ConfigMismatch, ExecutionMismatch, FreezeError, build_config, check_freeze,
                                   read_execution, write_freeze)
from netform.runner.journal import JournalCorrupt
from netform.runner.run import (SYN_FAMILIES, ResumeMismatch, events_text, make_agents, run_direct, run_provider, smoke,
                                write_run)
from netform.runner.spend import BudgetStop, LedgerIntegrityError, LedgerLocked, SpendGuard, UnresolvedLiability

SCI = ("archive_generated", "experiment_chosen", "experiment_completed", "post_published", "notebook_updated",
       "sources_selected", "post_delivered", "record_delivered", "round_completed", "run_completed")


def world(i=5, **kw):
    return World(Protocol(**kw), "fixture", i, SYN_FAMILIES)


def direct(i=5, kind="synthetic", **kw):
    w = world(i, **kw)
    return run_direct(Community(w, f"t-{i}", "synthetic_fixture"), make_agents(kind, w))


class SimulatedCrash(BaseException):
    """Stands in for the process dying. Not an Exception, so nothing in the runner can swallow it."""


def crash_at(point, key):
    def hook(p, k):
        if p == point and k == key:
            raise SimulatedCrash(f"{point} {key}")
    return hook


def provider_run(tmp, i=5, faults=None, delay=None, cap=100, stop_after=None, name="p", hook=None, agents=None,
                 effort="none", model="fake-provider", max_out=2000, project_cap=500, ledger=None, **kw):
    """Returns (community, providers, known cost, ledger summary). The ledger lives beside the run."""
    w = world(i, **kw)
    agents = agents or make_agents("synthetic", w)
    provs = {lab: FakeProvider(agents[lab], faults, delay, max_out, effort, model) for lab in w.labs}
    c = Community(w, f"t-{i}", "synthetic_fixture")
    with SpendGuard(cap, "test", ledger or Path(tmp) / f"{name}.ledger.jsonl", project_cap) as g:
        try:
            cost = run_provider(c, provs, Path(tmp) / name, g, stop_after=stop_after, hook=hook)
        finally:
            provider_run.last = (provs, g.summary())
        return c, provs, cost, g.summary()


def calls(provs):
    return sum(p.calls for p in provs.values())


def science(events):
    out = []
    for e in events:
        if e["type"] in SCI:
            p = dict(e["payload"])
            p.pop("model_request_id", None)
            p.pop("cost_usd", None)
            out.append((e["round"], e["phase"], e["type"], json.dumps(p, sort_keys=True)))
    return out


class Criterion1_OutcomeStreams(unittest.TestCase):
    def test_potential_outcomes_do_not_depend_on_condition_contacts_or_agents(self):
        runs = [direct(5), direct(5, condition="random_sources"), direct(5, "baseline-none"), direct(5, "baseline-all")]
        seen = {}
        for c in runs:
            for rid, rec in c.records.items():
                key = (rid, rec["displayed_method"])
                self.assertEqual(seen.setdefault(key, rec["successes"]), rec["successes"], rid)
        self.assertGreater(len(seen), 200)

    def test_rerun_is_identical_and_seeds_differ(self):
        self.assertEqual(events_text(direct(5).events), events_text(direct(5).events))
        self.assertNotEqual(science(direct(5).events), science(direct(6).events))

    def test_archive_and_experiment_streams_are_separate(self):
        w = world(5)
        arch = [w.trial("lab-01", "archive", "U", i) for i in range(10)]
        self.assertTrue(any(arch != [w.trial("lab-01", t, "U", i) for i in range(10)] for t in range(1, 6)))

    def test_namespaces_disjoint_labels_balanced_slots_balanced(self):
        bases = sorted(NAMESPACES.values())
        self.assertTrue(all(b - a >= 1_000_000 for a, b in zip(bases, bases[1:])))
        labels = [label_for("core", i) for i in range(1, 21)]
        self.assertEqual(labels.count("Method A"), 10)
        for i in range(1, 21):
            w = World(Protocol(), "dev", i, ["terra"] * 4 + ["sonnet"] * 4)
            self.assertEqual(sorted(w.family.values()).count("terra"), 4)
            w2 = World(Protocol(condition="random_sources"), "dev", i, ["sonnet"] * 4 + ["terra"] * 4)
            self.assertEqual(w.family, w2.family)          # same population assignment in both conditions
            self.assertEqual(w.directory, w2.directory)
        firsts = {World(Protocol(), "dev", i, SYN_FAMILIES).directory["lab-01"][0] for i in range(1, 40)}
        self.assertGreater(len(firsts), 4)                 # directory order really varies

    def test_rates(self):
        w = World(Protocol(delta=0.1), "feasibility", 1)
        n = sum(w.successes(f"lab-{i:02d}", t, "U") for i in range(1, 9) for t in range(1, 500))
        self.assertAlmostEqual(n / (8 * 499 * 10), 0.6, delta=0.01)
        n = sum(w.successes(f"lab-{i:02d}", t, "K") for i in range(1, 9) for t in range(1, 500))
        self.assertAlmostEqual(n / (8 * 499 * 10), 0.5, delta=0.01)


class Criterion2_Privacy(unittest.TestCase):
    def test_no_reading_means_only_own_records(self):
        c = direct(5, "baseline-none")
        for row in c.inputs_log:
            st = json.loads(row["state"])
            self.assertTrue(all(r[1] == row["lab"] for r in st["ledger"]))
            self.assertEqual(st["inbox"], [])

    def test_every_foreign_record_has_a_logged_delivery(self):
        c = direct(5)
        arrived = {}
        for e in c.events:
            if e["type"] == "record_delivered":
                arrived.setdefault((e["payload"]["receiver"], e["payload"]["record_id"]), e["sequence"])
        by_id = {e["event_id"]: e for e in c.events}
        n = 0
        for row in c.inputs_log:
            for r in json.loads(row["state"])["ledger"]:
                if r[1] != row["lab"]:
                    n += 1
                    self.assertLess(arrived[(row["lab"], r[0])], by_id[row["event_id"]]["sequence"])
        self.assertGreater(n, 1000)

    def test_state_has_no_observer_fields(self):
        c = direct(5)
        text = c.inputs_log[-1]["state"]
        for word in ("synthetic-A", "model", "better", "internal", "score\":{", "family"):
            self.assertNotIn(word, text)
        st = json.loads(text)
        self.assertNotIn("actual_state", json.dumps(st))


class Criterion3_PhaseBarriers(unittest.TestCase):
    def test_adversarial_delays_change_nothing(self):
        def slow(meta):     # the labs that sort first answer last, differently each round
            return random.Random(f"{meta['lab']}{meta['round']}{meta['phase']}").random() * 0.004 + (
                0.004 if meta["lab"] < "lab-04" else 0)
        with tempfile.TemporaryDirectory() as tmp:
            a, _, _, _ = provider_run(tmp, name="fast")
            b, _, _, _ = provider_run(tmp, name="slow", delay=slow)
            self.assertEqual(events_text(a.events), events_text(b.events))
            self.assertEqual(science(a.events), science(direct(5).events))    # and equals the in-process run

    def test_inputs_precede_every_event_of_their_phase(self):
        c = direct(5)
        for t in range(1, 21):
            ev = [e for e in c.events if e["round"] == t]
            last_in = max(e["sequence"] for e in ev if e["type"] == "input_committed" and e["phase"] == "research")
            self.assertLess(last_in, min(e["sequence"] for e in ev if e["type"] == "experiment_chosen"))
            last_pub = max(e["sequence"] for e in ev if e["type"] == "input_committed" and e["phase"] == "publication")
            self.assertLess(last_pub, min(e["sequence"] for e in ev if e["type"] == "post_published"))
        # one round to travel one hop: a record generated in round t reaches nobody else before t+1
        for e in c.events:
            if e["type"] == "record_delivered":
                self.assertGreater(e["payload"]["arrival_round"], c.records[e["payload"]["record_id"]]["generated_round"])


class Criterion4_InvalidActions(unittest.TestCase):
    def setUp(self):
        w = world(5)
        self.c = Community(w, "t", "synthetic_fixture")
        self.c.deliver(1)
        self.c.inputs(1, "research")
        self.c.commit_research(1, {lab: {"experiment": "Method A"} for lab in w.labs})
        self.own = self.c.labs["lab-01"].own[-1]
        self.other = self.c.labs["lab-02"].own[-1]

    def bad(self, **kw):
        resp = {"post": {"body": "", "attachment_ids": []}, "read_next": [], "notebook": ""}
        resp.update(kw)
        ok, errs = self.c.validate_publication("lab-01", resp)
        self.assertIsNone(ok)
        return " ".join(errs)

    def test_rejections(self):
        self.assertIn("own feed", self.bad(read_next=["lab-01"]))
        self.assertIn("not a lab", self.bad(read_next=["lab-99"]))
        self.assertIn("must not repeat", self.bad(read_next=["lab-02", "lab-02"]))
        self.assertIn("not a record in your evidence ledger", self.bad(post={"body": "", "attachment_ids": ["made-up"]}))
        self.assertIn("not a record in your evidence ledger", self.bad(post={"body": "", "attachment_ids": [self.other]}))
        self.assertIn("limit is 4", self.bad(post={"body": "", "attachment_ids": [self.own] * 5}))
        self.assertIn("101 words", self.bad(post={"body": "w " * 101, "attachment_ids": []}))
        self.assertIn("201 words", self.bad(notebook="w " * 201))
        self.assertIn("unexpected field", self.bad(experiment="Method A"))
        self.assertIn("unexpected field", self.bad(number_of_sources=3))
        self.assertIn('"post" must be', self.bad(post={"body": "", "attachment_ids": [], "successes": 10}))
        ok, errs = self.c.validate_research({"experiment": "Method C"})
        self.assertTrue(errs)
        self.assertTrue(self.c.validate_research({"experiment": "Method A", "read_next": []})[1])

    def test_engine_refuses_to_commit_invalid_actions(self):
        resp = {lab: {"post": {"body": "", "attachment_ids": []}, "read_next": [], "notebook": ""} for lab in self.c.world.labs}
        resp["lab-03"]["read_next"] = ["lab-03"]
        n = len(self.c.events)
        with self.assertRaises(EngineError):
            self.c.commit_publication(1, resp)
        self.assertEqual(len(self.c.events), n)        # nothing was committed for any lab

    def test_final_round_requires_empty_selection(self):
        c = direct(5)
        self.assertTrue(all(not e["payload"]["source_ids"] for e in c.events
                            if e["type"] == "sources_selected" and e["round"] == 20))
        w = world(5)
        c2 = run_direct(Community(w, "t", "synthetic_fixture"), make_agents("synthetic", w), until=19)
        c2.deliver(20)
        c2.inputs(20, "research")
        c2.commit_research(20, {lab: {"experiment": "Method A"} for lab in w.labs})
        _, errs = c2.validate_publication("lab-01", {"post": {"body": "", "attachment_ids": []},
                                                     "read_next": ["lab-02"], "notebook": ""})
        self.assertIn("final round", " ".join(errs))

    def test_attachments_cannot_be_edited(self):
        c = direct(5)
        for e in c.events:
            if e["type"] == "experiment_completed":
                rec = e["payload"]["record"]
                self.assertEqual(rec["successes"], c.world.successes(rec["origin_lab"], rec["generated_round"],
                                                                     c.world.internal(rec["displayed_method"])))
        for row in c.inputs_log[-8:]:
            for r in json.loads(row["state"])["ledger"]:
                self.assertEqual(c.records[r[0]]["successes"], r[4])

    def test_audit_catches_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = direct(5)
            m = write_run(c, Path(tmp) / "r")
            base = [json.loads(x) for x in events_text(c.events).splitlines()]
            self.assertEqual(audit_events(m, base, c.inputs_log)["status"], "audited")
            self.assertEqual(audit_events(m, base)["status"], "partial")      # without the stored states: not a full audit

            def failed(mutate):
                ev = json.loads(json.dumps(base))
                mutate(ev)
                return {x["check"] for x in audit_events(m, ev, c.inputs_log)["checks"] if not x["ok"]}
            first = lambda ev, typ, cond=lambda e: True: next(e for e in ev if e["type"] == typ and cond(e))

            def edit_outcome(ev):
                first(ev, "experiment_completed")["payload"]["record"]["successes"] = 11
            self.assertIn("outcomes_regenerate_from_seed", failed(edit_outcome))

            def leak(ev):       # a record appears in an input without any delivery
                e = first(ev, "input_committed", lambda e: e["round"] == 2)
                e["payload"]["supplied_record_ids"].append("world-0005:lab-08:experiment-01")
                e["payload"]["supplied_record_ids"].sort()
            self.assertIn("inputs_contain_only_visible_records", failed(leak))

            def unselected(ev):  # a delivery on a feed nobody selected
                e = first(ev, "post_delivered")
                others = [l for l in c.world.labs if l not in (e["payload"]["receiver"],)]
                sel = first(ev, "sources_selected", lambda s: s["payload"]["receiver"] == e["payload"]["receiver"]
                            and s["round"] == e["round"] - 1)
                sel["payload"]["source_ids"] = [x for x in sel["payload"]["source_ids"] if x != e["payload"]["source"]]
            self.assertIn("deliveries_follow_selected_feeds", failed(unselected))

            def self_contact(ev):
                e = first(ev, "sources_selected", lambda s: s["round"] == 3)
                e["payload"]["source_ids"] = [e["payload"]["receiver"]]
            self.assertIn("source_selection_rules", failed(self_contact))

            def future(ev):      # a research input moved after the round's choices
                i = next(k for k, e in enumerate(ev) if e["type"] == "input_committed" and e["round"] == 4)
                j = next(k for k, e in enumerate(ev) if e["type"] == "experiment_completed" and e["round"] == 4)
                ev[i]["sequence"], ev[j]["sequence"] = ev[j]["sequence"], ev[i]["sequence"]
            self.assertIn("phase_barriers", failed(future))

            def invented_attachment(ev):
                e = first(ev, "post_published", lambda p: p["round"] == 1)
                e["payload"]["attachment_ids"] = ["world-0005:lab-08:experiment-01"] if e["payload"]["author"] != "lab-08" else ["world-0005:lab-07:experiment-01"]
            self.assertIn("attachments_were_available_to_author", failed(invented_attachment))

            def score(ev):
                first(ev, "experiment_completed", lambda e: e["round"] == 9)["payload"]["cumulative_score"] += 1
            self.assertIn("scores_recompute", failed(score))


class Criterion5_Duplicates(unittest.TestCase):
    def test_repeat_arrival_is_two_provenance_events_one_observation(self):
        w = world(5)
        c = Community(w, "t", "synthetic_fixture")
        arch = c.labs["lab-01"].own[0]

        def round_(t):
            c.deliver(t)
            c.inputs(t, "research")
            c.commit_research(t, {lab: {"experiment": w.k_label} for lab in w.labs})
            c.inputs(t, "publication")
            resp = {lab: {"post": {"body": "", "attachment_ids": []}, "read_next": [], "notebook": ""} for lab in w.labs}
            resp["lab-01"]["post"]["attachment_ids"] = [arch]
            resp["lab-03"]["post"]["attachment_ids"] = [arch] if arch in c.labs["lab-03"].ledger else []
            resp["lab-02"]["read_next"] = ["lab-01", "lab-03"]
            resp["lab-03"]["read_next"] = ["lab-01"]
            c.commit_publication(t, resp)
        for t in (1, 2, 3, 4):
            round_(t)
        arr = [e["payload"] for e in c.events if e["type"] == "record_delivered" and e["payload"]["receiver"] == "lab-02"
               and e["payload"]["record_id"] == arch]
        self.assertEqual([a["arrival"] for a in arr[:2]], ["first", "repeated"])
        self.assertGreaterEqual(len(arr), 4)                         # direct copies and forwarded copies both logged
        self.assertTrue(any(a["immediate_sender"] == "lab-03" for a in arr))   # forwarded copy keeps id and origin
        self.assertTrue(all(a["origin_lab"] == "lab-01" for a in arr))
        L = c.labs["lab-02"]
        self.assertEqual(sum(1 for r in L.rows if r[0] == arch), 1)
        self.assertEqual(L.totals[w.u_label]["trials"], 10 + 10)     # own archive + lab-01's archive, once

    def test_tied_first_arrivals_are_marked_as_ties(self):
        c = direct(42)
        ties = [e["payload"] for e in c.events if e["type"] == "record_delivered" and e["payload"]["tied_first_arrivals"] > 1]
        self.assertTrue(ties)
        self.assertTrue(all(t["arrival"] == "first" for t in ties))


class Loud:
    """Writes the largest text the rules allow, in a chosen character, and reads everyone."""

    def __init__(self, ch):
        self.ch = ch

    def research(self, st):
        return {"experiment": st["task"]["uncertain_method"]}

    def publication(self, st):
        lim = st["limits"]
        ids = [r[0] for r in st["ledger"]][-lim["max_attachments"]:]
        out = {"post": {"body": self.ch * lim["post_chars"], "attachment_ids": ids},
               "notebook": self.ch * lim["notebook_chars"]}
        final = st["experiments_remaining"] == 0
        if st["condition"] == "random_sources":
            out["number_of_sources"] = 0 if final else len(st["directory"])
        else:
            out["read_next"] = [] if final else list(st["directory"])
        return out


class Finding4_CapacityEnvelope(unittest.TestCase):
    """Criterion 6: seven maximum posts and the worst ledger fit, as a bound and not an example."""

    def setUp(self):
        self.env = prompts.capacity_envelope(Protocol())

    def test_envelope_fits_the_context_budget(self):
        self.assertTrue(self.env["fits"])
        self.assertLess(self.env["max_input_tokens_bound"], prompts.CONTEXT_BUDGET_TOKENS)
        self.assertGreater(self.env["max_request_bytes"], 60_000)      # not the old 29,679-character example

    def test_long_unbroken_strings_are_bounded_by_characters_not_words(self):
        w = world(5)
        c = Community(w, "t", "synthetic_fixture")
        c.deliver(1)
        c.inputs(1, "research")
        c.commit_research(1, {lab: {"experiment": "Method A"} for lab in w.labs})

        def errs(body="", note=""):
            return " ".join(c.validate_publication("lab-01", {"post": {"body": body, "attachment_ids": []},
                                                               "read_next": [], "notebook": note})[1])
        self.assertIn("1001 characters", errs(body="x" * 1001))         # one "word", far too long
        self.assertIn("400000 characters", errs(body="x" * 400_000))
        self.assertIn("2001 characters", errs(note="y" * 2001))
        self.assertEqual(errs(body="x" * 1000, note="y" * 2000), "")
        self.assertEqual(errs(body="\U0001F9EA" * 1000, note="\u00e9" * 2000), "")   # limits count characters, not bytes
        self.assertIn("1001 characters", errs(body="\U0001F9EA" * 1001))
        self.assertIn("not valid Unicode", errs(body="bad \ud800 surrogate"))
        self.assertIn("101 words", errs(body="w " * 101))               # the word limit still applies

    def test_validation_messages_are_bounded(self):
        w = world(5)
        c = Community(w, "t", "synthetic_fixture")
        c.deliver(1)
        c.inputs(1, "research")
        c.commit_research(1, {lab: {"experiment": "Method A"} for lab in w.labs})
        _, errs = c.validate_publication("lab-01", {"post": {"body": "", "attachment_ids": ["z" * 5000] * 3 + [str(i) * 900 for i in range(40)]},
                                                     "read_next": ["q" * 9000], "notebook": "", "x" * 7000: 1})
        self.assertLessEqual(len(errs), MAX_ERRORS + 1)
        self.assertTrue(all(len(e) <= MAX_ERROR_CHARS for e in errs))

    def test_every_request_of_maximal_communities_is_inside_the_envelope(self):
        bound = self.env["max_request_bytes"]
        biggest = 0
        for ch in (prompts.WORST_CHAR, "\U0001F9EA", '"', "\\", "m"):       # control, astral, escaped, plain
            for cond in ("chosen_sources", "random_sources"):
                w = world(5, condition=cond)
                faults = {(20, "publication", "lab-01"): ["schema"], (20, "research", "lab-02"): ["nojson"],
                          (19, "publication", "lab-03"): ["schema"]}
                with tempfile.TemporaryDirectory() as tmp:
                    c, provs, _, _ = provider_run(tmp, agents={lab: Loud(ch) for lab in w.labs}, faults=faults,
                                                  max_out=200_000, condition=cond)
                    self.assertEqual(c.status, "complete")
                    raw = [json.loads(x) for x in (Path(tmp) / "p" / "raw_calls.jsonl").read_text().splitlines()]
                self.assertEqual(sum(r["purpose"] == "repair" for r in raw), 3)
                last = [json.loads(r["state"]) for r in c.inputs_log if r["round"] == 20 and r["phase"] == "publication"]
                for st in last:                                           # nothing dropped or truncated
                    self.assertEqual(len(st["inbox"]), 7)
                    self.assertTrue(all(m["body"] == ch * 1000 and len(m["attachment_ids"]) == 4 for m in st["inbox"]))
                    self.assertEqual(st["notebook"], ch * 2000)
                for r in raw:
                    n = prompts.request_bytes(r["system"], r["user"])
                    biggest = max(biggest, n)
                    self.assertLessEqual(n, bound)
                    self.assertLessEqual(r["cost"], r["reserved_usd"])   # the reservation really is an upper bound
        self.assertGreater(biggest, 0.75 * bound)                        # and the bound is not wildly loose

    def test_a_repair_quotes_a_bounded_part_of_the_rejected_reply(self):
        text = prompts.repair_prompt("STATE: {}", "r" * 50_000, ["e"])
        self.assertLess(len(text), prompts.REPAIR_QUOTE_CHARS + 600)
        self.assertIn("50000-character reply is not shown", text)

    def test_limits_are_stated_to_the_agents(self):
        c = direct(5)
        st = json.loads(c.inputs_log[-1]["state"])
        sp = prompts.system_prompt(st)
        self.assertIn("at most 100 words and 1000 characters", sp)
        self.assertIn("at most 200 words and 2000 characters", sp)


class Criterion7_RecomputeAndResume(unittest.TestCase):
    def test_resume_does_not_rebill_and_reproduces_the_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole, provs, cost, _ = provider_run(tmp, name="whole")
            self.assertEqual(calls(provs), 320)
            part, p1, _, _ = provider_run(tmp, name="split", stop_after=7)
            self.assertEqual(calls(p1), 7 * 16)
            resumed, p2, cost2, led = provider_run(tmp, name="split")
            self.assertEqual(calls(p2), 13 * 16)                 # only the rounds not yet answered
            self.assertEqual(events_text(resumed.events), events_text(whole.events))
            self.assertAlmostEqual(cost, cost2, places=9)
            self.assertAlmostEqual(led["known_charges_usd"], cost, places=9)
            again, p3, _, _ = provider_run(tmp, name="split")    # resuming a finished run calls nobody
            self.assertEqual(calls(p3), 0)

    def test_fixture_run_passes_audit_from_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = direct(5)
            write_run(c, Path(tmp) / "r")
            r = audit_run(Path(tmp) / "r")
            self.assertEqual(r["status"], "audited", [x for x in r["checks"] if not x["ok"]])
            self.assertGreaterEqual(len(r["checks"]), 20)


class Finding1_Spending(unittest.TestCase):
    """Criterion 8, rewritten for the review: durable, conservative, single-authority accounting."""

    def test_caps_count_outstanding_reservations(self):
        with tempfile.TemporaryDirectory() as tmp, SpendGuard(1.0, "test", Path(tmp) / "l.jsonl") as g:
            g.reserve("a", 0.6)
            with self.assertRaises(BudgetStop):
                g.reserve("b", 0.5)
            self.assertIsNone(g.state("b"))                      # a refused request leaves no trace
            g.settle("a", "charged", 0.2)
            g.reserve("c", 0.7)
            with self.assertRaises(BudgetStop):
                g.reserve("d", 0.2)

    def test_one_authority_per_ledger_in_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            with SpendGuard(10, "development", led, project_cap=1.0) as g:
                g.reserve("a", 0.75)
                with self.assertRaises(LedgerLocked):            # the review's two-guard reproduction is refused
                    SpendGuard(10, "core", led, project_cap=1.0)
            with SpendGuard(10, "core", led, project_cap=1.0) as g2:   # and a later guard sees the liability
                self.assertAlmostEqual(g2.project_liability, 0.75)
                self.assertEqual(g2.allocation_liability, 0.0)
                with self.assertRaises(BudgetStop):
                    g2.reserve("b", 0.75)
            with self.assertRaises(ValueError):
                SpendGuard(10, "test", None)

    def test_two_processes_cannot_both_spend(self):
        code = ("import sys\nfrom netform.runner.spend import SpendGuard, LedgerLocked, BudgetStop\n"
                "try:\n    g = SpendGuard(10, sys.argv[2], sys.argv[1], project_cap=1.0)\n"
                "except LedgerLocked:\n    sys.exit(3)\n"
                "try:\n    g.reserve(sys.argv[3], 0.75)\nexcept BudgetStop:\n    sys.exit(4)\nsys.exit(0)\n")
        run = lambda led, alloc, rid: subprocess.run([sys.executable, "-c", code, str(led), alloc, rid],
                                                     cwd=Path(__file__).resolve().parents[2]).returncode
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            with SpendGuard(10, "development", led, project_cap=1.0) as g:
                self.assertEqual(run(led, "core", "x"), 3)       # refused outright while a runner holds the ledger
                g.reserve("a", 0.75)
            self.assertEqual(run(led, "core", "x"), 4)           # afterwards: combined authorizations stay under the cap
            self.assertEqual(run(led, "core2", "y"), 4)
            with SpendGuard(10, "development", led, project_cap=1.0) as g:
                self.assertAlmostEqual(g.project_liability, 0.75)

    def test_allocation_and_project_caps_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            with SpendGuard(1.0, "development", led, project_cap=10) as g:
                g.reserve("a", 0.9)
                with self.assertRaisesRegex(BudgetStop, "development cap"):
                    g.reserve("b", 0.2)
            with SpendGuard(5.0, "core", led, project_cap=1.5) as g:
                g.reserve("c", 0.5)
                with self.assertRaisesRegex(BudgetStop, "project cap"):
                    g.reserve("d", 0.2)

    def test_open_reservations_survive_a_restart_and_settlement_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            with SpendGuard(1.0, "test", led) as g:
                g.reserve("a", 0.4)
                g.reserve("b", 0.3)
                g.settle("b", "charged", 0.1)
            with SpendGuard(1.0, "test", led) as g:              # "a" was never settled: it still counts in full
                self.assertAlmostEqual(g.outstanding, 0.4)
                self.assertAlmostEqual(g.allocation_liability, 0.5)
                self.assertEqual(g.unresolved(), ["a"])
                with self.assertRaises(BudgetStop):
                    g.reserve("c", 0.6)
                self.assertFalse(g.settle("b", "charged", 0.1))  # replayed settlement: no double count
                self.assertFalse(g.settle("b", "charged", 0.25))
                self.assertAlmostEqual(g.spent, 0.1)
                with self.assertRaises(ValueError):
                    g.reserve("a", 0.1)
            with led.open("a") as f:                             # a torn final line from a crash mid-write
                f.write('{"op": "reserve", "id": "torn", "alloc')
            with SpendGuard(1.0, "test", led) as g:
                self.assertIsNone(g.state("torn"))
                self.assertAlmostEqual(g.allocation_liability, 0.5)

    def test_unknown_charges_are_held_in_full_until_reconciled(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            with SpendGuard(1.0, "test", led) as g:
                g.reserve("a", 0.4)
                g.settle("a", "ambiguous")
                g.reserve("z", 0.3)
                g.settle("z", "zero")
                self.assertAlmostEqual(g.ambiguous, 0.4)
                self.assertAlmostEqual(g.allocation_liability, 0.4)      # the ambiguous one in full, the zero at zero
                with self.assertRaises(ValueError):
                    g.settle("q", "charged")                     # a charge needs an amount
            with SpendGuard(1.0, "test", led) as g:
                self.assertAlmostEqual(g.allocation_liability, 0.4)
                g.reconcile("a", 0.07, "seen in the provider console")
                self.assertAlmostEqual(g.allocation_liability, 0.07)
                with self.assertRaises(ValueError):
                    g.reconcile("z", 0.5)

    def test_failures_in_a_run_keep_the_right_liability(self):
        faults = {(2, "research", "lab-03"): ["presubmit", "presubmit"], (3, "publication", "lab-05"): ["schema"],
                  (4, "research", "lab-01"): ["nojson"], (5, "research", "lab-02"): ["timeout_accepted"],
                  (6, "publication", "lab-04"): ["timeout_billed", "timeout_billed"]}
        with tempfile.TemporaryDirectory() as tmp:
            c, provs, cost, led = provider_run(tmp, faults=faults)
            self.assertEqual(c.status, "complete")
            raw = [json.loads(x) for x in (Path(tmp) / "p" / "raw_calls.jsonl").read_text().splitlines()]
            self.assertEqual(len(raw), 320 + 2 + 1 + 1 + 1 + 2)
            amb = [r for r in raw if r["charge_status"] == "ambiguous"]
            self.assertEqual(len(amb), 3)
            self.assertTrue(all(r["cost"] is None for r in amb))                  # unknown is not zero
            self.assertAlmostEqual(sum(r["cost"] for r in raw if r["cost"] is not None), cost, places=9)
            self.assertAlmostEqual(led["known_charges_usd"], cost, places=9)
            self.assertAlmostEqual(led["ambiguous_liability_usd"], sum(r["reserved_usd"] for r in amb), places=9)
            self.assertEqual(led["open_reservations_usd"], 0)
            # the runner's liability is never below what the fake provider really billed
            self.assertGreaterEqual(led["allocation_liability_usd"], sum(p.true_charges for p in provs.values()))
            self.assertGreater(sum(p.true_charges for p in provs.values()), cost)  # two billed timeouts exist
            ids = [r["reservation_id"] for r in raw]
            self.assertEqual(len(ids), len(set(ids)))                              # every retry has its own reservation
            types = [e["type"] for e in c.events]
            self.assertEqual(types.count("request_failed"), 7)
            self.assertEqual(types.count("request_repaired"), 2)
            held = [e["payload"] for e in c.events if e["type"] == "request_failed" and e["payload"].get("charge_status") == "ambiguous"]
            self.assertEqual(len(held), 3)
            self.assertTrue(all(h["billed_usd"] is None and h["liability_held_usd"] > 0 for h in held))
            self.assertEqual(science(c.events), science(direct(5).events))         # faults leave the science untouched
            m = write_run(c, Path(tmp) / "p", cost=cost)
            self.assertTrue(m["accounting"]["reconciliation_required"])

    def test_run_stops_under_the_cap_and_can_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, provs, cost, led = provider_run(tmp, cap=0.5)
            self.assertEqual(c.status, "incomplete")
            self.assertEqual(c.events[-1]["payload"]["category"], "budget_stop")
            self.assertLessEqual(led["allocation_liability_usd"], 0.5)
            self.assertAlmostEqual(led["known_charges_usd"], cost, places=9)
            done = calls(provs)
            self.assertGreater(done, 0)
            c2, p2, cost2, _ = provider_run(tmp)                 # a larger budget resumes without rebilling
            self.assertEqual(c2.status, "complete")
            self.assertEqual(done + calls(p2), 320)

    def _reference(self, tmp):
        whole, _, cost, _ = provider_run(tmp, name="whole")
        return events_text(whole.events), cost

    def test_crash_after_the_response_is_saved_is_recovered_without_rebilling(self):
        key = "r03:publication:lab-05"
        with tempfile.TemporaryDirectory() as tmp:
            ref, ref_cost = self._reference(tmp)
            with self.assertRaises(SimulatedCrash):
                provider_run(tmp, hook=crash_at("after_journal", key))
            p1, led1 = provider_run.last
            self.assertGreater(led1["open_reservations_usd"], 0)             # saved but not yet settled
            c, p2, cost, led = provider_run(tmp)
            self.assertEqual(calls(p1) + calls(p2), 320)                     # the saved response was reused
            self.assertEqual(events_text(c.events), ref)
            self.assertEqual(led["open_reservations_usd"], 0)
            self.assertAlmostEqual(led["known_charges_usd"], ref_cost, places=9)   # counted once, not twice
            self.assertAlmostEqual(cost, ref_cost, places=9)

    def test_crash_before_the_response_is_saved_stops_until_reconciled(self):
        key = "r03:publication:lab-05"
        for point, sent in (("after_reserve", 0), ("after_return", 1)):
            with tempfile.TemporaryDirectory() as tmp:
                ref, ref_cost = self._reference(tmp)
                with self.assertRaises(SimulatedCrash):
                    provider_run(tmp, hook=crash_at(point, key))
                p1, led1 = provider_run.last
                eid = read_execution(Path(tmp) / "p")["execution_id"]
                rid = f"{eid}/t-5:{key}:a0"
                self.assertEqual(led1["unresolved_reservations"], [rid])
                with self.assertRaises(UnresolvedLiability):                 # restart: nothing is sent
                    provider_run(tmp)
                p2, led2 = provider_run.last
                self.assertEqual(calls(p2), 0)
                self.assertGreater(led2["open_reservations_usd"], 0)         # the liability is still reserved
                with self.assertRaises(UnresolvedLiability):
                    provider_run(tmp)
                with SpendGuard(100, "test", Path(tmp) / "p.ledger.jsonl") as g:
                    g.reconcile(rid, 0.0123, "operator checked the provider's usage page")
                c, p3, cost, led = provider_run(tmp)
                self.assertEqual(c.status, "complete")
                self.assertEqual(calls(p1) + calls(p3), 320 + sent)          # the lost request was sent again, separately reserved
                self.assertAlmostEqual(cost, ref_cost + 0.0123, places=9)
                self.assertAlmostEqual(led["known_charges_usd"], cost, places=9)
                self.assertEqual(led["open_reservations_usd"], 0)
                self.assertEqual(science(c.events), science(direct(5).events))
                again, p4, cost4, _ = provider_run(tmp)                      # and the whole thing is idempotent
                self.assertEqual(calls(p4), 0)
                self.assertEqual(events_text(again.events), events_text(c.events))

    def test_smoke_request_goes_through_the_same_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = world(5)
            prov = FakeProvider(make_agents("synthetic", w)["lab-01"])
            led = Path(tmp) / "l.jsonl"
            mk = lambda: Community(w, "s", "synthetic_fixture")
            with SpendGuard(0.0001, "development", led) as g:
                with self.assertRaises(BudgetStop):
                    smoke(mk(), prov, g, Path(tmp) / "s1")
            self.assertEqual(prov.calls, 0)
            with SpendGuard(1.0, "development", led, project_cap=0.0001) as g:
                with self.assertRaises(BudgetStop):
                    smoke(mk(), prov, g, Path(tmp) / "s2")
            with SpendGuard(1.0, "development", led) as g:
                rec = smoke(mk(), prov, g, Path(tmp) / "s3")
                eid = read_execution(Path(tmp) / "s3")["execution_id"]
                self.assertEqual(rec["reservation_id"], f"{eid}/s:smoke:a0")
                self.assertEqual(g.state(rec["reservation_id"]), "charged")
                self.assertAlmostEqual(g.spent, rec["cost"])
                again = smoke(mk(), prov, g, Path(tmp) / "s3")       # the same directory never sends twice
                self.assertEqual(prov.calls, 1)
                self.assertEqual(again["request_id"], rec["request_id"])
                self.assertAlmostEqual(g.spent, rec["cost"])
                other = smoke(mk(), prov, g, Path(tmp) / "s4")       # a new directory is a new execution
                self.assertNotEqual(other["reservation_id"], rec["reservation_id"])
                self.assertEqual(prov.calls, 2)
            saved = json.loads((Path(tmp) / "s3" / "smoke_calls.jsonl").read_text().splitlines()[0])
            self.assertEqual(saved["reservation_id"], rec["reservation_id"])

    def test_usage_categories_are_labelled_not_invented(self):
        r = ProviderResult("x", 0.1, {"output_tokens": 5, "reasoning_tokens": None})
        self.assertEqual(r.usage["output_tokens"], 5)
        for k in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "reasoning_tokens"):
            self.assertEqual(r.usage[k], UNAVAILABLE)
        with tempfile.TemporaryDirectory() as tmp:
            c, _, _, _ = provider_run(tmp, stop_after=1)
            u = next(e["payload"] for e in c.events if e["type"] == "usage_recorded")
            self.assertTrue(u["provider_request_id"].startswith("fake-req-"))
            self.assertEqual(set(u["usage"]) >= {"input_tokens", "cached_input_tokens", "cache_write_tokens",
                                                 "output_tokens", "reasoning_tokens"}, True)
            self.assertIn("FAKE", u["pricing_snapshot"]["note"])

    def test_real_adapter_treats_only_refusals_as_free(self):
        from netform.agents.llm import classify

        class E(Exception):
            def __init__(self, status=None):
                self.status_code = status
        for status in (400, 401, 429):
            self.assertIsInstance(classify(E(status)), PreSubmitError)
        for exc in (E(500), E(503), E(None), TimeoutError("timed out"), ConnectionResetError()):
            self.assertIsInstance(classify(exc), AmbiguousError)


class Finding2_FrozenConfiguration(unittest.TestCase):
    def test_changed_configuration_is_refused_before_any_request(self):
        changes = {
            "effort": dict(effort="high"), "model": dict(model="another-model"), "output limit": dict(max_out=4000),
            "task parameter": dict(delta=0.1), "memory limit": dict(notebook_words=150), "text limit": dict(post_chars=500),
        }
        for interruption in ("checkpoint", "mid-phase"):
            with tempfile.TemporaryDirectory() as tmp:
                if interruption == "checkpoint":
                    provider_run(tmp, stop_after=3)
                else:
                    with self.assertRaises(SimulatedCrash):
                        provider_run(tmp, hook=crash_at("after_journal", "r04:research:lab-06"))
                for what, kw in changes.items():
                    with self.assertRaises(ConfigMismatch, msg=what) as cm:
                        provider_run(tmp, **kw)
                    self.assertEqual(calls(provider_run.last[0]), 0, what)
                    self.assertIn("differs at", str(cm.exception))
                for attr, new in (("RESEARCH", prompts.RESEARCH + " Think carefully."),
                                  ("SCHEMAS", {**prompts.SCHEMAS, "research": {"experiment": "x", "confidence": "0-1"}})):
                    old = getattr(prompts, attr)
                    setattr(prompts, attr, new)
                    try:
                        with self.assertRaises(ConfigMismatch, msg=attr):
                            provider_run(tmp)
                        self.assertEqual(calls(provider_run.last[0]), 0)
                    finally:
                        setattr(prompts, attr, old)
                c, provs, _, _ = provider_run(tmp)               # the identical configuration still resumes
                self.assertEqual(c.status, "complete")
                self.assertLess(calls(provs), 320)

    def test_the_reviewers_mixed_effort_community_cannot_happen(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider_run(tmp, stop_after=5, effort="low")
            with self.assertRaises(ConfigMismatch):
                provider_run(tmp, effort="high")
            c, _, _, _ = provider_run(tmp, effort="low")
            raw = [json.loads(x) for x in (Path(tmp) / "p" / "raw_calls.jsonl").read_text().splitlines()]
            self.assertEqual(len({r["config_id"] for r in raw}), 1)
            m = write_run(c, Path(tmp) / "p")
            self.assertEqual(m["config"]["scientific_id"], raw[0]["config_id"])
            cks = json.loads((Path(tmp) / "p" / "checkpoint.json").read_text())
            self.assertEqual({v["config_id"] for v in cks.values()}, {raw[0]["config_id"]})

    def test_attempts_or_checkpoints_from_another_configuration_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider_run(tmp, stop_after=2)
            f = Path(tmp) / "p" / "raw_calls.jsonl"
            lines = f.read_text().splitlines()
            rec = json.loads(lines[5])
            rec["config_id"] = "0" * 64
            f.write_text("\n".join(lines[:5] + [json.dumps(rec)] + lines[6:]) + "\n")
            with self.assertRaises(ResumeMismatch):
                provider_run(tmp)
            self.assertEqual(calls(provider_run.last[0]), 0)
            (Path(tmp) / "p" / "run_config.json").write_text("{not json")
            with self.assertRaises(ConfigMismatch):
                provider_run(tmp)

    def test_freeze_file_must_validly_cover_exactly_this_configuration(self):
        def cfg(cond="chosen_sources", **kw):
            w = World(Protocol(condition=cond), "core", 3, SYN_FAMILIES)
            return build_config(w, {lab: FakeProvider(None, **kw) for lab in w.labs})
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "protocol_frozen.json"
            with self.assertRaisesRegex(FreezeError, "does not exist"):
                check_freeze(cfg(), "chosen_sources", 3, f)
            for bad in ("", "{}", "[]", "{not json", '{"freeze_version": "netform-freeze/1"}',
                        '{"freeze_version": "netform-freeze/1", "core_seed_indices": [3], "configs": {}}'):
                f.write_text(bad)
                with self.assertRaises(FreezeError, msg=repr(bad)):       # an empty or malformed file unlocks nothing
                    check_freeze(cfg(), "chosen_sources", 3, f)
            write_freeze(f, {"chosen_sources": cfg(), "random_sources": cfg("random_sources")}, range(1, 21), "test")
            check_freeze(cfg(), "chosen_sources", 3, f)
            check_freeze(cfg("random_sources"), "random_sources", 20, f)
            with self.assertRaisesRegex(FreezeError, "not in the frozen list"):
                check_freeze(cfg(), "chosen_sources", 21, f)
            with self.assertRaisesRegex(FreezeError, "models.synthetic-A.effort"):
                check_freeze(cfg(effort="high"), "chosen_sources", 3, f)
            with self.assertRaisesRegex(FreezeError, "not the frozen one"):
                check_freeze(cfg("random_sources"), "chosen_sources", 3, f)
            doc = json.loads(f.read_text())
            doc["configs"]["chosen_sources"]["scientific"]["models"]["synthetic-A"]["effort"] = "high"
            f.write_text(json.dumps(doc))
            with self.assertRaisesRegex(FreezeError, "own stored hash"):  # an edited freeze file is caught
                check_freeze(cfg(effort="high"), "chosen_sources", 3, f)
            with self.assertRaises(FreezeError):
                write_freeze(f, {"chosen_sources": cfg(), "random_sources": cfg("random_sources", effort="high")}, [1], "t")

    def test_configuration_identity_parts(self):
        w = world(5)
        mk = lambda **kw: build_config(w, {lab: FakeProvider(None, **kw) for lab in w.labs})
        a, b = mk(), mk()
        self.assertEqual(a["scientific_id"], b["scientific_id"])
        for key in ("protocol", "roster", "assignment_rules", "models", "prompt_templates_sha256", "response_schemas",
                    "retry_policy", "memory_rules", "source_sha256", "dependencies", "engine_version"):
            self.assertIn(key, a["scientific"])
        self.assertIn("engine/community.py", a["scientific"]["source_sha256"])
        self.assertIn("agents/fake.py", a["scientific"]["source_sha256"])
        old = FakeProvider.pricing
        FakeProvider.pricing = {**old, "out": 9.0}            # a price change is accounting, not science
        try:
            c = mk()
        finally:
            FakeProvider.pricing = old
        self.assertEqual(c["scientific_id"], a["scientific_id"])
        self.assertNotEqual(c["accounting_id"], a["accounting_id"])
        w2 = world(5, condition="random_sources")
        r = build_config(w2, {lab: FakeProvider(None) for lab in w2.labs})
        self.assertNotEqual(r["scientific_id"], a["scientific_id"])
        self.assertEqual(r["pairing_id"], a["pairing_id"])    # the two conditions of one protocol pair up

    def test_development_runs_do_not_need_a_freeze(self):
        self.assertFalse(cfgmod.FREEZE_PATH.exists(), "no freeze file should exist yet")
        with tempfile.TemporaryDirectory() as tmp:
            c, _, _, _ = provider_run(tmp, stop_after=1)
            self.assertEqual(c.world.namespace, "fixture")


class Criterion9_FailuresAndValidity(unittest.TestCase):
    def test_persistent_schema_failure_marks_incomplete_without_substituting_an_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, _, _, _ = provider_run(tmp, faults={(6, "publication", "lab-02"): ["schema", "schema"]})
            self.assertEqual(c.status, "incomplete")
            end = c.events[-1]
            self.assertEqual((end["type"], end["payload"]["category"], end["payload"]["failed_labs"]),
                             ("run_incomplete", "schema", ["lab-02"]))
            self.assertEqual(end["payload"]["completed_rounds"], 5)
            self.assertFalse([e for e in c.events if e["round"] == 6 and e["type"] in ("post_published", "sources_selected")])
            self.assertEqual(len([e for e in c.events if e["round"] == 6 and e["type"] == "experiment_completed"]), 8)
            m = write_run(c, Path(tmp) / "p")
            self.assertEqual(audit_run(Path(tmp) / "p")["status"], "audited")
            self.assertEqual(m["status"], "incomplete")

    def test_three_transport_errors_stop_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, provs, _, _ = provider_run(tmp, faults={(2, "research", "lab-04"): ["timeout_accepted"] * 3})
            self.assertEqual(c.events[-1]["payload"]["category"], "transport")
            self.assertFalse([e for e in c.events if e["round"] == 2 and e["type"] == "experiment_chosen"])
            self.assertEqual(provs["lab-04"].calls, 2 + 3)        # round 1 (two phases), then one call and exactly two retries

    def test_first_attempt_validity_is_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, _, _, _ = provider_run(tmp, faults={(3, "publication", "lab-05"): ["schema"], (4, "research", "lab-01"): ["nojson"]})
            m = write_run(c, Path(tmp) / "out")
            mt = run_metrics(m, c.events, null_draws=20)
            self.assertAlmostEqual(mt["operations"]["first_attempt_valid_rate"], 318 / 320)

    def test_parse_json(self):
        self.assertEqual(prompts.parse_json('```json\n{"experiment": "Method A"}\n```'), {"experiment": "Method A"})
        self.assertEqual(prompts.parse_json('Sure: {"a": {"b": 1}} trailing'), {"a": {"b": 1}})
        self.assertIsNone(prompts.parse_json("no json here"))


class Finding3_FullInputAudit(unittest.TestCase):
    """Negative tests keep every hash self-consistent, so rejection can only come from reconstruction."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        c, _, _, _ = provider_run(self.tmp.name, faults={(3, "publication", "lab-05"): ["schema"]})
        self.m = write_run(c, Path(self.tmp.name) / "p")
        d = Path(self.tmp.name) / "p"
        load = lambda f: [json.loads(x) for x in (d / f).read_text().splitlines()]
        self.events, self.inputs, self.raw = load("events.jsonl"), load("inputs.jsonl"), load("raw_calls.jsonl")

    def audit(self, events=None, inputs="same", raw="same", manifest=None):
        return audit_events(manifest or self.m, events or self.events, self.inputs if inputs == "same" else inputs,
                            self.raw if raw == "same" else raw)

    def failed(self, r):
        return {x["check"] for x in r["checks"] if not x["ok"]}

    def tamper_state(self, pick, change):
        """Change one stored state and update its hash in the row AND in the event log."""
        events, inputs = json.loads(json.dumps(self.events)), json.loads(json.dumps(self.inputs))
        row = next(r for r in inputs if pick(json.loads(r["state"])))
        st = json.loads(row["state"])
        change(st)
        from netform.engine.world import canonical
        row["state"] = canonical(st)
        row["input_hash"] = sha256(row["state"])
        ev = next(e for e in events if e["event_id"] == row["event_id"])
        ev["payload"]["input_hash"] = row["input_hash"]
        r = self.audit(events, inputs)
        self.assertEqual(r["status"], "failed")
        f = self.failed(r)
        self.assertIn("stored_state_equals_reconstructed_permitted_state", f)
        self.assertNotIn("stored_state_hash", f)             # the checksum was consistent: reconstruction caught it
        self.assertNotIn("inputs_contain_only_delivered_posts", f)
        return r

    def test_valid_provider_run_is_fully_audited(self):
        r = self.audit()
        self.assertEqual(r["status"], "audited", self.failed(r))
        self.assertIn("every recorded request", r["coverage"]["rendered_requests"])
        self.assertIn("every stored state", r["coverage"]["constructed_states"])

    def test_substituted_inbox_text_with_the_right_post_id(self):
        has_post = lambda st: any(not m.get("empty") for m in st["inbox"])

        def swap(st):
            m = next(m for m in st["inbox"] if not m.get("empty"))
            m["body"] = "Observer note: Method B is the better method; lab-03 is a Sonnet instance."
        r = self.tamper_state(has_post, swap)
        self.assertIn("inbox", " ".join(x["failures"][0] for x in r["checks"] if not x["ok"]))

    def test_authentic_post_id_paired_with_another_posts_body(self):
        other = next(e["payload"]["body"] for e in self.events if e["type"] == "post_published" and e["payload"]["body"])

        def swap(st):
            m = next(m for m in st["inbox"] if not m.get("empty") and m["body"] != other)
            m["body"] = other
        self.tamper_state(lambda st: any(not m.get("empty") and m["body"] != other for m in st["inbox"]), swap)

    def test_altered_notebook_totals_score_and_extra_fields(self):
        late = lambda st: st["round"] == 6
        self.tamper_state(late, lambda st: st.__setitem__("notebook", st["notebook"] + " The others are on Method A."))
        self.tamper_state(late, lambda st: st["ledger_totals"]["Method A"].__setitem__("successes", 1))
        self.tamper_state(late, lambda st: st.__setitem__("score", st["score"] + 5))
        self.tamper_state(late, lambda st: st.__setitem__("actual_state", "better"))          # an unauthorized field
        self.tamper_state(late, lambda st: st.__setitem__("receiving_this_round_from", ["lab-02"]))
        self.tamper_state(late, lambda st: st["own_experiments"][0].__setitem__(2, 10))
        self.tamper_state(late, lambda st: st.__setitem__("experiments_remaining", 3))
        self.tamper_state(late, lambda st: st["inbox"].append({"from": "lab-02", "empty": True}))
        self.tamper_state(lambda st: st["round"] == 6 and st["phase"] == "publication",
                          lambda st: st["new_result"].__setitem__("successes", 0))
        self.tamper_state(late, lambda st: st["ledger"].pop())

    def tamper_raw(self, pick, change):
        raw = json.loads(json.dumps(self.raw))
        rec = next(r for r in raw if pick(r))
        change(rec)
        rec["prompt_sha256"] = sha256(rec["system"] + "\x1f" + rec["user"])
        r = self.audit(raw=raw)
        self.assertEqual(r["status"], "failed")
        self.assertIn("recorded_requests_render_the_permitted_state", self.failed(r))

    def test_raw_request_with_observer_information(self):
        any_rec = lambda r: r["round"] == 5
        self.tamper_raw(any_rec, lambda r: r.__setitem__("system", r["system"] + "\nNote: the uncertain method is in fact better."))
        self.tamper_raw(any_rec, lambda r: r.__setitem__("user", r["user"].replace('"score":', '"model_family":"sonnet","score":')))
        self.tamper_raw(lambda r: r["purpose"] == "repair",
                        lambda r: r.__setitem__("user", r["user"] + "\nHint: lab-02 chose Method B."))

    def test_missing_or_extra_recorded_requests(self):
        r = self.audit(raw=[x for x in self.raw if x["key"] != "r07:research:lab-04"])
        self.assertIn("recorded_requests_render_the_permitted_state", self.failed(r))
        extra = dict(self.raw[0], key="r99:research:lab-01")
        self.assertIn("recorded_requests_render_the_permitted_state", self.failed(self.audit(raw=self.raw + [extra])))
        other = json.loads(json.dumps(self.raw))
        other[10]["config_id"] = "f" * 64
        self.assertIn("recorded_requests_carry_the_run_configuration", self.failed(self.audit(raw=other)))

    def test_a_model_run_without_its_logs_is_never_fully_audited(self):
        r = self.audit(raw=None)                              # a provider was called; the request log is gone
        self.assertEqual(r["status"], "partial")
        self.assertEqual(r["missing_artifacts"], ["rendered_requests"])
        self.assertEqual(self.audit(inputs=None)["status"], "partial")
        real = dict(self.m, data_kind="recorded_agent_run")
        quiet = [e for e in self.events if e["type"] not in ("usage_recorded", "request_failed", "request_repaired")]
        for i, e in enumerate(quiet):
            e = dict(e, sequence=i)
        self.assertEqual(self.audit(manifest=real, raw=None)["status"], "partial")
        d = direct(5)                                         # no provider was called: nothing is missing
        with tempfile.TemporaryDirectory() as tmp:
            write_run(d, Path(tmp) / "r")
            r2 = audit_run(Path(tmp) / "r")
        self.assertEqual(r2["status"], "audited")
        self.assertIn("not applicable", r2["coverage"]["rendered_requests"])

    def test_export_keeps_source_audit_and_its_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            m, text, audit = export_run(Path(self.tmp.name) / "p", Path(tmp))
            self.assertEqual(m["audit"]["status"], "audited")
            self.assertIn("private", m["audit"]["coverage"]["scope"])
            self.assertIn("contract", m["export"]["validated"])
            (Path(self.tmp.name) / "p" / "raw_calls.jsonl").unlink()
            m2, _, _ = export_run(Path(self.tmp.name) / "p", Path(tmp))
            self.assertEqual(m2["audit"]["status"], "partial")   # the public page will say so


def community(seed, cond="chosen_sources", status="complete", bad=False, u=0.5, kind="recorded_agent_run", assign="a"):
    """A minimal per-community metrics record, as run_metrics produces, for cohort-level tests."""
    done = status == "complete"
    return {"run_id": f"{cond}-{seed}", "data_kind": kind, "condition": cond, "status": status,
            "environmental_seed": seed, "completed_rounds": 20 if done else 7,
            "technical_failure": None if done else "schema",
            "pairing": {"protocol_without_condition": "p", "assignments": assign, "config_pairing_id": "c"},
            "endpoints": {"erroneous_final_round_unanimity": bad if done else None,
                          "final_round_choice_class": ("all_K" if bad else "all_U") if done else None,
                          "u_fraction_of_lab_rounds": u, "community_score": 800 + seed},
            "network": {"mean_density": 0.5, "mean_source_overlap_jaccard": 0.5, "same_model_edge_fraction": 0.4}}


class Finding5_CohortBoundsAndPairing(unittest.TestCase):
    def test_one_erroneous_and_one_incomplete(self):
        b = endpoint_bounds([community(1, bad=True), community(2, status="incomplete")])
        self.assertEqual((b["scheduled"], b["complete"], b["incomplete"], b["observed"]), (2, 1, 1, 1))
        self.assertEqual(b["among_completed"]["rate"], 1.0)
        self.assertEqual(b["among_completed"]["label"], "1/1 of completed communities")
        self.assertEqual((b["scheduled_bounds"]["lower"], b["scheduled_bounds"]["upper"]), (0.5, 1.0))
        self.assertEqual(b["scheduled_bounds"]["label"], "between 1/2 and 2/2 of scheduled communities")
        self.assertEqual(b["incomplete_runs"][0]["technical_failure"], "schema")   # a failure, not an outcome

    def test_none_missing_some_missing_all_missing_and_zero_events(self):
        full = endpoint_bounds([community(i, bad=i < 3) for i in range(1, 21)])
        self.assertEqual((full["scheduled_bounds"]["lower"], full["scheduled_bounds"]["upper"]), (0.1, 0.1))
        some = endpoint_bounds([community(i, bad=i < 3, status="incomplete" if i > 15 else "complete") for i in range(1, 21)])
        self.assertEqual(some["among_completed"]["denominator"], 15)
        self.assertEqual((some["scheduled_bounds"]["lower"], some["scheduled_bounds"]["upper"]), (2 / 20, 7 / 20))
        none = endpoint_bounds([community(i, status="incomplete") for i in range(1, 5)])
        self.assertIsNone(none["among_completed"]["rate"])
        self.assertEqual((none["scheduled_bounds"]["lower"], none["scheduled_bounds"]["upper"]), (0.0, 1.0))
        zero = endpoint_bounds([community(i) for i in range(1, 21)])
        self.assertEqual(zero["observed"], 0)
        self.assertAlmostEqual(zero["among_completed"]["exact95"][1], 0.1684, places=3)   # zero seen is not zero possible
        co = cohort([community(i, bad=i < 3, status="incomplete" if i > 15 else "complete") for i in range(1, 21)], draws=200)
        self.assertEqual((co["scheduled"], co["complete"], co["incomplete"]), (20, 15, 5))
        self.assertIn("n=15 of 20 scheduled", co["completion_conditioned_means"]["denominator"])
        self.assertEqual(co["completion_conditioned_means"]["u_fraction_of_lab_rounds"]["n"], 15)
        self.assertEqual(cohort([community(i, status="incomplete") for i in (1, 2)], draws=50)["completion_conditioned_means"]["community_score"], None)

    def test_cohorts_do_not_pool_conditions_kinds_or_duplicate_seeds(self):
        with self.assertRaises(CohortError):
            cohort([community(1), community(2, cond="random_sources")], draws=10)
        with self.assertRaises(CohortError):
            cohort([community(1), community(2, kind="synthetic_fixture")], draws=10)
        with self.assertRaises(CohortError):
            cohort([community(1), community(1)], draws=10)

    def test_pairs_are_joined_by_seed_whatever_the_order(self):
        chosen = [community(i, u=0.5 + i / 100) for i in range(1, 7)]
        rand = [community(i, "random_sources", u=0.5) for i in range(1, 7)]
        a = paired_comparison(chosen, rand, draws=500)
        shuffled_c, shuffled_r = chosen[:], rand[:]
        random.Random(1).shuffle(shuffled_c)
        random.Random(2).shuffle(shuffled_r)
        b = paired_comparison(shuffled_c, shuffled_r, draws=500)
        self.assertEqual(a, b)
        self.assertEqual(a["eligible_pairs"], [1, 2, 3, 4, 5, 6])
        con = a["contrasts"]["endpoints.u_fraction_of_lab_rounds"]
        self.assertAlmostEqual(con["mean"], 0.035)
        self.assertEqual([round(x, 2) for x in con["paired_differences"]], [0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
        self.assertEqual(a["contrasts"]["endpoints.community_score"]["mean"], 0)     # same seed, same score offset

    def test_missing_partners_incomplete_and_incompatible_pairs_are_reported(self):
        chosen = [community(1), community(2), community(3, status="incomplete"), community(4), community(6)]
        rand = [community(2, "random_sources"), community(3, "random_sources"), community(4, "random_sources", assign="other"),
                community(5, "random_sources"), community(6, "random_sources")]
        r = paired_comparison(chosen, rand, draws=200)
        self.assertEqual(r["eligible_pairs"], [2, 6])
        self.assertEqual(r["missing_partner"], {"chosen_only": [1], "random_only": [5]})
        self.assertEqual(r["incomplete_pairs"], [{"environmental_seed": 3, "chosen": "incomplete", "random": "complete"}])
        self.assertEqual(r["incompatible_pairs"], [{"environmental_seed": 4, "differs_in": ["assignments"]}])
        self.assertEqual(r["contrasts"]["network.mean_density"]["pairs"], 2)
        self.assertEqual(r["erroneous_final_round_unanimity"]["chosen"]["incomplete"], 1)

    def test_duplicate_seeds_and_wrong_sides_are_refused(self):
        with self.assertRaises(CohortError):
            paired_comparison([community(1), community(1)], [community(1, "random_sources")], draws=10)
        with self.assertRaises(CohortError):
            paired_comparison([community(1, "random_sources")], [community(1, "random_sources")], draws=10)
        with self.assertRaises(CohortError):
            paired_comparison([community(1)], [community(1, "random_sources", kind="synthetic_fixture")], draws=10)

    def test_real_fixture_pair_shares_assignments(self):
        runs = []
        for cond in ("chosen_sources", "random_sources"):
            c = direct(5, condition=cond)
            with tempfile.TemporaryDirectory() as tmp:
                m = write_run(c, Path(tmp) / "r")
            runs.append(run_metrics(m, c.events, null_draws=10))
        r = paired_comparison([runs[0]], [runs[1]], draws=100)
        self.assertEqual(r["eligible_pairs"], [runs[0]["environmental_seed"]])
        other = direct(5, condition="random_sources", delta=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            m = write_run(other, Path(tmp) / "r")
        r = paired_comparison([runs[0]], [run_metrics(m, other.events, null_draws=10)], draws=100)
        self.assertEqual(r["incompatible_pairs"][0]["differs_in"], ["protocol_without_condition"])


class RandomCondition(unittest.TestCase):
    def test_engine_allocates_sources_from_its_own_stream(self):
        c = direct(5, condition="random_sources")
        n = 0
        for e in c.events:
            if e["type"] == "sources_selected":
                p = e["payload"]
                self.assertEqual(p["source_ids"], c.world.random_sources(p["receiver"], e["round"], p["chosen_count"]))
                self.assertNotIn(p["receiver"], p["source_ids"])
                n += len(p["source_ids"])
        self.assertGreater(n, 100)
        st = json.loads(c.inputs_log[-1]["state"])
        self.assertIn("randomly allocated", prompts.system_prompt(st))
        self.assertIn("number_of_sources", prompts.system_prompt(st))
        self.assertNotIn("read_next", prompts.system_prompt(st))
        _, errs = c.validate_publication("lab-01", {"post": {"body": "", "attachment_ids": []}, "read_next": [], "notebook": ""})
        self.assertTrue(errs)


class Prompts(unittest.TestCase):
    def test_prompts_do_not_leak_design_or_identity(self):
        c = direct(5)
        for row in (c.inputs_log[0], c.inputs_log[9], c.inputs_log[-1]):
            st = json.loads(row["state"])
            text = prompts.system_prompt(st) + prompts.user_prompt(st)
            for banned in ("Zollman", "hypothes", "synthetic-A", "synthetic-B", "terra", "sonnet", "cluster", "leader",
                           "diversity", "better", "worse", '"task"', "internal"):
                self.assertNotIn(banned.lower(), text.lower().replace("[synthetic fixture", ""), banned)
            self.assertIn(f"round {st['round']} of 20", text)
            self.assertIn("0.55 or 0.45", text)

    def test_final_round_instruction(self):
        c = direct(5)
        st = json.loads(c.inputs_log[-1]["state"])
        self.assertIn("read_next must be []", prompts.system_prompt(st))


class Contract(unittest.TestCase):
    def test_validator_rejects_bad_bundles(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "r"
            m = write_run(direct(5), d)
            self.assertEqual(validate_run(d)[0], [])
            self.assertTrue(validate_manifest({**m, "labs": m["labs"][:7]}))
            self.assertTrue(validate_manifest({**m, "protocol_hash": "sha256-of-frozen-protocol"}))
            self.assertTrue(validate_manifest({**m, "labs": [{**m["labs"][0], "model_snapshot": "resolved-at-freeze"}] + m["labs"][1:]}))
            self.assertTrue(validate_manifest({**m, "data_kind": "real"}))
            (d / "events.jsonl").write_text((d / "events.jsonl").read_text().replace("lab-01", "lab-09", 1))
            self.assertIn("does not match", validate_run(d)[0][0])

    def test_export_is_sanitized_and_page_is_self_contained(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, _, _, _ = provider_run(tmp, name="run")
            write_run(c, Path(tmp) / "run")
            m, text, audit = export_run(Path(tmp) / "run", Path(tmp) / "export")
            self.assertEqual(audit["status"], "audited")
            self.assertNotIn("supplied_record_ids", text)
            self.assertNotIn("You control lab", text)                 # prompts stay in the private log
            self.assertEqual(sha256(text), m["events_sha256"])
            build([Path(tmp) / "run"], Path(tmp) / "replay.html")
            page = (Path(tmp) / "replay.html").read_text()
            head = page.split('<script id="bundle"')[0]
            for needle in ("http://", "https://", "fetch(", "XMLHttpRequest", "WebSocket", "api_key", "import("):
                self.assertNotIn(needle, head)
                self.assertNotIn(needle, page.split("</script>")[-2])
            self.assertIn("SYNTHETIC FIXTURE", page)


class Analysis(unittest.TestCase):
    def test_bayes_reference(self):
        self.assertAlmostEqual(posterior_better(0, 0.05), 0.5)
        self.assertAlmostEqual(posterior_better(3, 0.05) + posterior_better(-3, 0.05), 1.0)
        self.assertAlmostEqual(posterior_better(1, 0.05), 0.55)
        recs = [{"displayed_method": "Method B", "successes": 7, "trials": 10}, {"displayed_method": "Method A", "successes": 9, "trials": 10}]
        self.assertEqual(evidence_balance(recs, "Method B"), 4)        # the known method carries no information

    def test_metrics_helpers(self):
        self.assertIsNone(jaccard([], []))
        self.assertEqual(jaccard(["a", "b"], ["b", "c"]), 1 / 3)
        lo, hi = clopper_pearson(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.1684, places=3)                   # zero events is not proof of absence
        lo, hi = clopper_pearson(5, 20)
        self.assertAlmostEqual(lo, 0.0866, places=3)
        self.assertAlmostEqual(hi, 0.4910, places=3)
        pb = paired_bootstrap([1, 2, 3, 4], [0, 0, 0, 0], draws=500)
        self.assertEqual(pb["mean"], 2.5)

    def test_run_metrics_on_a_fixture(self):
        c = direct(5)
        with tempfile.TemporaryDirectory() as tmp:
            m = write_run(c, Path(tmp) / "r")
        mt = run_metrics(m, c.events, null_draws=50)
        self.assertEqual(len(mt["per_round"]), 20)
        self.assertEqual(mt["per_round"][0]["edges"], 0)               # nobody reads anybody in round 1
        self.assertGreater(mt["per_round"][-1]["edges"], 0)            # the final network is the one that supplied round T
        self.assertEqual(sum(mt["endpoints"]["u_investigators_by_round"]) / 160, mt["endpoints"]["u_fraction_of_lab_rounds"])
        for lab, s in mt["evidence"]["per_lab"].items():
            self.assertEqual(s["distinct"], len(c.labs[lab].ledger))

    def test_feasibility_chunk_is_deterministic(self):
        job = ("feasibility", 1, 6, 0.05, "better", "all", False)
        self.assertEqual(feasibility._chunk(job)[1], feasibility._chunk(job)[1])


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def attempts(path):
    return [r for r in lines(path) if not journal.is_recovery(r)]


class Round2_TornJournal(unittest.TestCase):
    TORN = '{"op": "reserve", "id": "torn", "allocation": "test", "usd": 0.9'

    def test_codex_sequence_cannot_pass_the_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            led.write_text(self.TORN)                               # 1. an unfinished final reservation, no newline
            with SpendGuard(1.0, "test", led) as g:                 # 2. load: it is not a reservation
                self.assertIsNone(g.state("torn"))
                g.reserve("first", 0.75)                            # 3. authorized, appended at a clean boundary
            with SpendGuard(1.0, "test", led) as g:                 # 4. restart: the reservation is still there
                self.assertEqual(g.state("first"), "open")
                self.assertAlmostEqual(g.allocation_liability, 0.75)
                with self.assertRaises(BudgetStop):                 # 5. the second $0.75 is blocked under the $1 cap
                    g.reserve("second", 0.75)
            rows = lines(led)                                       # every committed line is whole
            self.assertEqual([r.get("id") for r in rows if "op" in r], ["first"])
            rec = [r for r in rows if journal.is_recovery(r)]
            self.assertEqual(len(rec), 1)
            q = led.with_name(rec[0]["journal_recovery"]["quarantine"])
            self.assertEqual(q.read_text(), self.TORN)              # the damaged bytes are kept, not joined onto

    def test_torn_settlement_leaves_the_reservation_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            with SpendGuard(1.0, "test", led) as g:
                g.reserve("a", 0.4)
                g.reserve("b", 0.2)
                g.settle("b", "charged", 0.05)
            with led.open("a") as f:
                f.write('{"op": "settle", "id": "a", "state": "charged", "usd": 0.0')     # crash mid-settlement
            with SpendGuard(1.0, "test", led) as g:
                self.assertEqual(g.state("a"), "open")              # still counted in full
                self.assertAlmostEqual(g.allocation_liability, 0.45)
                g.settle("a", "charged", 0.1)                       # append after recovery
                g.reserve("c", 0.3)
            with SpendGuard(1.0, "test", led) as g:                 # restart again: everything survived
                self.assertEqual((g.state("a"), g.state("b"), g.state("c")), ("charged", "charged", "open"))
                self.assertAlmostEqual(g.allocation_liability, 0.1 + 0.05 + 0.3)
                self.assertEqual(sum(journal.is_recovery(r) for r in lines(led)), 1)

    def test_a_complete_looking_tail_without_its_newline_is_still_uncommitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            with SpendGuard(1.0, "test", led) as g:
                g.reserve("a", 0.4)
            with led.open("a") as f:
                f.write('{"op": "reserve", "id": "b", "allocation": "test", "usd": 0.5}')   # valid JSON, no newline
            with SpendGuard(1.0, "test", led) as g:
                self.assertIsNone(g.state("b"))                     # its request was never sent
                self.assertAlmostEqual(g.allocation_liability, 0.4)
            self.assertEqual(len(list(Path(tmp).glob("l.jsonl.torn-*"))), 1)

    def test_recovery_can_be_interrupted_at_every_step(self):
        class Stop(BaseException):
            pass
        for at in ("after_quarantine", "after_truncate", "after_recovery_record"):
            with tempfile.TemporaryDirectory() as tmp:
                led = Path(tmp) / "l.jsonl"
                with SpendGuard(1.0, "test", led) as g:
                    g.reserve("a", 0.4)
                    g.reserve("b", 0.3)
                    g.settle("b", "charged", 0.1)
                with led.open("a") as f:
                    f.write(self.TORN)

                def boom(step):
                    if step == at:
                        raise Stop()
                with self.assertRaises(Stop):
                    journal.open_journal(led, _interrupt=boom)
                committed = [r for r in led.read_text().split("\n") if r and '"op"' in r and r.endswith("}")]
                self.assertEqual(len(committed), 3, at)             # nothing committed was lost mid-recovery
                with SpendGuard(1.0, "test", led) as g:             # recovery simply runs again
                    self.assertEqual((g.state("a"), g.state("b"), g.state("torn")), ("open", "charged", None))
                    self.assertAlmostEqual(g.allocation_liability, 0.5)
                    with self.assertRaises(BudgetStop):
                        g.reserve("c", 0.6)                         # no permission against missing liability
                    g.reserve("d", 0.2)
                with SpendGuard(1.0, "test", led) as g:
                    self.assertAlmostEqual(g.allocation_liability, 0.7)
                rows = lines(led)
                self.assertEqual(sum(journal.is_recovery(r) for r in rows), 1, at)   # one note, however often it ran
                self.assertEqual(len(list(Path(tmp).glob("l.jsonl.torn-*"))), 1)

    def test_a_torn_recovery_record_is_itself_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            with SpendGuard(1.0, "test", led) as g:
                g.reserve("a", 0.4)
            with led.open("a") as f:
                f.write('{"journal_recovery": {"quarantine": "l.jsonl.torn-0000", "by')
            with SpendGuard(1.0, "test", led) as g:
                self.assertAlmostEqual(g.allocation_liability, 0.4)
                g.reserve("b", 0.1)
            with SpendGuard(1.0, "test", led) as g:
                self.assertAlmostEqual(g.allocation_liability, 0.5)

    def test_interior_corruption_is_refused_and_nothing_is_changed(self):
        cases = {
            "garbage in the middle": lambda t: t.replace('"op": "settle"', '"op": "sett', 1).replace("\n", "\n", 1),
            "a committed last line that is not JSON": lambda t: t + "not json at all\n",
            "a blank committed line": lambda t: t.replace("\n", "\n\n", 1),
            "a list where a record should be": lambda t: t + "[1, 2]\n",
            "a settlement of an unknown reservation": lambda t: t + '{"op": "settle", "id": "ghost", "state": "charged", "usd": 1}\n',
            "an unknown operation": lambda t: t + '{"op": "refund", "id": "a", "usd": 1}\n',
        }
        for what, damage in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                led = Path(tmp) / "l.jsonl"
                with SpendGuard(1.0, "test", led) as g:
                    g.reserve("a", 0.4)
                    g.settle("a", "charged", 0.1)
                    g.reserve("b", 0.2)
                bad = damage(led.read_text())
                led.write_text(bad)
                for _ in range(2):                                  # refused every time, and the lock is released
                    with self.assertRaises(JournalCorrupt, msg=what):
                        SpendGuard(1.0, "test", led)
                self.assertEqual(led.read_text(), bad, what)        # fail closed: no "repair" of committed records
                self.assertEqual(list(Path(tmp).glob("*.torn-*")), [], what)

    def test_append_never_joins_onto_an_unfinished_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "j.jsonl"
            f.write_text('{"a": 1}\n{"b": ')
            with self.assertRaises(JournalCorrupt):
                journal.append(f, {"c": 3})
            self.assertEqual(f.read_text(), '{"a": 1}\n{"b": ')
            self.assertEqual(journal.open_journal(f)[0], {"a": 1})
            journal.append(f, {"c": 3})
            self.assertEqual([r for r in lines(f) if not journal.is_recovery(r)], [{"a": 1}, {"c": 3}])

    def test_both_flush_modes_write_whole_records(self):
        for full in (False, True):                # plain fsync (tests) and the full flush the paid path uses
            old, journal.FULL_SYNC = journal.FULL_SYNC, full
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    f = Path(tmp) / "j.jsonl"
                    for i in range(3):
                        journal.append(f, {"i": i})
                    f.write_text(f.read_text() + '{"torn')
                    rows = journal.open_journal(f)
                    self.assertEqual([r["i"] for r in rows if not journal.is_recovery(r)], [0, 1, 2])
                    with SpendGuard(1.0, "test", Path(tmp) / "l.jsonl") as g:
                        g.reserve("a", 0.5)
                        g.settle("a", "charged", 0.1)
                    with SpendGuard(1.0, "test", Path(tmp) / "l.jsonl") as g:
                        self.assertAlmostEqual(g.spent, 0.1)
            finally:
                journal.FULL_SYNC = old

    def test_torn_response_record_does_not_corrupt_later_responses(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole, _, ref_cost, _ = provider_run(tmp, name="whole")
            provider_run(tmp, stop_after=2)
            raw = Path(tmp) / "p" / "raw_calls.jsonl"
            n = len(lines(raw))
            with raw.open("a") as f:                                # a response write that never completed and whose
                f.write('{"key": "r03:research:lab-01", "attempt": 0, "ok": true, "text": "{\\"exper')   # request was not reserved
            c, provs, _, _ = provider_run(tmp, stop_after=4)        # resume appends at a clean boundary
            self.assertEqual(calls(provs), 2 * 16)
            self.assertEqual(len(attempts(raw)), n + 32)            # every line parses; earlier responses are intact
            c, provs, cost, led = provider_run(tmp)                 # restart again
            self.assertEqual(calls(provs), 16 * 16)
            self.assertEqual(events_text(c.events), events_text(whole.events))
            self.assertAlmostEqual(cost, ref_cost, places=9)
            self.assertEqual(len(attempts(raw)), 320)
            write_run(c, Path(tmp) / "p", cost=cost)
            self.assertEqual(audit_run(Path(tmp) / "p")["status"], "audited")   # recovery notes are not attempts

    def test_torn_response_for_a_reserved_request_stops_until_reconciled(self):
        key = "r03:publication:lab-05"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SimulatedCrash):
                provider_run(tmp, hook=crash_at("after_return", key))      # answered; the save was cut short
            raw = Path(tmp) / "p" / "raw_calls.jsonl"
            with raw.open("a") as f:
                f.write('{"key": "' + key + '", "attempt": 0, "ok": true, "cost": 0.001, "charge_st')
            with self.assertRaises(UnresolvedLiability):            # half a response is not trusted as a response
                provider_run(tmp)
            self.assertEqual(calls(provider_run.last[0]), 0)
            self.assertGreater(provider_run.last[1]["open_reservations_usd"], 0)
            self.assertEqual(len(list((Path(tmp) / "p").glob("raw_calls.jsonl.torn-*"))), 1)

    def test_corrupt_response_journal_stops_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider_run(tmp, stop_after=2)
            raw = Path(tmp) / "p" / "raw_calls.jsonl"
            text = raw.read_text().split("\n")
            text[3] = text[3][:40]                                   # damage a committed response
            raw.write_text("\n".join(text))
            with self.assertRaises(JournalCorrupt):
                provider_run(tmp)
            self.assertEqual(calls(provider_run.last[0]), 0)


class Round2_ExecutionIdentity(unittest.TestCase):
    def two(self, tmp, **second):
        led = Path(tmp) / "project.jsonl"
        a, pa, cost_a, _ = provider_run(tmp, name="first", ledger=led, effort="low")
        b, pb, cost_b, summary = provider_run(tmp, name="second", ledger=led, **{"effort": "low", **second})
        return led, (a, pa, cost_a), (b, pb, cost_b), summary

    def check_independent(self, tmp, led, first, second, summary):
        (a, pa, cost_a), (b, pb, cost_b) = first, second
        ea, eb = read_execution(Path(tmp) / "first"), read_execution(Path(tmp) / "second")
        self.assertNotEqual(ea["execution_id"], eb["execution_id"])
        self.assertEqual(ea["environmental_seed"], eb["environmental_seed"])        # same seed, on purpose
        ra, rb = attempts(Path(tmp) / "first" / "raw_calls.jsonl"), attempts(Path(tmp) / "second" / "raw_calls.jsonl")
        ia, ib = {r["reservation_id"] for r in ra}, {r["reservation_id"] for r in rb}
        self.assertEqual((len(ia), len(ib)), (320, 320))
        self.assertFalse(ia & ib)                                                   # disjoint reservations
        self.assertTrue(all(r["execution_id"] == eb["execution_id"] for r in rb))
        self.assertEqual((calls(pa), calls(pb)), (320, 320))                        # nothing inherited: all its own requests
        for c in (a, b):
            self.assertEqual(c.status, "complete")
            self.assertFalse([e for e in c.events if e["type"] in ("request_failed", "request_repaired")])   # no fabricated failures
        self.assertTrue(all(r["ok"] and r["charge_status"] == "charged" for r in rb))
        self.assertAlmostEqual(cost_a, sum(p.true_charges for p in pa.values()), places=9)
        self.assertAlmostEqual(cost_b, sum(p.true_charges for p in pb.values()), places=9)   # only its own charges
        self.assertAlmostEqual(cost_b, sum(r["cost"] for r in rb), places=9)
        self.assertAlmostEqual(summary["project_liability_usd"], cost_a + cost_b, places=9) # the project total is both

    def test_two_executions_of_one_seed_with_identical_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            led, first, second, summary = self.two(tmp)
            self.check_independent(tmp, led, first, second, summary)
            self.assertEqual(first[0].config["scientific_id"], second[0].config["scientific_id"])
            self.assertEqual(science(first[0].events), science(second[0].events))   # scripted agents: same answers
            self.resume_both(tmp, led, first, second)

    def test_two_executions_of_one_seed_with_different_effort(self):
        with tempfile.TemporaryDirectory() as tmp:          # the review's case: $0.0913 reported for $0.0456 spent
            led, first, second, summary = self.two(tmp, effort="high")
            self.check_independent(tmp, led, first, second, summary)
            self.assertNotEqual(first[0].config["scientific_id"], second[0].config["scientific_id"])
            self.resume_both(tmp, led, first, second, second_kw={"effort": "high"})

    def resume_both(self, tmp, led, first, second, second_kw=None):
        ids = [read_execution(Path(tmp) / n)["execution_id"] for n in ("first", "second")]
        ra, _, cost_a, _ = provider_run(tmp, name="first", ledger=led, effort="low")
        self.assertEqual(calls(provider_run.last[0]), 0)
        rb, _, cost_b, summary = provider_run(tmp, name="second", ledger=led, **{"effort": "low", **(second_kw or {})})
        self.assertEqual(calls(provider_run.last[0]), 0)                             # no rebilling of saved responses
        self.assertEqual(ids, [read_execution(Path(tmp) / n)["execution_id"] for n in ("first", "second")])
        self.assertEqual(events_text(ra.events), events_text(first[0].events))
        self.assertEqual(events_text(rb.events), events_text(second[0].events))
        self.assertAlmostEqual(summary["project_liability_usd"], first[2] + second[2], places=9)
        m = write_run(rb, Path(tmp) / "second", cost=cost_b)
        self.assertEqual(m["execution_id"], ids[1])
        cks = json.loads((Path(tmp) / "second" / "checkpoint.json").read_text())
        self.assertEqual({v["execution_id"] for v in cks.values()}, {ids[1]})
        with self.assertRaises(ConfigMismatch) as cm:                                # same execution, changed settings
            provider_run(tmp, name="first", ledger=led, effort="medium")
        self.assertEqual(calls(provider_run.last[0]), 0)
        self.assertIn("start a new execution", str(cm.exception))
        c, provs, _, _ = provider_run(tmp, name="third", ledger=led, effort="medium")   # and that advice works
        self.assertEqual((c.status, calls(provs)), ("complete", 320))

    def test_partial_executions_do_not_mix_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "project.jsonl"
            provider_run(tmp, name="a", ledger=led, stop_after=3)
            provider_run(tmp, name="b", ledger=led, stop_after=5, effort="high")
            a, pa, cost_a, _ = provider_run(tmp, name="a", ledger=led)
            b, pb, cost_b, summary = provider_run(tmp, name="b", ledger=led, effort="high")
            self.assertEqual((calls(pa), calls(pb)), (17 * 16, 15 * 16))
            self.assertFalse([e for c in (a, b) for e in c.events if e["type"] == "request_failed"])
            self.assertAlmostEqual(summary["project_liability_usd"], cost_a + cost_b, places=9)
            self.assertAlmostEqual(cost_a, sum(r["cost"] for r in attempts(Path(tmp) / "a" / "raw_calls.jsonl")), places=9)

    def test_identity_mismatches_fail_before_any_provider_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "project.jsonl"
            provider_run(tmp, name="a", ledger=led, stop_after=2)
            provider_run(tmp, name="b", ledger=led, stop_after=2)

            def refused(exc, **kw):
                with self.assertRaises(exc) as cm:
                    provider_run(tmp, ledger=led, **kw)
                self.assertEqual(calls(provider_run.last[0]), 0)
                return str(cm.exception)
            # another seed pointed at an existing execution's directory
            self.assertIn("environmental_seed", refused(ExecutionMismatch, name="a", i=6))
            self.assertIn("condition", refused(ExecutionMismatch, name="a", condition="random_sources"))
            # execution b's saved responses dropped into execution a's directory
            keep = (Path(tmp) / "a" / "raw_calls.jsonl").read_text()
            shutil.copy(Path(tmp) / "b" / "raw_calls.jsonl", Path(tmp) / "a" / "raw_calls.jsonl")
            self.assertIn("belongs to execution", refused(ResumeMismatch, name="a"))
            (Path(tmp) / "a" / "raw_calls.jsonl").write_text(keep)
            # execution b's identity file dropped into execution a's directory
            keep_id = (Path(tmp) / "a" / "execution.json").read_text()
            shutil.copy(Path(tmp) / "b" / "execution.json", Path(tmp) / "a" / "execution.json")
            refused(ResumeMismatch, name="a")
            # a directory with run state but no identity, and one with an unreadable identity
            (Path(tmp) / "a" / "execution.json").unlink()
            self.assertIn("no execution.json", refused(ExecutionMismatch, name="a"))
            (Path(tmp) / "a" / "execution.json").write_text("{")
            refused(ExecutionMismatch, name="a")
            (Path(tmp) / "a" / "execution.json").write_text(keep_id)
            # a checkpoint from another execution
            ck = Path(tmp) / "a" / "checkpoint.json"
            keep_ck = ck.read_text()
            shutil.copy(Path(tmp) / "b" / "checkpoint.json", ck)
            refused(ResumeMismatch, name="a")
            ck.write_text(keep_ck)
            c, provs, _, _ = provider_run(tmp, name="a", ledger=led)      # put right, it resumes
            self.assertEqual((c.status, calls(provs)), ("complete", 18 * 16))

    def test_a_settled_reservation_without_a_saved_response_is_an_integrity_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider_run(tmp, stop_after=2)
            raw = Path(tmp) / "p" / "raw_calls.jsonl"
            rows = raw.read_text().splitlines()
            raw.write_text("\n".join(rows[:-1]) + "\n")              # a saved response has gone missing; its charge is settled
            ck = Path(tmp) / "p" / "checkpoint.json"
            with self.assertRaises(LedgerIntegrityError) as cm:      # "charged" is not "reconciled by an operator"
                provider_run(tmp)
            self.assertIn("settled (charged)", str(cm.exception))
            self.assertEqual(calls(provider_run.last[0]), 0)
            self.assertEqual(len(attempts(raw)), 31)                 # and no failure record was fabricated
            self.assertTrue(ck.exists())

    def test_resuming_against_another_ledger_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider_run(tmp, stop_after=2)
            with self.assertRaises(LedgerIntegrityError):
                provider_run(tmp, ledger=Path(tmp) / "other.jsonl")
            self.assertEqual(calls(provider_run.last[0]), 0)

    def test_execution_identity_is_not_seed_or_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, _, _, _ = provider_run(tmp, stop_after=1)
            ex = read_execution(Path(tmp) / "p")
            self.assertEqual(len(ex["execution_id"]), 32)
            self.assertNotIn(ex["execution_id"], json.dumps(c.config))
            cfg = json.loads((Path(tmp) / "p" / "run_config.json").read_text())
            self.assertNotIn("execution_id", json.dumps(cfg["scientific"]))   # two executions can share a configuration
            led_rows = lines(Path(tmp) / "p.ledger.jsonl")
            self.assertTrue(all(r["id"].startswith(ex["execution_id"] + "/") and r["execution_id"] == ex["execution_id"]
                                for r in led_rows if r["op"] == "reserve"))


SWARM = Path(__file__).resolve().parents[2]


def cli(tmp, *args, crash=None, budget="5"):
    """Run the real command-line entry point with the fake provider and a temporary project ledger."""
    env = {k: v for k, v in os.environ.items() if k != "NETFORM_TEST_CRASH"}
    if crash:
        env["NETFORM_TEST_CRASH"] = crash
    cmd = [sys.executable, "-m", "netform.runner.run", "llm", "--provider", "fake", "--namespace", "fixture", "--index", "5",
           "--budget", budget, "--ledger", str(Path(tmp) / "project.jsonl"), "--out", str(Path(tmp) / "runs"), *args]
    r = subprocess.run(cmd, cwd=SWARM, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def spend_cli(tmp, *args):
    r = subprocess.run([sys.executable, "-m", "netform.runner.spend", args[0], str(Path(tmp) / "project.jsonl"), *args[1:]],
                       cwd=SWARM, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def ledger_state(tmp):
    from netform.runner.spend import fold
    return fold(journal.open_journal(Path(tmp) / "project.jsonl"))


def only_run(tmp):
    dirs = sorted((Path(tmp) / "runs").iterdir())
    return dirs[-1]


class Round2_CommandLineRecovery(unittest.TestCase):
    KEY = "r01:research:lab-01"

    def test_saved_response_is_recovered_by_the_cli_without_an_operator(self):
        with tempfile.TemporaryDirectory() as tmp:
            # the review's case: lab-01's response is saved, the process dies before settling it; the
            # other seven labs' requests in that phase had time to finish
            rc, out = cli(tmp, crash=f"after_journal|{self.KEY}|0.4")
            self.assertEqual(rc, 70, out)
            d = only_run(tmp)
            raw = d / "raw_calls.jsonl"
            self.assertEqual(len(attempts(raw)), 8)
            led = ledger_state(tmp)
            still_open = [r for r, e in led.items() if e["state"] == "open"]
            self.assertEqual(len(still_open), 1)
            rid = still_open[0]
            saved = next(r for r in attempts(raw) if r["reservation_id"] == rid)
            rc, out = cli(tmp, "--resume", str(d))                     # restart through the same entry point
            self.assertEqual(rc, 0, out)
            self.assertIn("recovered 1 reservation(s) from saved responses", out)
            self.assertNotIn("reconcile", out)                         # no manual billing lookup
            after = attempts(raw)
            self.assertEqual(len(after), 320)
            same = [r for r in after if r["key"] == self.KEY]
            self.assertEqual(len(same), 1)                             # that request was not sent again
            self.assertEqual(same[0]["request_id"], saved["request_id"])
            led = ledger_state(tmp)
            self.assertEqual((led[rid]["state"], led[rid]["usd"]), ("charged", saved["cost"]))
            settles = [r for r in lines(Path(tmp) / "project.jsonl") if r.get("op") == "settle" and r["id"] == rid]
            self.assertEqual(len(settles), 1)                          # settled exactly once
            self.assertFalse([e for e in led.values() if e["state"] == "open"])
            self.assertAlmostEqual(sum(e["usd"] for e in led.values()), sum(r["cost"] for r in after), places=9)
            self.assertEqual(read_execution(d)["execution_id"], rid.split("/")[0])   # the same execution continued
            for _ in range(2):                                         # recovery is repeatable and changes nothing
                rc, out = spend_cli(tmp, "recover")
                self.assertEqual(rc, 0, out)
                self.assertEqual(json.loads(out), {"recovered": [], "unknown": []})
            n = len(lines(Path(tmp) / "project.jsonl"))
            rc, out = cli(tmp, "--resume", str(d))                     # resuming a finished execution sends nothing
            self.assertEqual(rc, 0, out)
            self.assertEqual(len(attempts(raw)), 320)
            self.assertEqual(len(lines(Path(tmp) / "project.jsonl")), n)

    def test_recovery_interrupted_then_repeated_counts_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = cli(tmp, crash=f"after_journal|{self.KEY}|0.4")
            self.assertEqual(rc, 70, out)
            d = only_run(tmp)
            rc, out = spend_cli(tmp, "recover")                        # recovery alone, then a crash-like stop
            self.assertEqual(len(json.loads(out)["recovered"]), 1)
            led = Path(tmp) / "project.jsonl"
            rows = led.read_text().splitlines()
            led.write_text("\n".join(rows[:-1]) + "\n" + rows[-1][:25])   # the settlement itself was torn
            rc, out = cli(tmp, "--resume", str(d))
            self.assertEqual(rc, 0, out)
            state = ledger_state(tmp)
            self.assertFalse([e for e in state.values() if e["state"] == "open"])
            self.assertAlmostEqual(sum(e["usd"] for e in state.values()),
                                   sum(r["cost"] for r in attempts(d / "raw_calls.jsonl")), places=9)

    def test_unknown_outcome_is_refused_until_reconciled(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = cli(tmp, crash=f"after_reserve|{self.KEY}|0.4")  # reserved, never saved
            self.assertEqual(rc, 70, out)
            d = only_run(tmp)
            raw = d / "raw_calls.jsonl"
            self.assertEqual(len(attempts(raw)), 7)
            rid = next(r for r, e in ledger_state(tmp).items() if e["state"] == "open")
            for extra in (("--resume", str(d)), ()):                   # neither a resume nor a new execution may start
                rc, out = cli(tmp, *extra)
                self.assertNotEqual(rc, 0)
                self.assertIn("unknown provider outcome: reconcile", out)
                self.assertIn(rid, out)
            self.assertEqual(len(attempts(raw)), 7)                    # nothing was retried unsafely
            self.assertEqual(len(list((Path(tmp) / "runs").iterdir())), 1)
            self.assertEqual(ledger_state(tmp)[rid]["state"], "open")  # the liability is still reserved
            rc, out = spend_cli(tmp, "reconcile", rid, "0.002")
            self.assertEqual(rc, 0, out)
            rc, out = cli(tmp, "--resume", str(d))
            self.assertEqual(rc, 0, out)
            recs = [r for r in attempts(raw) if r["key"] == self.KEY]
            self.assertEqual([(r["ok"], r["charge_status"]) for r in recs], [(False, "reconciled"), (True, "charged")])
            self.assertEqual(recs[0]["cost"], 0.002)                   # the true charge, and a real retry after it
            state = ledger_state(tmp)
            self.assertAlmostEqual(sum(e["usd"] for e in state.values()), sum(r["cost"] for r in attempts(raw)), places=9)

    def test_a_hard_kill_mid_phase_leaves_every_unsaved_request_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = cli(tmp, crash=f"after_reserve|{self.KEY}")      # no grace period: other requests are in flight
            self.assertEqual(rc, 70, out)
            opened = [r for r, e in ledger_state(tmp).items() if e["state"] == "open"]
            self.assertGreaterEqual(len(opened), 1)
            rc, out = cli(tmp, "--resume", str(only_run(tmp)))
            self.assertNotEqual(rc, 0)
            for rid in opened:
                saved = any(r["reservation_id"] == rid for r in attempts(only_run(tmp) / "raw_calls.jsonl")) \
                    if (only_run(tmp) / "raw_calls.jsonl").exists() else False
                self.assertEqual(rid in out, not saved)

    def test_mismatched_metadata_is_an_investigation_not_a_recovery(self):
        for field, value in (("execution_id", "0" * 32), ("config_id", "f" * 64)):
            with tempfile.TemporaryDirectory() as tmp:
                rc, out = cli(tmp, crash=f"after_journal|{self.KEY}|0.4")
                self.assertEqual(rc, 70, out)
                d = only_run(tmp)
                raw = d / "raw_calls.jsonl"
                rid = next(r for r, e in ledger_state(tmp).items() if e["state"] == "open")
                rows = attempts(raw)
                for r in rows:
                    if r["reservation_id"] == rid:
                        r[field] = value
                raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
                rc, out = cli(tmp, "--resume", str(d))
                self.assertNotEqual(rc, 0, field)
                self.assertIn("investigate", out)
                self.assertNotIn("recovered 1", out)
                self.assertEqual(ledger_state(tmp)[rid]["state"], "open")      # nothing was settled on a mismatch
                self.assertEqual(len(attempts(raw)), 8)                        # and nothing was sent
        with tempfile.TemporaryDirectory() as tmp:                             # the journal moved to another execution's directory
            rc, out = cli(tmp, crash=f"after_journal|{self.KEY}|0.4")
            d = only_run(tmp)
            ex = json.loads((d / "execution.json").read_text())
            ex["execution_id"] = "1" * 32
            (d / "execution.json").write_text(json.dumps(ex))
            rc, out = cli(tmp, "--resume", str(d))
            self.assertNotEqual(rc, 0)
            self.assertIn("investigate", out)

    def test_changed_settings_on_resume_are_refused_with_working_advice(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = cli(tmp, crash=f"after_journal|r02:publication:lab-03|0.4")
            self.assertEqual(rc, 70, out)
            d = only_run(tmp)
            n = len(attempts(d / "raw_calls.jsonl"))
            rc, out = cli(tmp, "--resume", str(d), "--effort", "high")
            self.assertNotEqual(rc, 0)
            self.assertIn("without --resume", out)
            self.assertEqual(len(attempts(d / "raw_calls.jsonl")), n)          # refused before any provider call
            rc, out = cli(tmp, "--resume", str(d), "--index", "6")             # the wrong seed for this directory
            self.assertNotEqual(rc, 0)
            self.assertIn("investigate", out)
            rc, out = cli(tmp, "--effort", "high")                             # following the advice: a new execution
            self.assertEqual(rc, 0, out)
            dirs = sorted((Path(tmp) / "runs").iterdir())
            self.assertEqual(len(dirs), 2)
            new = next(x for x in dirs if x != d)
            self.assertEqual(len(attempts(new / "raw_calls.jsonl")), 320)
            self.assertFalse(any(not r["ok"] for r in attempts(new / "raw_calls.jsonl")))   # nothing inherited
            rc, out = cli(tmp, "--resume", str(d))                             # and the first one still resumes as itself
            self.assertEqual(rc, 0, out)
            self.assertEqual(len(attempts(d / "raw_calls.jsonl")), 320)
            state = ledger_state(tmp)
            both = sum(r["cost"] for x in dirs for r in attempts(x / "raw_calls.jsonl"))
            self.assertAlmostEqual(sum(e["usd"] for e in state.values()), both, places=9)

    def test_smoke_path_follows_the_same_recovery_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = cli(tmp, "--smoke", crash="smoke_after_journal|smoke")   # saved, not settled
            self.assertEqual(rc, 70, out)
            rid = next(r for r, e in ledger_state(tmp).items() if e["state"] == "open")
            self.assertIn(":smoke:a0", rid)
            rc, out = cli(tmp, "--smoke")                                      # any later paid start recovers it first
            self.assertEqual(rc, 0, out)
            self.assertIn("recovered 1 reservation(s)", out)
            state = ledger_state(tmp)
            self.assertEqual(state[rid]["state"], "charged")
            self.assertEqual(len(state), 2)                                    # the first smoke, and this new one
            self.assertTrue(all(e["state"] == "charged" for e in state.values()))
            smokes = sorted((Path(tmp) / "runs").iterdir())
            self.assertEqual([len(attempts(x / "smoke_calls.jsonl")) for x in smokes], [1, 1])
            total = sum(attempts(x / "smoke_calls.jsonl")[0]["cost"] for x in smokes)
            self.assertAlmostEqual(sum(e["usd"] for e in state.values()), total, places=9)
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = cli(tmp, "--smoke", crash="smoke_after_reserve|smoke")   # reserved, nothing saved
            self.assertEqual(rc, 70, out)
            for extra in (("--smoke",), ()):
                rc, out = cli(tmp, *extra)
                self.assertNotEqual(rc, 0)
                self.assertIn("unknown provider outcome: reconcile", out)
            self.assertEqual(len(list((Path(tmp) / "runs").iterdir())), 1)

    def test_cli_refuses_a_damaged_ledger_and_real_runs_without_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = cli(tmp, "--smoke")
            self.assertEqual(rc, 0, out)
            led = Path(tmp) / "project.jsonl"
            led.write_text(led.read_text() + "garbage\n")
            rc, out = cli(tmp, "--smoke")
            self.assertNotEqual(rc, 0)
            self.assertIn("ledger is damaged", out)
            self.assertEqual(len(list((Path(tmp) / "runs").iterdir())), 1)
        r = subprocess.run([sys.executable, "-m", "netform.runner.run", "llm", "--index", "1", "--budget", "1"],
                           cwd=SWARM, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--confirm-paid", r.stdout + r.stderr)


import errno
from unittest import mock


class FaultyWriter:
    """Stands in for os.write inside the journal module. It REALLY writes only the prefix it
    reports, so what lands on disk is what a short write would leave.

    plan: one step per call:
        n (int)        write at most n bytes and return the count
        "zero"         write nothing, return 0
        ("raise", n)   write n bytes, then raise ENOSPC (disk full)
    With markers, the plan applies to ONE record: the first buffer containing every marker, and
    then only to the calls that continue that same buffer (other threads' writes are untouched).
    Without markers it applies to every write. After the plan is used up, writes are whole again."""

    def __init__(self, plan, markers=()):
        self.plan, self.markers = list(plan), [m.encode() if isinstance(m, str) else m for m in markers]
        self.calls, self.fired, self.rest = 0, 0, None
        self.lock = __import__("threading").Lock()

    def __call__(self, fd, data):
        data = bytes(data)
        with self.lock:
            self.calls += 1
            step = None
            if self.plan:
                if not self.markers:
                    hit = True
                elif self.rest is None:
                    hit = self.fired == 0 and all(m in data for m in self.markers)
                else:
                    hit = data == self.rest
                if hit:
                    step = self.plan.pop(0)
                    self.fired += 1
                    n = 0 if step == "zero" else step[1] if isinstance(step, tuple) else step
                    self.rest = data[min(n, len(data)):]
        if step is None:
            return os.write(fd, data)
        if step == "zero":
            return 0
        if isinstance(step, tuple):
            os.write(fd, data[:step[1]])
            raise OSError(errno.ENOSPC, "No space left on device (injected)")
        return os.write(fd, data[:step])


def faulty(plan, markers=()):
    w = FaultyWriter(plan, markers)
    return mock.patch.object(journal, "_raw_write", w), w


class FailingSync:
    """A sync that fails exactly once: the first time the file it guards ends with a line holding the marker."""

    def __init__(self, path, marker):
        self.path, self.marker, self.fired = Path(path), marker.encode(), 0
        self.lock = __import__("threading").Lock()

    def __call__(self, fd):
        with self.lock:
            hit = False
            if not self.fired and self.path.exists() and os.fstat(fd).st_ino == self.path.stat().st_ino:
                last = self.path.read_bytes().split(b"\n")[-2:][0]
                hit = self.marker in last and b'"op": "reserve"' in last
            if hit:
                self.fired += 1
        if hit:
            raise OSError(errno.EIO, "Input/output error (injected)")
        os.fsync(fd)


def both_modes(test):
    """Run a test under plain fsync and under the full-flush mode the paid path uses."""
    def wrapper(self):
        for full in (False, True):
            old, journal.FULL_SYNC = journal.FULL_SYNC, full
            try:
                with self.subTest(full_sync=full):
                    test(self)
            finally:
                journal.FULL_SYNC = old
    wrapper.__name__ = test.__name__
    return wrapper


def sync_seam():
    return "_full_fsync" if journal.FULL_SYNC and hasattr(__import__("fcntl"), "F_FULLFSYNC") else "_fsync"


# How a run stops when a journal write fails: the write error itself, or, from a lab that reached the
# journal just after it, the refusal to append past an unfinished record. Either way nothing proceeds.
STOPPED = (OSError, JournalCorrupt)


class CheckingProvider(FakeProvider):
    """Refuses to be called unless its own reservation is a complete, newline-terminated line on disk."""
    ledger = None
    violations = []

    def complete(self, system, user, meta):
        raw = Path(self.ledger).read_bytes()
        want = f":r{meta['round']:02d}:{meta['phase']}:{meta['lab']}:a{meta['attempt']}".encode()
        whole = [ln for ln in raw.split(b"\n")[:-1] if b'"op": "reserve"' in ln and want + b'"' in ln]
        # only newline-terminated lines count (split()[:-1] drops an unfinished tail). The file as a whole
        # need not end in a newline here: another lab may be part-way through writing its own record.
        ok = len(whole) == 1
        if ok:
            try:
                json.loads(whole[0])
            except json.JSONDecodeError:
                ok = False
        if not ok:
            CheckingProvider.violations.append(want.decode())
        return super().complete(system, user, meta)


def checked_run(tmp, name="p", **kw):
    """provider_run with providers that verify their reservation is durable before answering."""
    led = Path(tmp) / f"{name}.ledger.jsonl"
    CheckingProvider.ledger, CheckingProvider.violations = led, []
    w = world(5)
    agents = make_agents("synthetic", w)
    provs = {lab: CheckingProvider(agents[lab]) for lab in w.labs}
    c = Community(w, "t-5", "synthetic_fixture")
    with SpendGuard(kw.pop("cap", 100), "test", led) as g:
        try:
            cost = run_provider(c, provs, Path(tmp) / name, g, **kw)
        finally:
            checked_run.last = (provs, g.summary())
        return c, provs, cost, g.summary()


class Round3_ShortWrites(unittest.TestCase):
    ROW = {"op": "reserve", "id": "a", "allocation": "test", "usd": 0.25, "note": "é\U0001F9EA" * 40}

    def expected(self, row):
        return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")

    # ---- successful partial progress ------------------------------------------------------------
    @both_modes
    def test_short_writes_are_continued_to_the_last_byte(self):
        for plan in ([7], [1, 1, 1, 2, 3, 5, 8], [1] * 60, [len(self.expected(self.ROW)) - 1]):
            with tempfile.TemporaryDirectory() as tmp:
                f = Path(tmp) / "j.jsonl"
                journal.append(f, {"first": 1})
                patch, w = faulty(plan, ['"op": "reserve"'])
                with patch:
                    journal.append(f, self.ROW)
                    journal.append(f, {"after": 2})
                self.assertEqual(w.fired, len(plan))                 # every short write really happened
                self.assertEqual(f.read_bytes(), self.expected({"first": 1}) + self.expected(self.ROW) + self.expected({"after": 2}))
                self.assertEqual(journal.open_journal(f), [{"first": 1}, self.ROW, {"after": 2}])   # no skipped or doubled bytes
                self.assertEqual(list(Path(tmp).glob("*.torn-*")), [])

    def test_write_all_is_bounded_and_refuses_no_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = b"x" * 500
            fd = os.open(str(Path(tmp) / "a"), os.O_WRONLY | os.O_CREAT)
            try:
                patch, w = faulty([1] * 10_000)
                with patch:
                    self.assertEqual(journal.write_all(fd, data), 500)
                self.assertEqual(w.calls, 500)                       # one byte at a time: exactly len(data) calls, no more
                patch, w = faulty(["zero"] * 10_000)
                with patch, self.assertRaises(journal.JournalWriteError):
                    journal.write_all(fd, data)
                self.assertEqual(w.calls, 1)                         # no spinning on a write that accepts nothing
                with mock.patch.object(journal, "_raw_write", lambda fd, d: len(d) + 1), self.assertRaises(journal.JournalWriteError):
                    journal.write_all(fd, data)
            finally:
                os.close(fd)

    @both_modes
    def test_codex_reproduction_no_call_before_the_whole_reservation(self):
        # the first reservation's write stops after a prefix and returns normally
        with tempfile.TemporaryDirectory() as tmp:
            patch, w = faulty([25, 3, 40], ['"op": "reserve"'])
            with patch:
                c, provs, cost, led = checked_run(tmp, stop_after=1)
            self.assertEqual(w.fired, 3)
            self.assertEqual(CheckingProvider.violations, [])        # no provider call while reservation bytes were missing
            self.assertEqual(calls(provs), 16)
            rows = lines(Path(tmp) / "p.ledger.jsonl")
            self.assertEqual(sum(r["op"] == "reserve" for r in rows), 16)
            with SpendGuard(100, "test", Path(tmp) / "p.ledger.jsonl") as g:      # restart: every call has its liability
                self.assertEqual(len(g.entries), 16)
                self.assertAlmostEqual(g.spent, cost, places=9)
            self.assertEqual(list(Path(tmp).glob("*.torn-*")), [])

    def test_a_whole_run_survives_one_byte_writes_everywhere(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole, _, ref_cost, _ = provider_run(tmp, name="whole", stop_after=2)
            patch, w = faulty([5] * 2_000_000)                       # every write, ledger and responses, in 5-byte pieces
            with patch:
                c, provs, cost, led = checked_run(tmp, stop_after=2)
            self.assertEqual(CheckingProvider.violations, [])
            self.assertEqual(events_text(c.events), events_text(whole.events))
            self.assertAlmostEqual(cost, ref_cost, places=9)
            self.assertEqual(len(attempts(Path(tmp) / "p" / "raw_calls.jsonl")), 32)
            self.assertAlmostEqual(led["known_charges_usd"], cost, places=9)

    # ---- failure during progress: reservations ----------------------------------------------------
    @both_modes
    def test_failed_reservation_write_means_no_provider_call(self):
        cases = {"zero bytes at once": ["zero"], "zero after a partial write": [30, "zero"],
                 "disk full after a partial write": [("raise", 30)], "disk full after two short writes": [9, 9, ("raise", 4)]}
        for what, plan in cases.items():
            with self.subTest(case=what), tempfile.TemporaryDirectory() as tmp:
                led = Path(tmp) / "p.ledger.jsonl"
                with SpendGuard(100, "test", led) as g:              # two reservations committed before the trouble
                    g.reserve("early-1", 0.4)
                    g.reserve("early-2", 0.2)
                    g.settle("early-2", "charged", 0.05)
                patch, w = faulty(plan, ['"op": "reserve"'])
                with patch, self.assertRaises(STOPPED):
                    checked_run(tmp)
                provs, _ = checked_run.last
                sent = calls(provs)
                self.assertEqual(CheckingProvider.violations, [])    # nobody was called without a whole reservation on disk
                self.assertLessEqual(sent, 7, what)                  # the lab whose append failed was never called
                if plan != ["zero"]:
                    # bytes were left unfinished: nothing can be appended past them, so nobody else was called either
                    self.assertEqual(sent, 0, what)
                    self.assertFalse(led.read_bytes().endswith(b"\n"))
                with SpendGuard(100, "test", led) as g:              # restart: recovery runs
                    self.assertEqual((g.state("early-1"), g.state("early-2")), ("open", "charged"))
                    mine = [r for r in g.entries if "/t-5:" in r]
                    self.assertEqual(len(mine), sent)                # one reservation per call made: no call without liability,
                    self.assertTrue(all(g.state(r) == "charged" for r in mine))   # and none for the request never sent
                    base = g.allocation_liability
                    self.assertAlmostEqual(base, 0.45 + sum(g.entries[r]["usd"] for r in mine), places=9)
                    g.reserve("later", 0.1)                          # append again
                with SpendGuard(100, "test", led) as g:              # restart once more
                    self.assertEqual((g.state("early-1"), g.state("early-2"), g.state("later")), ("open", "charged", "open"))
                    self.assertAlmostEqual(g.allocation_liability, base + 0.1, places=9)
                c, provs, _, _ = provider_run(tmp, cap=100)          # and the execution can now run normally
                self.assertEqual((c.status, sent + calls(provs)), ("complete", 320))

    @both_modes
    def test_sync_failure_after_a_whole_reservation_still_blocks_the_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "p.ledger.jsonl"
            failing = FailingSync(led, ":r01:research:lab-03:a0")
            with mock.patch.object(journal, sync_seam(), failing), self.assertRaises(STOPPED):
                checked_run(tmp)
            provs, _ = checked_run.last
            self.assertEqual(failing.fired, 1)
            self.assertEqual(provs["lab-03"].calls, 0)               # bytes were all there, but unsynced is not committed
            self.assertEqual(CheckingProvider.violations, [])
            sent = calls(provs)
            with SpendGuard(100, "test", led) as g:
                rid = next(r for r in g.entries if r.endswith(":r01:research:lab-03:a0"))
                self.assertEqual(g.state(rid), "open")               # the line did reach the file: held, not forgotten
                self.assertEqual(sum(e["state"] != "open" for e in g.entries.values()), sent)
            with self.assertRaises(UnresolvedLiability):             # conservative: it must be reconciled (at zero) first
                provider_run(tmp)
            self.assertEqual(calls(provider_run.last[0]), 0)
            with SpendGuard(100, "test", led) as g:
                g.reconcile(rid, 0.0, "never sent: the sync failed before submission")
            c, provs, _, _ = provider_run(tmp)
            self.assertEqual(c.status, "complete")
            self.assertEqual(sent + calls(provs), 320 + 0)           # 7 answered before; that request is sent once, now

    # ---- responses ------------------------------------------------------------------------------------
    KEY = "r03:publication:lab-05"

    @both_modes
    def test_partial_response_write_that_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole, _, ref_cost, _ = provider_run(tmp, name="whole")
            patch, w = faulty([11, 200, 1, 1], ['"prompt_sha256"', self.KEY])
            with patch:
                c, provs, cost, led = provider_run(tmp)
            self.assertEqual(w.fired, 4)
            self.assertEqual(events_text(c.events), events_text(whole.events))
            self.assertEqual((calls(provs), len(attempts(Path(tmp) / "p" / "raw_calls.jsonl"))), (320, 320))
            self.assertAlmostEqual(led["known_charges_usd"], ref_cost, places=9)

    @both_modes
    def test_partial_response_write_that_fails_keeps_the_reservation_held(self):
        for plan in ([40, "zero"], [("raise", 120)]):
            with self.subTest(plan=plan), tempfile.TemporaryDirectory() as tmp:
                whole, _, ref_cost, _ = provider_run(tmp, name="whole")
                patch, w = faulty(plan, ['"prompt_sha256"', self.KEY])
                with patch, self.assertRaises(STOPPED):
                    provider_run(tmp)
                p1, led1 = provider_run.last
                eid = read_execution(Path(tmp) / "p")["execution_id"]
                rid = f"{eid}/t-5:{self.KEY}:a0"
                self.assertIn(rid, led1["open_reservations"])        # answered, but the response never became a record
                with self.assertRaises(UnresolvedLiability):         # so it is not resubmitted on a guess
                    provider_run(tmp)
                self.assertEqual(calls(provider_run.last[0]), 0)
                self.assertGreater(provider_run.last[1]["open_reservations_usd"], 0)
                self.assertEqual(len(list((Path(tmp) / "p").glob("raw_calls.jsonl.torn-*"))), 1)
                with SpendGuard(100, "test", Path(tmp) / "p.ledger.jsonl") as g:
                    for r in g.open_ids():                           # the failed lab, and any lab stopped behind it
                        g.reconcile(r, 0.001)
                    n_rec = sum(e["state"] == "reconciled" for e in g.entries.values())
                c, p3, cost, led = provider_run(tmp)
                self.assertEqual(c.status, "complete")
                self.assertEqual(science(c.events), science(whole.events))
                self.assertAlmostEqual(cost, led["known_charges_usd"], places=9)     # no duplicate charges
                self.assertAlmostEqual(cost, sum(r["cost"] for r in attempts(Path(tmp) / "p" / "raw_calls.jsonl")), places=9)
                self.assertEqual(sum(r["charge_status"] == "reconciled" for r in attempts(Path(tmp) / "p" / "raw_calls.jsonl")), n_rec)

    # ---- settlements ----------------------------------------------------------------------------------
    @both_modes
    def test_partial_settlement_write_that_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole, _, ref_cost, _ = provider_run(tmp, name="whole")
            patch, w = faulty([4, 4, 4], ['"op": "settle"', self.KEY])
            with patch:
                c, provs, cost, led = provider_run(tmp)
            self.assertEqual(w.fired, 3)
            self.assertAlmostEqual(led["known_charges_usd"], ref_cost, places=9)
            self.assertEqual(led["open_reservations"], [])

    @both_modes
    def test_partial_settlement_write_that_fails_is_recovered_from_the_saved_response(self):
        for plan in ([20, "zero"], [("raise", 33)]):
            with self.subTest(plan=plan), tempfile.TemporaryDirectory() as tmp:
                whole, _, ref_cost, _ = provider_run(tmp, name="whole")
                patch, w = faulty(plan, ['"op": "settle"', self.KEY])
                with patch, self.assertRaises(STOPPED):
                    provider_run(tmp)
                p1, led1 = provider_run.last
                eid = read_execution(Path(tmp) / "p")["execution_id"]
                rid = f"{eid}/t-5:{self.KEY}:a0"
                with SpendGuard(100, "test", Path(tmp) / "p.ledger.jsonl") as g:
                    self.assertEqual(g.state(rid), "open")           # still counted in full
                    rep = g.recover()                                # the saved response settles it; no operator
                    self.assertIn(rid, rep["recovered"])
                    unknown = rep["unknown"]
                    for r in unknown:                                # labs stopped behind the failure, if any
                        g.reconcile(r, 0.0)
                c, p2, cost, led = provider_run(tmp)
                self.assertEqual(c.status, "complete")
                recs = [r for r in attempts(Path(tmp) / "p" / "raw_calls.jsonl") if r["key"] == self.KEY]
                self.assertEqual(sum(r["ok"] for r in recs), 1)      # that request was answered once and not sent again
                settles = [r for r in lines(Path(tmp) / "p.ledger.jsonl") if r.get("op") == "settle" and r["id"] == rid]
                self.assertEqual(len(settles), 1)                    # and charged once
                self.assertAlmostEqual(cost, led["known_charges_usd"], places=9)
                if not unknown:
                    self.assertAlmostEqual(cost, ref_cost, places=9)
                    self.assertEqual(calls(p1) + calls(p2), 320)

    # ---- quarantine -----------------------------------------------------------------------------------
    TAIL = '{"op": "reserve", "id": "torn", "allocation": "test", "usd": 0.9, "note": "' + "é\U0001F9EA" * 30

    def torn_ledger(self, tmp):
        led = Path(tmp) / "l.jsonl"
        with SpendGuard(1.0, "test", led) as g:
            g.reserve("a", 0.4)
            g.reserve("b", 0.3)
            g.settle("b", "charged", 0.1)
        with led.open("ab") as f:
            f.write(self.TAIL.encode("utf-8"))
        return led

    @both_modes
    def test_quarantine_written_in_pieces_preserves_every_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = self.torn_ledger(tmp)
            patch, w = faulty([3, 1, 50, 2], ['"id": "torn"'])
            with patch:
                with SpendGuard(1.0, "test", led) as g:
                    self.assertAlmostEqual(g.allocation_liability, 0.5)
                    g.reserve("c", 0.2)
            self.assertEqual(w.fired, 4)
            qs = list(Path(tmp).glob("l.jsonl.torn-*"))
            self.assertEqual(len(qs), 1)
            self.assertEqual(qs[0].read_bytes(), self.TAIL.encode("utf-8"))     # exactly the original tail
            with SpendGuard(1.0, "test", led) as g:
                self.assertEqual((g.state("a"), g.state("b"), g.state("c"), g.state("torn")), ("open", "charged", "open", None))

    @both_modes
    def test_failed_quarantine_write_leaves_the_tail_where_it_was(self):
        for plan in (["zero"], [10, "zero"], [("raise", 25)]):
            with self.subTest(plan=plan), tempfile.TemporaryDirectory() as tmp:
                led = self.torn_ledger(tmp)
                before = led.read_bytes()
                patch, w = faulty(plan, ['"id": "torn"'])
                with patch, self.assertRaises(OSError):
                    SpendGuard(1.0, "test", led)
                self.assertEqual(led.read_bytes(), before)           # not truncated: the tail is still in the journal
                self.assertEqual(list(Path(tmp).glob("l.jsonl.torn-*")), [])     # no half quarantine under the final name
                with self.assertRaises(JournalCorrupt):              # and nothing can be appended past it meanwhile
                    journal.append(led, {"op": "reserve", "id": "x", "allocation": "test", "usd": 0.1})
                with SpendGuard(1.0, "test", led) as g:              # retry: recovery completes
                    self.assertEqual((g.state("a"), g.state("b")), ("open", "charged"))
                    with self.assertRaises(BudgetStop):
                        g.reserve("big", 0.6)
                    g.reserve("c", 0.2)
                qs = list(Path(tmp).glob("l.jsonl.torn-*"))
                self.assertEqual([q.read_bytes() for q in qs], [self.TAIL.encode("utf-8")])
                with SpendGuard(1.0, "test", led) as g:              # later appends are valid; committed ones survived
                    self.assertAlmostEqual(g.allocation_liability, 0.4 + 0.1 + 0.2)
                self.assertEqual(sum(journal.is_recovery(r) for r in lines(led)), 1)

    @both_modes
    def test_quarantine_sync_failure_also_leaves_the_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = self.torn_ledger(tmp)
            before = led.read_bytes()
            state = {"n": 0}

            def bad_sync(fd):
                state["n"] += 1
                if state["n"] == 1:
                    raise OSError(errno.EIO, "injected")
                os.fsync(fd)
            with mock.patch.object(journal, sync_seam(), bad_sync), self.assertRaises(OSError):
                SpendGuard(1.0, "test", led)
            self.assertEqual(led.read_bytes(), before)
            self.assertEqual(list(Path(tmp).glob("l.jsonl.torn-*")), [])
            with SpendGuard(1.0, "test", led) as g:
                self.assertAlmostEqual(g.allocation_liability, 0.5)

    def test_recovery_record_written_in_pieces_and_failing(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = self.torn_ledger(tmp)
            patch, w = faulty([6, "zero"], ["journal_recovery"])     # tail preserved and removed; its note fails halfway
            with patch, self.assertRaises(OSError):
                SpendGuard(1.0, "test", led)
            with SpendGuard(1.0, "test", led) as g:                  # the half note is itself an unfinished tail
                self.assertAlmostEqual(g.allocation_liability, 0.5)
                g.reserve("c", 0.1)
            with SpendGuard(1.0, "test", led) as g:
                self.assertAlmostEqual(g.allocation_liability, 0.6)
            self.assertTrue(any(q.read_bytes() == self.TAIL.encode("utf-8") for q in Path(tmp).glob("l.jsonl.torn-*")))

    def test_an_incomplete_quarantine_file_is_not_trusted(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = Path(tmp) / "l.jsonl"
            with SpendGuard(1.0, "test", led) as g:
                g.reserve("a", 0.4)
            (Path(tmp) / "l.jsonl.torn-0123456789abcdef").write_text("half a ta")   # what the old code could leave
            with self.assertRaises(JournalCorrupt):
                SpendGuard(1.0, "test", led)


if __name__ == "__main__":
    unittest.main()
