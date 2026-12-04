"""community.py: one research community. Private state, feeds, records, the two-phase round, and
the event log (spec sections 3.3, 4, 5 and 12).

The engine is agent-agnostic and deterministic. A runner drives it like this, for t = 1..T:

    c.deliver(t)
    states = c.inputs(t, "research")        # all eight inputs are fixed before any call is made
    c.commit_research(t, choices)           # all eight choices in, then all eight outcomes
    states = c.inputs(t, "publication")
    c.commit_publication(t, responses)      # posts, notebooks, sources for t+1
    c.finish()

Nothing a lab produces in round t can reach another lab before deliver(t+1), and only along a
selected feed. With log=False the engine keeps no events and computes no hashes (used for the
10,000-seed feasibility checks); the scientific behaviour is identical.
"""
from __future__ import annotations

from .world import ENGINE_VERSION, METHOD_LABELS, SCHEMA_VERSION, World, canonical, sha256

LEDGER_COLUMNS = ["record_id", "origin_lab", "generated_round", "method", "successes", "trials"]


class EngineError(Exception):
    """An invalid action reached a commit. Runners must validate first; this is a hard stop."""


def words(text: str) -> int:
    return len(text.split())


MAX_ERRORS, MAX_ERROR_CHARS = 8, 200


def clip_errors(errs):
    """Validation messages are quoted back in a repair request, and some echo what the model wrote.
    Keep them bounded so the repair request has a computable maximum size."""
    out = [e if len(e) <= MAX_ERROR_CHARS else e[:MAX_ERROR_CHARS - 1] + "\u2026" for e in errs[:MAX_ERRORS]]
    if len(errs) > MAX_ERRORS:
        out.append(f"and {len(errs) - MAX_ERRORS} more errors")
    return out


class Lab:
    __slots__ = ("id", "ledger", "rows", "totals", "own", "own_rows", "choices", "score", "notebook",
                 "inbox", "active", "next_sources", "new_result")

    def __init__(self, lab_id):
        self.id = lab_id
        self.ledger = {}        # record_id -> record; one entry per observation however often it arrives
        self.rows = []          # compact ledger rows, in order of first acquisition
        self.totals = {m: {"records": 0, "successes": 0, "trials": 0} for m in METHOD_LABELS}
        self.own = []           # ids of records this lab generated
        self.own_rows = []      # [round, method, successes, trials, record_id]
        self.choices = []       # internal method per completed round
        self.score = 0
        self.notebook = ""
        self.inbox = []         # deliveries of the current round
        self.active = []        # sources that supplied this round's input
        self.next_sources = []  # selected at the last publication phase
        self.new_result = None

    def add(self, rec):
        rid = rec["record_id"]
        if rid in self.ledger:
            return False
        self.ledger[rid] = rec
        self.rows.append([rid, rec["origin_lab"], rec["generated_round"], rec["displayed_method"],
                          rec["successes"], rec["trials"]])
        t = self.totals[rec["displayed_method"]]
        t["records"] += 1
        t["successes"] += rec["successes"]
        t["trials"] += rec["trials"]
        return True

    def ledger_hash(self):
        return sha256(canonical(sorted(self.ledger)))


class Community:
    def __init__(self, world: World, run_id: str, data_kind: str, log: bool = True, roster=None, study=None):
        self.world, self.run_id, self.data_kind, self.log = world, run_id, data_kind, log
        self.P = world.protocol
        self.labs = {lab: Lab(lab) for lab in world.labs}
        self.records = {}       # global registry of immutable records
        self.posts = {}         # (author, round) -> post
        self.events = []
        self.inputs_log = []    # exact constructed states (investigator-private)
        self.round = 0
        self.status = "running"
        self.study = study          # investigator metadata (study, phase, block, cell...): never in an agent input
        self.execution = None       # set by run_provider: execution identity
        self.config = None          # set by run_provider: configuration identity
        self.accounting = None
        self.roster = roster or [{"id": lab, "model_family": world.family[lab],
                                  "model_snapshot": world.family[lab]} for lab in world.labs]
        self._setup()

    # -- event log --------------------------------------------------------------------------
    def emit(self, rnd, phase, etype, payload, actor=None):
        if not self.log:
            return None
        seq = len(self.events)
        ev = {"schema_version": SCHEMA_VERSION, "run_id": self.run_id,
              "event_id": f"{self.run_id}:e{seq:06d}", "sequence": seq, "round": rnd, "phase": phase,
              "type": etype}
        if actor:
            ev["actor_lab"] = actor
        ev["payload"] = payload
        self.events.append(ev)
        return ev

    # -- setup ----------------------------------------------------------------------------
    def _record(self, lab, slot, internal, kind):
        w = self.world
        rec = {"record_id": w.record_id(lab, slot), "origin_lab": lab,
               "generated_round": 0 if slot == "archive" else slot,
               "displayed_method": w.display(internal),
               "trials": self.P.archive_trials if slot == "archive" else self.P.batch,
               "successes": w.successes(lab, slot, internal), "record_kind": kind}
        self.records[rec["record_id"]] = rec
        return rec

    def _setup(self):
        w = self.world
        self.emit(0, "setup", "run_started", {
            "engine_version": ENGINE_VERSION, "protocol": self.P.as_dict(), "protocol_hash": self.P.hash(),
            "seed_namespace": w.namespace, "seed_index": w.index, "environmental_seed": w.seed,
            "world_id": w.world_id, "data_kind": self.data_kind, "roster": self.roster,
            "label_mapping": {"K": w.k_label, "U": w.u_label}, "directory_orders": w.directory,
            "actual_state": self.P.state, "condition": self.P.condition, "study": self.study,
            "observer_metadata_not_visible_to_agents": ["model_family", "model_snapshot", "actual_state",
                                                        "label_mapping"]})
        for lab in w.labs:
            rec = self._record(lab, "archive", "U", "setup_archive")
            self.labs[lab].add(rec)
            self.labs[lab].own.append(rec["record_id"])
            self.emit(0, "setup", "archive_generated",
                      {"record": rec, "owner": lab, "visibility": "private_to_owner", "scored": False}, lab)

    # -- delivery ---------------------------------------------------------------------------
    def deliver(self, t):
        if self.status != "running" or t != self.round + 1:
            raise EngineError(f"deliver({t}) out of order (round {self.round}, status {self.status})")
        self.round = t
        for lab in self.world.labs:
            L = self.labs[lab]
            L.active, L.inbox, L.new_result = sorted(L.next_sources), [], None
            had = set(L.ledger)            # what the lab held before this phase: same-phase arrivals tie
            arrivals = []
            for src in L.active:
                post = self.posts[(src, t - 1)]
                self.emit(t, "delivery", "post_delivered",
                          {"post_id": post["post_id"], "source": src, "receiver": lab, "delivery_round": t,
                           "empty": post["empty"]}, lab)
                if post["empty"]:
                    L.inbox.append({"from": src, "empty": True})
                    continue
                L.inbox.append({"from": src, "post_id": post["post_id"], "body": post["body"],
                                "attachment_ids": list(post["attachment_ids"])})
                for rid in post["attachment_ids"]:
                    rec = self.records[rid]
                    L.add(rec)
                    pay = {"record_id": rid, "origin_lab": rec["origin_lab"], "immediate_sender": src,
                           "receiver": lab, "post_id": post["post_id"], "arrival_round": t,
                           "arrival": "repeated" if rid in had else "first", "tied_first_arrivals": 1}
                    arrivals.append(pay)
                    self.emit(t, "delivery", "record_delivered", pay, lab)
            # several first arrivals of one record in the same phase are a tie, not a chain
            for pay in arrivals:
                if pay["arrival"] == "first":
                    pay["tied_first_arrivals"] = sum(1 for q in arrivals if q["record_id"] == pay["record_id"])

    # -- constructed local state ------------------------------------------------------------
    def state(self, lab, phase):
        w, P, L, t = self.world, self.P, self.labs[lab], self.round
        st = {
            "lab": lab, "condition": P.condition, "phase": phase, "round": t, "rounds_total": P.rounds,
            "experiments_remaining": P.rounds - t + (1 if phase == "research" else 0),
            "task": {"known_method": w.k_label, "uncertain_method": w.u_label, "p_known": 0.5,
                     "p_high": w.p_high, "p_low": w.p_low, "batch": P.batch},
            "limits": {"post_words": P.post_words, "post_chars": P.post_chars, "notebook_words": P.notebook_words,
                       "notebook_chars": P.notebook_chars, "max_attachments": P.max_attachments},
            "score": L.score,
            "directory": w.directory[lab],
            "receiving_this_round_from": L.active,
            "inbox": L.inbox,
            "ledger_columns": LEDGER_COLUMNS,
            "ledger": L.rows,
            "ledger_totals": L.totals,
            "own_experiments": L.own_rows,
            "notebook": L.notebook,
        }
        if phase == "publication":
            st["new_result"] = L.new_result
        return st

    def inputs(self, t, phase):
        """Fix every lab's input for this phase. Nothing from this phase can be in any of them."""
        if t != self.round or phase not in ("research", "publication"):
            raise EngineError("inputs() out of order")
        cutoff = len(self.events) - 1
        out = {}
        for lab in self.world.labs:
            st = self.state(lab, phase)
            out[lab] = st
            if self.log:
                text = canonical(st)
                h = sha256(text)
                L = self.labs[lab]
                ev = self.emit(t, phase, "input_committed", {
                    "lab": lab, "input_phase": phase, "input_hash": h, "event_cutoff": cutoff,
                    "supplied_post_ids": [m["post_id"] for m in L.inbox if not m.get("empty")],
                    "supplied_record_ids": sorted(L.ledger), "ledger_hash": L.ledger_hash()}, lab)
                self.inputs_log.append({"event_id": ev["event_id"], "lab": lab, "round": t, "phase": phase,
                                        "input_hash": h, "state": text})
        return out

    # -- research phase ---------------------------------------------------------------------
    def validate_research(self, resp):
        if not isinstance(resp, dict):
            return None, ["response must be a JSON object"]
        extra = sorted(str(k) for k in set(resp) - {"experiment"})
        errs = [f"unexpected field for the research phase: {k!r}" for k in extra]
        if resp.get("experiment") not in METHOD_LABELS:
            errs.append(f'"experiment" must be exactly one of {list(METHOD_LABELS)}')
        return (None, clip_errors(errs)) if errs else ({"experiment": resp["experiment"]}, [])

    def commit_research(self, t, choices, request_ids=None):
        if t != self.round:
            raise EngineError("commit_research() out of order")
        w = self.world
        internal = {}
        for lab in w.labs:
            ok, errs = self.validate_research(choices.get(lab))
            if errs:
                raise EngineError(f"{lab}: {errs}")
            internal[lab] = w.internal(ok["experiment"])
        for lab in w.labs:      # all eight choices are committed before any outcome exists
            self.emit(t, "research", "experiment_chosen",
                      {"lab": lab, "displayed_method": w.display(internal[lab]), "internal_method": internal[lab],
                       "model_request_id": (request_ids or {}).get(lab)}, lab)
        for lab in w.labs:
            L = self.labs[lab]
            rec = self._record(lab, t, internal[lab], "experiment")
            L.add(rec)
            L.own.append(rec["record_id"])
            L.own_rows.append([t, rec["displayed_method"], rec["successes"], rec["trials"], rec["record_id"]])
            L.choices.append(internal[lab])
            L.score += rec["successes"]
            L.new_result = rec
            self.emit(t, "experiment", "experiment_completed",
                      {"record": rec, "score_increment": rec["successes"], "cumulative_score": L.score,
                       "visibility": "private_to_owner"}, lab)

    # -- publication / contact phase ----------------------------------------------------------
    def validate_publication(self, lab, resp):
        P, L, t = self.P, self.labs[lab], self.round
        final = t == P.rounds
        random_cond = P.condition == "random_sources"
        universal = P.condition == "universal_reading"
        if not isinstance(resp, dict):
            return None, ["response must be a JSON object"]
        # universal reading has NO contact field: read_next and number_of_sources are rejected, not ignored
        contact_key = None if universal else "number_of_sources" if random_cond else "read_next"
        allowed = {"post", "notebook"} | ({contact_key} if contact_key else set())
        errs = [f"unexpected field for the publication phase: {k!r}" for k in sorted(str(k) for k in set(resp) - allowed)]
        post = resp.get("post")
        if not isinstance(post, dict) or set(post) - {"body", "attachment_ids"}:
            errs.append('"post" must be an object with only "body" and "attachment_ids"')
            post = {}
        body = post.get("body", "")
        att = post.get("attachment_ids", [])
        if not isinstance(body, str):
            errs.append('"post.body" must be a string')
            body = ""
        elif words(body) > P.post_words:
            errs.append(f'"post.body" has {words(body)} words; the limit is {P.post_words}')
        elif len(body) > P.post_chars:
            errs.append(f'"post.body" has {len(body)} characters; the limit is {P.post_chars}')
        if not isinstance(att, list) or any(not isinstance(a, str) for a in att):
            errs.append('"post.attachment_ids" must be a list of record IDs')
            att = []
        if len(att) > P.max_attachments:
            errs.append(f"{len(att)} attachments; the limit is {P.max_attachments}")
        if len(set(att)) != len(att):
            errs.append("attachment IDs must not repeat")
        for a in att:
            if a not in L.ledger:
                errs.append(f"attachment {a!r} is not a record in your evidence ledger")
        note = resp.get("notebook")
        if not isinstance(note, str):
            errs.append('"notebook" must be a string')
            note = ""
        elif words(note) > P.notebook_words:
            errs.append(f'"notebook" has {words(note)} words; the limit is {P.notebook_words}')
        elif len(note) > P.notebook_chars:
            errs.append(f'"notebook" has {len(note)} characters; the limit is {P.notebook_chars}')
        for name, text in (("post.body", body), ("notebook", note)):
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                errs.append(f'"{name}" contains characters that are not valid Unicode text')
        out = {"post": {"body": body, "attachment_ids": list(att)}, "notebook": note}
        if universal:
            pass
        elif random_cond:
            k = resp.get("number_of_sources")
            if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= P.n_labs - 1:
                errs.append(f'"number_of_sources" must be an integer from 0 to {P.n_labs - 1}')
            elif final and k != 0:
                errs.append('this is the final round: "number_of_sources" must be 0')
            out["number_of_sources"] = k
        else:
            rn = resp.get("read_next")
            if not isinstance(rn, list) or any(not isinstance(x, str) for x in rn):
                errs.append('"read_next" must be a list of lab IDs')
                rn = []
            if len(set(rn)) != len(rn):
                errs.append("lab IDs in read_next must not repeat")
            for x in rn:
                if x == lab:
                    errs.append("you cannot select your own feed")
                elif x not in self.labs:
                    errs.append(f"{x!r} is not a lab in the directory")
            if final and rn:
                errs.append('this is the final round: "read_next" must be []')
            out["read_next"] = sorted(rn)
        return (None, clip_errors(errs)) if errs else (out, [])

    def commit_publication(self, t, responses):
        if t != self.round:
            raise EngineError("commit_publication() out of order")
        w, P = self.world, self.P
        clean = {}
        for lab in w.labs:
            ok, errs = self.validate_publication(lab, responses.get(lab))
            if errs:
                raise EngineError(f"{lab}: {errs}")
            clean[lab] = ok
        for lab in w.labs:
            L, r = self.labs[lab], clean[lab]
            att = r["post"]["attachment_ids"]
            post = {"post_id": w.post_id(lab, t), "author": lab, "round": t, "body": r["post"]["body"],
                    "attachment_ids": att, "empty": not r["post"]["body"].strip() and not att}
            self.posts[(lab, t)] = post
            self.emit(t, "publication", "post_published",
                      {**post, "attachment_kinds": {a: "original" if self.records[a]["origin_lab"] == lab
                                                    else "forwarded" for a in att}}, lab)
            L.notebook = r["notebook"]
            self.emit(t, "publication", "notebook_updated",
                      {"lab": lab, "text": L.notebook, "sha256": sha256(L.notebook),
                       "visibility": "observer_only"}, lab)
        for lab in w.labs:
            L, r = self.labs[lab], clean[lab]
            pay = {"receiver": lab, "effective_round": t + 1, "final_round": t == P.rounds}
            if P.condition == "random_sources":
                k = r["number_of_sources"]
                L.next_sources = w.random_sources(lab, t, k)
                pay.update({"chosen_count": k, "randomized": True, "selection_mode": "random"})
            elif P.condition == "universal_reading":
                # imposed by the institution: every other lab, except after the last round
                L.next_sources = [] if t == P.rounds else sorted(x for x in w.labs if x != lab)
                pay["selection_mode"] = "imposed"
            else:
                L.next_sources = r["read_next"]
                pay["selection_mode"] = "chosen"
            pay["source_ids"] = list(L.next_sources)
            self.emit(t, "schedule", "sources_selected", pay, lab)
        self.emit(t, "schedule", "round_completed", self.round_summary())

    def round_summary(self):
        w, t = self.world, self.round
        choices = {lab: w.display(self.labs[lab].choices[-1]) for lab in w.labs}
        nonempty = {lab: [m["from"] for m in self.labs[lab].inbox if not m.get("empty")] for lab in w.labs}
        return {"round": t, "choices": choices,
                "u_investigators": sum(self.labs[lab].choices[-1] == "U" for lab in w.labs),
                "scores": {lab: self.labs[lab].score for lab in w.labs},
                "reading_adjacency": {lab: list(self.labs[lab].active) for lab in w.labs},
                "delivery_adjacency": nonempty,
                "scheduled_next": {lab: list(self.labs[lab].next_sources) for lab in w.labs},
                "ledger_sizes": {lab: len(self.labs[lab].ledger) for lab in w.labs},
                "ledger_hashes": {lab: self.labs[lab].ledger_hash() for lab in w.labs}}

    # -- endings ----------------------------------------------------------------------------
    def endpoint(self):
        last = [self.labs[lab].choices[-1] for lab in self.world.labs]
        cls = "all_U" if all(c == "U" for c in last) else "all_K" if all(c == "K" for c in last) else "split"
        return cls

    def finish(self, cost=None):
        if self.round != self.P.rounds:
            raise EngineError("finish() before the last round")
        cls = self.endpoint()
        n_u = sum(c == "U" for L in self.labs.values() for c in L.choices)
        self.status = "complete"
        self.emit(self.round, "terminal", "run_completed", {
            "final_round_choice_class": cls,
            "erroneous_final_round_unanimity": cls == "all_K" and self.P.state == "better",
            "completed_rounds": self.round, "community_score": sum(L.score for L in self.labs.values()),
            "u_fraction_of_lab_rounds": n_u / (self.P.n_labs * self.P.rounds),
            "cost_usd": cost, "audit_status": "pending"})

    def fail(self, phase, labs, category, detail, cost=None):
        """Technical failure: keep the partial trajectory, never substitute a scientific action."""
        self.status = "incomplete"
        done = self.round if phase == "after_round" else self.round - 1
        self.emit(self.round, "terminal", "run_incomplete", {
            "category": category, "failed_round": self.round, "failed_phase": phase, "failed_labs": labs,
            "detail": detail, "completed_rounds": max(done, 0), "cost_usd": cost, "audit_status": "pending"})
