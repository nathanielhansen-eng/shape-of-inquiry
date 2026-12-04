"""regimes.py: the three communication regimes of the pilot, as an extension of the unchanged netform engine.

    chosen_sources   the parent's condition, unchanged in code and in wording
    imposed_all      every lab is assigned all seven other labs as sources ("universal reception")
    imposed_ring     every lab is assigned its two neighbours on a fixed eight-lab cycle

No parent file is edited. Importing this module REGISTERS, in the running process only:
  - two condition names in netform.engine.world.CONDITIONS;
  - two seed namespaces (the pilot's and a fixture one) in NAMESPACES and BOUNDED;
  - the instruction text, publication text, final-round text and response schema of the two imposed
    conditions in netform.agents.prompts.
The parent's own three conditions render exactly as before. prompts.templates_hash() differs once this module is
imported, because it now covers the two added texts; every configuration of this study is built with it imported.

The two imposed arms share ONE instruction template. They differ in one number (how many of the seven other
labs are assigned) and in which labs arrive. Neither arm is told why, and neither is advised how to explore.

Forwarding is unchanged in every arm: a post may attach up to four records from the writer's ledger, including
records it received. The ring restricts whose POSTS a lab receives, not which records can reach it.
"""
from __future__ import annotations

from netform.agents import prompts as PR
from netform.engine import world as W
from netform.engine.community import Community, EngineError, clip_errors
from netform.engine.world import Protocol, World, sha256, stream

REGIME_VERSION = "regimes-engine/1"
STUDY_ID = "shape-of-inquiry-regimes/v1"
IMPOSED = ("imposed_all", "imposed_ring")
ARMS = {"universal": "imposed_all", "chosen": "chosen_sources", "ring": "imposed_ring"}
RING_NEIGHBOURS = 2
PILOT_NAMESPACE, FIXTURE_NAMESPACE = "regimes_pilot", "regimes_fixture"
NEW_NAMESPACES = {PILOT_NAMESPACE: 70_000_000, FIXTURE_NAMESPACE: 71_000_000}

IMPOSED_TEMPLATE = (
    "You have a directory of other labs. You are assigned {n} of the {m} other labs as your sources, fixed for all "
    "rounds. Beginning in round 2, you receive the previous round's post from each assigned source and from no "
    "other lab; your state lists them under \"receiving_this_round_from\". You do not choose sources. Assignments "
    "are mutual: if another round remains, the post you write this round goes to your assigned sources and to no "
    "other lab. Posts may attach authentic records already available to the writer. A repeated record is the same "
    "observation, not another experiment. Your experimental results are not automatically shared: other labs see "
    "only the records you attach and the claims in your post.")
N_OTHERS = 7
ASSIGNED = {"imposed_all": N_OTHERS, "imposed_ring": RING_NEIGHBOURS}


def install():
    """Idempotent registration. See the module docstring for exactly what it adds."""
    for c in IMPOSED:
        if c not in W.CONDITIONS:
            W.CONDITIONS = W.CONDITIONS + (c,)
        PR.COMMUNICATION[c] = IMPOSED_TEMPLATE.format(n=ASSIGNED[c], m=N_OTHERS)
        PR.PUBLICATION[c] = PR.PUBLICATION["universal_reading"]
        PR.FINAL[c] = PR.FINAL["universal_reading"]
        PR.SCHEMAS[f"publication.{c}"] = PR.SCHEMAS["publication.universal_reading"]
    for name, base in NEW_NAMESPACES.items():
        if W.NAMESPACES.setdefault(name, base) != base:
            raise RuntimeError(f"seed namespace {name!r} is already registered with another base")
        if name not in W.BOUNDED:
            W.BOUNDED = W.BOUNDED + (name,)
    used = sorted(W.NAMESPACES.values())
    if len(set(used)) != len(used):
        raise RuntimeError("two seed namespaces share a base")


install()


def ring_order(seed, labs):
    """The labs in their order around the cycle. Its own keyed substream: the key holds the seed and nothing about
    outcomes, archives, models or the condition, so positions are independent of starting evidence and are the
    same world-level assignment whichever arm is run."""
    order = list(labs)
    stream(REGIME_VERSION, "ring-position", seed).shuffle(order)
    return order


def assigned_sources(condition, seed, labs):
    """{lab: sorted sources} for an imposed condition; None when labs choose."""
    if condition == "imposed_all":
        return {lab: sorted(x for x in labs if x != lab) for lab in labs}
    if condition == "imposed_ring":
        order, n = ring_order(seed, labs), len(labs)
        return {lab: sorted({order[(i - 1) % n], order[(i + 1) % n]}) for i, lab in enumerate(order)}
    return None


class RegimeWorld(World):
    def __init__(self, protocol: Protocol, namespace, index, families=None, u_label=None):
        super().__init__(protocol, namespace, index, families, u_label)
        self.ring_order = ring_order(self.seed, self.labs)
        self.sources = assigned_sources(protocol.condition, self.seed, self.labs)


class RegimeCommunity(Community):
    """The parent community, with the two imposed conditions added. Under chosen_sources (and the parent's other
    conditions) every method is the parent's."""

    def validate_publication(self, lab, resp):
        if self.P.condition not in IMPOSED:
            return super().validate_publication(lab, resp)
        # No contact field, exactly as under the parent's universal reading: read_next and number_of_sources are
        # rejected, not ignored. Everything else is checked by the parent's own validator.
        if not isinstance(resp, dict):
            return None, ["response must be a JSON object"]
        errs = [f"unexpected field for the publication phase: {k!r}"
                for k in sorted(str(k) for k in set(resp) - {"post", "notebook"})]
        inner = {k: resp[k] for k in ("post", "notebook") if k in resp}
        ok, more = super().validate_publication(lab, {**inner, "read_next": []})
        errs += more
        if errs:
            return None, clip_errors(errs)
        ok.pop("read_next")
        return ok, []

    def commit_publication(self, t, responses):
        if self.P.condition not in IMPOSED:
            return super().commit_publication(t, responses)
        # The parent's commit, with the source schedule replaced by the world's fixed assignment.
        # tests/test_regimes.py requires imposed_all to reproduce the parent's universal_reading run exactly.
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
                      {"lab": lab, "text": L.notebook, "sha256": sha256(L.notebook), "visibility": "observer_only"}, lab)
        for lab in w.labs:
            L = self.labs[lab]
            L.next_sources = [] if t == P.rounds else list(w.sources[lab])
            self.emit(t, "schedule", "sources_selected",
                      {"receiver": lab, "effective_round": t + 1, "final_round": t == P.rounds,
                       "assignment": P.condition, "source_ids": list(L.next_sources)}, lab)
        self.emit(t, "schedule", "round_completed", self.round_summary())


def realized_density(events, n_labs=8):
    """Share of possible directed source receptions actually scheduled, over the rounds in which a reception can
    affect a later research decision (deliveries in rounds 2..T). Final-round selections are excluded."""
    T = events[0]["payload"]["protocol"]["rounds"]
    got = sum(len(e["payload"]["source_ids"]) for e in events if e["type"] == "sources_selected" and e["round"] < T)
    rounds = max((e["round"] for e in events if e["type"] == "sources_selected" and e["round"] < T), default=0)
    return got / (n_labs * (n_labs - 1) * rounds) if rounds else None
