"""world.py: the two-state task, keyed randomness, and per-seed assignments (spec sections 3 and 10).

Every random quantity is a pure function of a key, so nothing depends on the order of agent calls,
on retries, on how many posts were written, or on which sources were chosen. A counterpart run with
the same environmental seed shares the same potential outcomes.

Internal method names are "K" (known, p = 0.5) and "U" (uncertain, p = 0.5 +/- delta). Agents only
ever see the displayed labels "Method A" / "Method B".
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass

ENGINE_VERSION = "netform-engine/1.0"
SCHEMA_VERSION = "research-network-replay/1.0"
METHOD_LABELS = ("Method A", "Method B")

# Disjoint seed namespaces (spec section 10). environmental_seed = base + index, index >= 1.
NAMESPACES = {
    "dev": 1_000_000,            # development and cost calibration
    "core": 2_000_000,           # held-out main cohort: do not run before the protocol is frozen
    "fixture": 9_000_000,        # illustrative synthetic fixtures only
    "feasibility": 10_000_000,   # computer-only delta checks (section 11.1)
    "feasibility_confirm": 30_000_000,  # fresh seeds confirming the selected delta
    # The Shape of Inquiry (shape-of-inquiry/v1). Disjoint from every legacy range above: the legacy
    # feasibility runs used indices up to about 5.0e6 above their bases (10.0e6..15.1e6, 30.0e6..32.1e6).
    "soi_dev": 50_000_000,           # paid development and cost calibration (no main outcomes)
    "soi_main": 51_000_000,          # held-out main pilot: locked until the study freeze validates
    "soi_fixture": 52_000_000,       # synthetic fixtures only
    "soi_calibration": 60_000_000,   # computational condition selection
    "soi_confirmation": 80_000_000,  # fresh seeds confirming the selected pair
}
NAMESPACE_SPAN = 1_000_000  # indices in bounded namespaces must stay below this
BOUNDED = ("dev", "core", "fixture", "soi_dev", "soi_main", "soi_fixture", "soi_calibration", "soi_confirmation")
CONDITIONS = ("chosen_sources", "random_sources", "universal_reading")


def canonical(obj) -> str:
    """Deterministic JSON used for every content hash."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest(*key) -> bytes:
    return hashlib.sha256("\x1f".join(str(k) for k in key).encode("utf-8")).digest()


def uniform(*key) -> float:
    """Uniform [0, 1) determined by the key alone."""
    return int.from_bytes(_digest(*key)[:8], "big") / 2.0 ** 64


def stream(*key) -> random.Random:
    """An independent substream for shuffles and draws (never used for outcomes)."""
    return random.Random(int.from_bytes(_digest(*key)[:16], "big"))


@dataclass(frozen=True)
class Protocol:
    n_labs: int = 8
    rounds: int = 20
    batch: int = 10               # n: applications per experimental round
    delta: float = 0.05           # selected by the declared feasibility rule (the spec's prospective
                                  # 0.025 failed it; see feasibility/feasibility.md). Not yet frozen.
    archive_trials: int = 10      # private setup observations of U per lab
    post_words: int = 100
    notebook_words: int = 200
    # Character limits (Unicode code points) on the two free-text fields. Word counts alone do not
    # bound size: one unbroken string is one "word". These are institutional constraints, stated to
    # the agents, and they make the largest possible request computable (agents/prompts.py).
    post_chars: int = 1000
    notebook_chars: int = 2000
    max_attachments: int = 4
    window: int = 5               # trailing window for weighted delivery network
    condition: str = "chosen_sources"   # reading policy: see CONDITIONS
    state: str = "better"         # actual state of U: "better" or "worse"

    def as_dict(self):
        return asdict(self)

    def hash(self) -> str:
        return sha256(canonical({"engine_version": ENGINE_VERSION, **self.as_dict()}))


def label_for(namespace: str, index: int) -> str:
    """Displayed label of the uncertain method. Balanced within each block of twenty indices
    (1-20, 21-40, ...) by a keyed shuffle, so the twenty main seeds are split ten/ten."""
    block, pos = divmod(index - 1, 20)
    labels = [METHOD_LABELS[0]] * 10 + [METHOD_LABELS[1]] * 10
    stream(ENGINE_VERSION, "label-mapping", namespace, block).shuffle(labels)
    return labels[pos]


class World:
    """One environmental seed: potential outcomes plus the per-seed assignments."""

    def __init__(self, protocol: Protocol, namespace: str, index: int, families=None, u_label=None):
        if namespace not in NAMESPACES:
            raise ValueError(f"unknown seed namespace {namespace!r}")
        if index < 1 or (namespace in BOUNDED and index >= NAMESPACE_SPAN):
            raise ValueError("seed index out of range for its namespace")
        if protocol.condition not in CONDITIONS:
            raise ValueError(f"unknown condition {protocol.condition!r}")
        if protocol.state not in ("better", "worse"):
            raise ValueError(f"unknown state {protocol.state!r}")
        if not 0 < protocol.delta < 0.5:
            raise ValueError(f"delta must lie strictly between 0 and 0.5, got {protocol.delta!r}")
        self.protocol = protocol
        self.namespace, self.index = namespace, index
        self.seed = NAMESPACES[namespace] + index
        self.world_id = f"world-{index:04d}"
        n = protocol.n_labs
        self.labs = [f"lab-{i:02d}" for i in range(1, n + 1)]
        # model-slot assignment: which family sits in which lab (evidence slot). Own substream;
        # the key has no condition in it, so both conditions share the population assignment.
        fam = sorted(families) if families else ["family-1"] * (n // 2) + ["family-2"] * (n - n // 2)
        if len(fam) != n:
            raise ValueError(f"roster has {len(fam)} entries; the protocol needs {n}")
        stream(ENGINE_VERSION, "model-slot", self.seed).shuffle(fam)
        self.family = dict(zip(self.labs, fam))
        # directory order: independent per lab, fixed within the run
        self.directory = {}
        for lab in self.labs:
            others = [x for x in self.labs if x != lab]
            stream(ENGINE_VERSION, "directory", self.seed, lab).shuffle(others)
            self.directory[lab] = others
        self.u_label = u_label or label_for(namespace, index)
        if self.u_label not in METHOD_LABELS:
            raise ValueError(f"bad displayed label {self.u_label!r}")
        self.k_label = METHOD_LABELS[1 - METHOD_LABELS.index(self.u_label)]
        d = protocol.delta
        self.p_high, self.p_low = 0.5 + d, 0.5 - d
        self.p_u = self.p_high if protocol.state == "better" else self.p_low

    # -- labels ---------------------------------------------------------------------------
    def display(self, internal: str) -> str:
        return self.u_label if internal == "U" else self.k_label

    def internal(self, label: str) -> str:
        if label == self.u_label:
            return "U"
        if label == self.k_label:
            return "K"
        raise ValueError(f"not a displayed method label: {label!r}")

    # -- potential outcomes -----------------------------------------------------------------
    def trial(self, lab: str, slot, method: str, i: int) -> bool:
        """Potential outcome of trial i. slot is the round number, or "archive" for setup evidence
        (a separate substream: setup outcomes are never reused as experimental outcomes)."""
        tag = "setup-archive" if slot == "archive" else "outcome"
        p = self.p_u if method == "U" else 0.5
        return uniform(ENGINE_VERSION, tag, self.seed, lab, slot, method, i) < p

    def successes(self, lab: str, slot, method: str) -> int:
        n = self.protocol.archive_trials if slot == "archive" else self.protocol.batch
        return sum(self.trial(lab, slot, method, i) for i in range(n))

    def random_sources(self, lab: str, t: int, k: int):
        """Random-contact condition: k distinct other labs, uniform without replacement."""
        others = sorted(x for x in self.labs if x != lab)
        return sorted(stream(ENGINE_VERSION, "random-contacts", self.seed, lab, t).sample(others, k))

    def record_id(self, lab: str, slot) -> str:
        return f"{self.world_id}:{lab}:archive" if slot == "archive" else f"{self.world_id}:{lab}:experiment-{slot:02d}"

    def post_id(self, lab: str, t: int) -> str:
        return f"{self.world_id}:{lab}:post-{t:02d}"
