"""rule_based.py: cheap computational baselines (spec section 11.1). No language, no model calls.

Each baseline lab is a myopic Bayesian on its own authenticated ledger: it runs the uncertain
method when that has the higher expected success rate, the known method when lower, and flips a
keyed fair coin on an exact tie. It publishes its latest own record every round. Reading policy:

    none    never selects a source
    all     selects all seven other labs every round
    random  selects each other lab independently with probability 1/2 each round

These establish how the task and the message timing behave. They are not predictions about LLMs.
They read only the constructed state, exactly what a model would be given.
"""
from ..engine.world import stream


class BaselineAgent:
    kind = "computational_baseline"

    def __init__(self, reading, seed, lab, share_archive=False):
        if reading not in ("none", "all", "random"):
            raise ValueError(reading)
        self.reading, self.share_archive = reading, share_archive
        self.key = ("baseline-agent", reading, seed, lab)

    def rng(self, st):
        """Ties and random reading only. Keyed by round and phase, so the agent holds no state."""
        return stream(*self.key, st["round"], st["phase"])

    def research(self, st):
        u = st["task"]["uncertain_method"]
        tot = st["ledger_totals"][u]
        d = 2 * tot["successes"] - tot["trials"]
        pick_u = d > 0 or (d == 0 and self.rng(st).random() < 0.5)
        return {"experiment": u if pick_u else st["task"]["known_method"]}

    def publication(self, st):
        att = [st["new_result"]["record_id"]]
        if self.share_archive and st["round"] == 1:
            att.append(st["ledger"][0][0])          # the lab's own setup archive
        final = st["experiments_remaining"] == 0
        if final or self.reading == "none":
            chosen = []
        elif self.reading == "all":
            chosen = list(st["directory"])
        else:
            rng = self.rng(st)
            chosen = [x for x in sorted(st["directory"]) if rng.random() < 0.5]
        out = {"post": {"body": "", "attachment_ids": att}, "notebook": ""}
        if st["condition"] == "universal_reading":
            return out                     # no contact field under imposed universal reading
        if st["condition"] == "random_sources":
            out["number_of_sources"] = len(chosen)
        else:
            out["read_next"] = chosen
        return out


# ---------------------------------------------------------------------------------------------
# Shape of Inquiry reference policies (shape-of-inquiry/v1, spec section 7.1)
# ---------------------------------------------------------------------------------------------
REFERENCE_VERSION = "soi-reference/1"
CYCLE_NEIGHBOURS = 1          # each lab reads the lab before and the lab after it on the fixed eight-lab cycle


def evidence_balance(st):
    """B = sum(2 * successes - trials) over the distinct U records in the lab's ledger (archive included).
    The ledger holds each record once, so the totals are already deduplicated."""
    tot = st["ledger_totals"][st["task"]["uncertain_method"]]
    return 2 * tot["successes"] - tot["trials"]


def reference_attachments(st):
    """The current own experimental record, then up to three most recent distinct eligible U records
    other than it: by descending generated round, ties by ascending record ID."""
    cur = st["new_result"]["record_id"]
    u = st["task"]["uncertain_method"]
    older = sorted((row for row in st["ledger"] if row[3] == u and row[0] != cur), key=lambda r: (-r[2], r[0]))
    return [cur] + [row[0] for row in older[:3]]


class ReferenceAgent:
    """choice:  "greedy" = posterior-greedy on the authenticated ledger, exact ties to U;
                "flip"   = the same choice, replaced by the OTHER method with probability 0.10 each
                           round (not a uniform draw over both methods).
       reading: "none", "all" (run under the engine's universal_reading policy), or "cycle".
    Publishes empty text with reference_attachments. The flip draw is keyed by seed, lab and round
    only, so matched comparisons across delta, state and reading share the same draws."""
    kind = "computational_baseline"
    FLIP = 0.10

    def __init__(self, choice, reading, seed, lab, labs):
        if choice not in ("greedy", "flip") or reading not in ("none", "all", "cycle"):
            raise ValueError((choice, reading))
        self.choice, self.reading, self.seed, self.lab = choice, reading, seed, lab
        i = labs.index(lab)
        self.neighbours = sorted({labs[(i - 1) % len(labs)], labs[(i + 1) % len(labs)]})

    def research(self, st):
        u, k = st["task"]["uncertain_method"], st["task"]["known_method"]
        pick_u = evidence_balance(st) >= 0                       # B = 0 is a tie: to U
        if self.choice == "flip" and stream(REFERENCE_VERSION, "flip", self.seed, self.lab, st["round"]).random() < self.FLIP:
            pick_u = not pick_u
        return {"experiment": u if pick_u else k}

    def publication(self, st):
        out = {"post": {"body": "", "attachment_ids": reference_attachments(st)}, "notebook": ""}
        if st["condition"] == "universal_reading":
            return out
        final = st["experiments_remaining"] == 0
        out["read_next"] = [] if final or self.reading == "none" else list(self.neighbours) if self.reading == "cycle" \
            else sorted(st["directory"])
        return out


def reference_condition(reading):
    """Which engine policy a reference runs under: "all" uses the institution's own universal
    reading, so its delivery semantics are exactly the model condition's."""
    return "universal_reading" if reading == "all" else "chosen_sources"
