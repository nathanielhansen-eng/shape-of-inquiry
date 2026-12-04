"""synthetic.py: scripted agents for the SYNTHETIC FIXTURE. Not a model of anything.

Their only job is to exercise every path the runner, the audit and the replay must handle:
selective and changing reading, empty posts, text-only posts, original and forwarded attachments,
duplicate and tied arrivals, unattached numerical claims, stretches where nobody runs the
uncertain method, and a return to it. All text they write is marked as synthetic. Every draw comes
from a keyed stream, so the fixture is byte-for-byte reproducible.
"""
from ..engine.world import stream

TAG = "[SYNTHETIC FIXTURE TEXT]"


class SyntheticAgent:
    kind = "synthetic_fixture"

    def __init__(self, seed, lab):
        self.lab = lab
        self.key = ("synthetic-agent", seed, lab)
        traits = stream(*self.key, "traits")
        self.explore = traits.choice([0.0, 0.05, 0.1, 0.25])     # chance of acting against the ledger
        self.sociable = traits.choice([0.1, 0.25, 0.4])           # chance of adding a new source

    def rng(self, st):
        """Keyed by round and phase: the agent holds no state between calls."""
        return stream(*self.key, st["round"], st["phase"])

    def research(self, st):
        u, k = st["task"]["uncertain_method"], st["task"]["known_method"]
        tot = st["ledger_totals"][u]
        d = 2 * tot["successes"] - tot["trials"]
        rng = self.rng(st)
        pick_u = d > 0 or (d == 0 and rng.random() < 0.5)
        if rng.random() < self.explore:
            pick_u = not pick_u
        return {"experiment": u if pick_u else k}

    def publication(self, st):
        r, rng, new = st["round"], self.rng(st), st["new_result"]
        final = st["experiments_remaining"] == 0
        mine = {row[4] for row in st["own_experiments"]} | {st["ledger"][0][0]}
        roll = rng.random()
        att, body = [], ""
        if roll < 0.15:
            pass                                        # empty post
        elif roll < 0.27:                               # text only, with an unattached numerical claim
            body = (f"{TAG} {self.lab} claims {new['successes']} of {new['trials']} on "
                    f"{new['displayed_method']} in round {r}; no record attached.")
        else:
            att = [new["record_id"]]
            if r == 1 and rng.random() < 0.6:
                att.append(st["ledger"][0][0])          # own setup archive
            received = [row[0] for row in st["ledger"] if row[0] not in mine]
            rng.shuffle(received)
            if received and rng.random() < 0.55:
                att += received[:rng.choice([1, 2])]    # forward records from other labs
            att = att[:4]
            body = (f"{TAG} {self.lab} attaches {len(att)} record(s) after round {r}."
                    if rng.random() < 0.8 else "")
        # sources: keep feeds that delivered something, drop silent ones, sometimes add a new one
        delivered = {m["from"] for m in st["inbox"] if not m.get("empty")}
        keep = []
        for s in st["receiving_this_round_from"]:
            p = 0.9 if s in delivered else 0.45
            if rng.random() < p:
                keep.append(s)
        for s in sorted(st["directory"]):
            if s not in keep and rng.random() < (self.sociable if r > 1 else 0.3):
                keep.append(s)
        sources = [] if final else sorted(keep)
        tot = st["ledger_totals"]
        note = f"[SYNTHETIC FIXTURE NOTE] round {r}: " + "; ".join(
            f"{m} {tot[m]['successes']}/{tot[m]['trials']}" for m in sorted(tot))
        out = {"post": {"body": body, "attachment_ids": att}, "notebook": note}
        if st["condition"] == "universal_reading":
            return out                     # no contact field under imposed universal reading
        if st["condition"] == "random_sources":
            out["number_of_sources"] = len(sources)
        else:
            out["read_next"] = sources
        return out
