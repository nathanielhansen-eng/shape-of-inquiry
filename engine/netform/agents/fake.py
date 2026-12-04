"""fake.py: a stand-in provider for tests and fixtures. It never touches the network.

It wraps an in-process agent and answers in text, as a model would, so the whole provider path
(prompt rendering, parsing, validation, retries, repair, usage accounting, resume) is exercised.
Faults are injected by plan: {(round, phase, lab): [fault, ...]}, one entry consumed per attempt:

    presubmit         refused before submission: known not to be billed
    transport         alias of presubmit (kept for older tests)
    timeout_accepted  the fake "provider" accepted the request, then the reply was lost: not billed, but the runner cannot know
    timeout_billed    the fake "provider" processed and billed the request, then the reply was lost
    schema            a reply that fails validation
    nojson            a reply with no JSON object in it

true_charges records what the fake provider "really" billed, so tests can check that the runner's
liability is never below it. Prices and token counts are FAKE and labelled so.
"""
import json
import time

from ..runner.base import AmbiguousError, PreSubmitError, ProviderResult

FAKE_PRICE = {"in": 1.0, "out": 5.0, "cache_write": 1.25, "note": "FAKE test prices, USD per million tokens"}
OVERHEAD_TOKENS = 256


class FakeProvider:
    label = model = "fake-provider"
    pricing = FAKE_PRICE
    paid = False
    adapter_sources = ["agents/fake.py"]
    dependencies = []

    def __init__(self, agent, faults=None, delay=None, max_output_tokens=2000, effort="none", model="fake-provider"):
        self.agent, self.faults, self.delay = agent, faults or {}, delay
        self.max_output_tokens, self.effort, self.model = max_output_tokens, effort, model
        self.calls = 0
        self.true_charges = 0.0

    def describe(self):
        return {"provider": "fake", "requested_model_id": self.model, "effort": self.effort,
                "max_output_tokens": self.max_output_tokens, "sampling": "deterministic", "pinning": "not a model"}

    def worst_case_usd(self, system, user):
        tokens = len((system + user).encode("utf-8")) + OVERHEAD_TOKENS           # tokens <= bytes
        return (tokens * max(FAKE_PRICE["in"], FAKE_PRICE["cache_write"]) + self.max_output_tokens * FAKE_PRICE["out"]) / 1e6

    def complete(self, system, user, meta):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay(meta))
        plan = self.faults.get((meta["round"], meta["phase"], meta["lab"]), [])
        fault = plan[meta["attempt"]] if meta["attempt"] < len(plan) else None
        if fault in ("transport", "presubmit"):
            raise PreSubmitError("injected: refused before submission")
        st = meta["state"]
        obj = self.agent.research(st) if meta["phase"] == "research" else self.agent.publication(st)
        text = json.dumps(obj)
        if fault == "nojson":
            text = "I would rather not answer in JSON."
        elif fault == "schema":
            if meta["phase"] == "research":
                text = json.dumps({"experiment": "Method C"})
            else:
                obj["post"]["attachment_ids"] = ["world-0000:lab-99:experiment-01"]   # an invented record
                text = "```json\n" + json.dumps(obj) + "\n```"
        tin, tout = len(system + user) // 4, len(text) // 4 + 150      # 150 stands in for hidden reasoning
        cost = (tin * FAKE_PRICE["in"] + tout * FAKE_PRICE["out"]) / 1e6
        if fault == "timeout_accepted":
            raise AmbiguousError("injected: timed out after the provider accepted the request")
        self.true_charges += cost
        if fault == "timeout_billed":
            raise AmbiguousError("injected: timed out after the provider billed the request")
        return ProviderResult(text, cost, {"input_tokens": tin, "cached_input_tokens": 0, "cache_write_tokens": 0,
                                           "output_tokens": tout, "reasoning_tokens": 150, "fake": True},
                              f"fake-req-{meta['round']}-{meta['phase']}-{meta['lab']}-{meta['attempt']}")
