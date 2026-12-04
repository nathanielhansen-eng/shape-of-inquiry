"""llm.py: real models through the existing harness adapters (testbed/swarm/providers.py).

Reuses providers.py: its model aliases, price table and per-provider call code, which the orbit
study has exercised on Terra and Sonnet. Each lab gets its own backend object and a fresh
single-message request per call: there is no provider-side conversation, so the model sees only
the constructed state (spec section 6).

NOT YET RUN AGAINST A LIVE PROVIDER.

Accounting metadata. providers.Reply now carries (added 16 November 2026, additive) the provider's
request ID and response ID where the SDK exposes them, and usage by category: input, cached input,
cache writes, output, and reasoning where the provider reports it apart. Anthropic bills thinking
inside output tokens and does not report it separately: that category is recorded as "unavailable",
never as a number.

Failure classes. A request the provider refused outright (HTTP 400, 401, 403, 404, 413, 422, 429)
is known not to be billed. Everything else that produces no response (timeouts, dropped
connections, 5xx, anything unrecognised) is treated as possibly billed: the runner keeps its full
reservation as liability until an operator reconciles it.

Reservation bound. Input tokens are bounded by the UTF-8 bytes of the request plus a framing
allowance, priced at the dearest input rate that can apply (plain input or cache write). Output,
hidden reasoning included, is bounded by the output cap, which both providers apply to reasoning
and visible text together. This is an upper bound, not an estimate.
"""
import sys
from pathlib import Path

from ..runner.base import AmbiguousError, PreSubmitError, ProviderResult

SWARM = Path(__file__).resolve().parents[2]
FRAMING_TOKENS = 256
NOT_BILLED_STATUS = {400, 401, 403, 404, 413, 422, 429}


def _providers():
    if str(SWARM) not in sys.path:
        sys.path.insert(0, str(SWARM))
    import providers
    return providers


def roster_families(text):
    fams = _providers().parse_roster(text)
    if len(fams) != 8 or len(set(fams)) != 2 or any(fams.count(f) != 4 for f in set(fams)):
        raise SystemExit("the roster must be four instances of each of two models, e.g. terra:4,sonnet:4")
    return fams


def classify(exc):
    """PreSubmitError only when the provider's own status says the request was refused."""
    status = getattr(exc, "status_code", None)
    msg = f"{type(exc).__name__}: {exc}"[:500]
    if status in NOT_BILLED_STATUS:
        return PreSubmitError(f"HTTP {status}: {msg}")
    return AmbiguousError(msg)


class LLMProvider:
    paid = True
    adapter_sources = ["agents/llm.py", "../providers.py"]
    dependencies = ["anthropic", "openai"]

    def __init__(self, spec, effort, max_output_tokens):
        pv = _providers()
        self.backend = pv.backend(spec, effort)
        self.backend.max_tokens = max_output_tokens
        # No prompt caching (17 November 2026): every request here is a fresh single message with its own state,
        # so nothing written to a cache is ever read back. In the first development community all input was
        # billed at the cache-write rate and none at the cache-read rate.
        if not hasattr(self.backend, "cache"):
            raise SystemExit(f"{spec}: this backend has no prompt-caching switch; netform cannot declare its caching")
        self.backend.cache = False
        # the runner owns the retry policy (two identical retries, each separately reserved); the SDK's own is off
        self.backend.client = self.backend.client.with_options(max_retries=0)
        self.label, self.model, self.price = spec, self.backend.model, self.backend.price
        self.effort, self.max_output_tokens = effort, max_output_tokens
        self.pricing = {**self.price, "model": self.model, "unit": "USD per million tokens",
                        "source": "testbed/swarm/providers.py price table"}

    def describe(self):
        return {"provider": self.backend.provider, "requested_model_id": self.model, "alias": self.label,
                "effort": self.effort, "max_output_tokens": self.max_output_tokens,
                "sampling": "provider defaults; no temperature, top_p or seed is sent",
                "prompt_caching": "off: Anthropic, no cache_control sent; OpenAI, prompt_cache_options.mode explicit with no breakpoints",
                "pinning": "provider-managed model ID; the weights behind it are not under our control"}

    def worst_case_usd(self, system, user):
        tokens = len((system + user).encode("utf-8")) + FRAMING_TOKENS
        dear_in = max(self.price["in"], self.price.get("cache_write", 0.0))
        return (tokens * dear_in + self.max_output_tokens * self.price["out"]) / 1e6

    def complete(self, system, user, meta):
        b = self.backend
        try:
            r = b.call(system, [b.user(user)], [])
        except Exception as e:
            raise classify(e) from e
        usage = dict(getattr(r, "usage", None) or {})
        usage.setdefault("output_tokens", r.out_tokens)
        usage.setdefault("cached_input_tokens", r.cache_read)
        usage.update(host=r.host, raw=r.raw[:20000])
        return ProviderResult(r.text, r.cost, usage, getattr(r, "request_id", None), getattr(r, "response_id", None))
