"""Shared provider types (kept apart from run.py so `python -m netform.runner.run` sees one copy)."""

UNAVAILABLE = "unavailable"     # a usage category the provider does not report: never a made-up number
USAGE_CATEGORIES = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens")


class TransportError(Exception):
    """A request produced no usable response."""


class PreSubmitError(TransportError):
    """Known not to be billed: the request never left, or the provider refused it outright."""


class AmbiguousError(TransportError):
    """The provider may have processed the request (timeout, dropped connection, server error).
    The charge is unknown. The reservation is kept as liability until reconciled."""


class ProviderResult:
    def __init__(self, text, cost=0.0, usage=None, request_id=None, response_id=None):
        self.text, self.cost, self.request_id, self.response_id = text, cost, request_id, response_id
        u = dict(usage or {})
        for k in USAGE_CATEGORIES:
            if u.get(k) is None:
                u[k] = UNAVAILABLE
        self.usage = u


MAX_TRANSPORT_RETRIES = 2      # identical-request retries after a transport error; each is reserved separately
MAX_REPAIRS = 1                # one fixed repair request after a schema error
