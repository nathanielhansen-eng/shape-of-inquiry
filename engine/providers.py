"""providers.py — one backend per model family, so a swarm can mix Claude, GPT, Gemini and open models.

Each agent owns a backend and keeps its history in that backend's native message format. The
swarm only sees a normalized Reply (text, thinking, tool calls, cost) and asks the backend to
wrap user text and tool results.

    anthropic   Messages API (the original swarm path; hosted search/fetch when --search native)
    openai      OpenAI Responses API (Chat Completions refuses tools + reasoning on GPT-6.1)
    gemini      Google's OpenAI-compatible endpoint
    openrouter  OpenAI-compatible; open-weight models (DeepSeek, Qwen, Kimi, Llama ...)

Prices are $ per million tokens. Non-Anthropic prices come from third-party pages (Oct 2026) and
are UNVERIFIED; check the vendor pages before trusting the cost cap. Gemini 4 Argon is due to
double on 2026-12-01 and 3.8 Flash on 2027-01-01.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

# alias -> (provider, model id, price)
MODELS = {
    "opus":   ("anthropic", "claude-opus-5-5", {"in": 4.00, "out": 20.00, "cache_read": 0.20, "cache_write": 5.00}),
    "sonnet": ("anthropic", "claude-sonnet-5-5", {"in": 2.00, "out": 10.00, "cache_read": 0.10, "cache_write": 2.50}),  # cache read 0.05x base; checked 2026-11-17
    "haiku":  ("anthropic", "claude-haiku-5-5", {"in": 0.10, "out": 0.50, "cache_read": 0.01, "cache_write": 0.125}),  # prompts <=100K
    "sol":    ("openai", "gpt-6.1-sol", {"in": 2.00, "out": 10.00, "cache_read": 0.10, "cache_write": 2.50}),
    "terra":  ("openai", "gpt-6.1-terra", {"in": 1.00, "out": 5.00, "cache_read": 0.05, "cache_write": 1.25}),
    "luna":   ("openai", "gpt-6-luna", {"in": 0.10, "out": 0.50, "cache_read": 0.01, "cache_write": 0.10}),  # cache_read assumed (90% off)
    "argon":  ("gemini", "gemini-4-argon", {"in": 2.00, "out": 10.00, "cache_read": 0.10}),
    "flash":  ("gemini", "gemini-3.8-flash", {"in": 0.75, "out": 3.75, "cache_read": 0.075}),
    # open weights via OpenRouter (weights on Hugging Face); the cost cap uses OpenRouter's billed cost
    "deepseek": ("openrouter", "deepseek/deepseek-v4-pro-0813", {"in": 0.66, "out": 1.98, "cache_read": 0.66}),
    "kimi":     ("openrouter", "moonshotai/kimi-k3", {"in": 3.00, "out": 15.00, "cache_read": 3.00}),
    # OpenRouter list price 2026-11-03 (Alibaba host): $0.03 / $0.13 per M, cache read $0.006
    "qwen":     ("openrouter", "qwen/qwen3.7-flash", {"in": 0.03, "out": 0.13, "cache_read": 0.006}),
}
# used for "provider/model" specs with no known price: deliberately high so the cap errs safe
FALLBACK_PRICE = {"in": 5.00, "out": 25.00, "cache_read": 0.50}

# OpenRouter serves each open model from many hosts, often 4-bit quantized. Pin to the maker's own
# servers (then a full-precision host) so runs are reproducible; no silent fallback elsewhere.
HOSTS = {
    # DeepSeek's own endpoint trains on prompts, which the account's privacy setting blocks
    "deepseek/deepseek-v4-pro-0813": ["Together", "Parasail", "Novita"],
    "moonshotai/kimi-k3": ["Moonshot AI", "Together"],
    "qwen/qwen3.7-flash": ["Alibaba"],  # only host on OpenRouter as of 2026-11-03
}

ENDPOINTS = {
    "openai": (None, "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def resolve(spec):
    """'opus' or 'gemini/gemini-3.1-pro-preview' or 'openrouter/qwen/qwen3-max' -> (label, provider, model, price)."""
    if spec in MODELS:
        p, m, price = MODELS[spec]
        return spec, p, m, price
    prov, _, model = spec.partition("/")
    if prov not in ("anthropic", *ENDPOINTS) or not model:
        raise SystemExit(f"unknown model spec {spec!r}: use an alias ({', '.join(MODELS)}) or provider/model-id")
    known = {(p, m): pr for p, m, pr in MODELS.values()}
    return spec, prov, model, known.get((prov, model), FALLBACK_PRICE)


def parse_roster(text):
    """'opus:3,sol:3,flash:2' -> ['opus','opus','opus','sol',...]."""
    out = []
    for part in text.split(","):
        spec, _, n = part.strip().rpartition(":")
        if not spec or not n.isdigit():
            spec, n = part.strip(), "1"
        out += [spec] * int(n)
    return out


@dataclass
class Call:
    """A client-side tool call, normalized. Anthropic tool_use blocks have the same attributes."""
    id: str
    name: str
    input: dict


@dataclass
class Reply:
    stop: str                      # tool_use | pause | end
    text: str
    assistant: list                # items to append to history
    calls: list = field(default_factory=list)
    thinking: list = field(default_factory=list)
    hosted: list = field(default_factory=list)   # (name, input) of Anthropic server tools, for logging
    cost: float = 0.0
    out_tokens: int = 0
    cache_read: int = 0
    host: str | None = None        # OpenRouter: which host served the call
    raw: str = ""
    # added 2026-11-16 for netform (additive; existing callers ignore them): what is needed to
    # reconcile a charge. usage values are token counts, or None where the provider does not report one.
    request_id: str | None = None  # provider request id (HTTP header), if the SDK exposes it
    response_id: str | None = None
    usage: dict = field(default_factory=dict)


def _fn_tools(tools, strict):
    out = []
    for t in tools:
        if "input_schema" not in t:
            continue  # hosted Anthropic tools have no portable form
        f = {"name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}
        if strict:
            f["strict"] = True
        out.append({"type": "function", "function": f})
    return out


class AnthropicBackend:
    def __init__(self, label, model, price, effort, max_tokens=32000):
        import anthropic
        self.label, self.provider, self.model, self.price = label, "anthropic", model, price
        self.effort, self.max_tokens = effort, max_tokens
        self.cache = True   # prompt caching; a caller whose requests never share a prefix can set this False
        self.client = anthropic.Anthropic(max_retries=4, timeout=900)

    def user(self, text):
        return {"role": "user", "content": text}

    def results(self, results, note=None):
        blocks = [{"type": "tool_result", "tool_use_id": i, "content": t, "is_error": e} for i, t, e in results]
        if note:
            blocks.append({"type": "text", "text": note})
        return [{"role": "user", "content": blocks}]

    def call(self, system, messages, tools, probe=False, paired=lambda c: c, web_search_usd=0.0):
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=[{"type": "text", "text": system}],
                  tools=tools, messages=messages,
                  thinking={"type": "adaptive", "display": "summarized"},
                  output_config={"effort": self.effort})
        if self.cache:
            kw["extra_body"] = {"cache_control": {"type": "ephemeral"}}
        if probe:
            kw["tool_choice"] = {"type": "none"}
        with self.client.messages.stream(**kw) as s:
            resp = s.get_final_message()
            # a streamed response carries its request id on the stream (HTTP header), not on the final message
            stream_request_id = getattr(s, "request_id", None)
        u, pr = resp.usage, self.price
        st = getattr(u, "server_tool_use", None)
        searches = (getattr(st, "web_search_requests", 0) or 0) if st else 0
        cost = (u.input_tokens * pr["in"] + u.output_tokens * pr["out"]
                + (u.cache_read_input_tokens or 0) * pr["cache_read"]
                + (u.cache_creation_input_tokens or 0) * pr["cache_write"]) / 1e6 + searches * web_search_usd
        content = resp.content
        return Reply(
            stop={"tool_use": "tool_use", "pause_turn": "pause"}.get(resp.stop_reason, "end"),
            text="".join(b.text for b in content if getattr(b, "type", "") == "text"),
            assistant=[{"role": "assistant", "content": paired(content)}],
            calls=[b for b in content if getattr(b, "type", "") == "tool_use"],
            thinking=[b.thinking for b in content if getattr(b, "type", "") == "thinking" and getattr(b, "thinking", "")],
            hosted=[(b.name, b.input if isinstance(b.input, dict) else {}) for b in content
                    if getattr(b, "type", "") == "server_tool_use"],
            cost=cost, out_tokens=u.output_tokens, cache_read=u.cache_read_input_tokens or 0,
            request_id=stream_request_id or getattr(resp, "_request_id", None), response_id=getattr(resp, "id", None),
            usage={"input_tokens": u.input_tokens, "cached_input_tokens": u.cache_read_input_tokens or 0,
                   "cache_write_tokens": u.cache_creation_input_tokens or 0, "output_tokens": u.output_tokens,
                   "reasoning_tokens": None,  # thinking is billed inside output_tokens, not reported apart
                   "reported_model": getattr(resp, "model", None)},  # what the provider says answered (2026-11-17)
            raw=f"stop={resp.stop_reason} out={u.output_tokens}/{self.max_tokens}\n"
                + json.dumps([b.model_dump() for b in content], default=str))


THOUGHT = re.compile(r"<thought>(.*?)</thought>", re.S)


class OpenAICompatBackend:
    def __init__(self, label, provider, model, price, effort, max_tokens=32000):
        from openai import OpenAI
        base, env = ENDPOINTS[provider]
        if not os.environ.get(env):
            raise SystemExit(f"{env} is not set (needed for {label})")
        self.label, self.provider, self.model, self.price = label, provider, model, price
        self.effort, self.max_tokens = effort, max_tokens
        self.client = OpenAI(api_key=os.environ[env], base_url=base, max_retries=4, timeout=900)

    def user(self, text):
        return {"role": "user", "content": text}

    def results(self, results, note=None):
        msgs = [{"role": "tool", "tool_call_id": i, "content": ("ERROR: " if e else "") + t} for i, t, e in results]
        if note:
            msgs.append({"role": "user", "content": note})
        return msgs

    def call(self, system, messages, tools, probe=False, **_):
        kw = dict(model=self.model, messages=[{"role": "system", "content": system}, *messages],
                  tools=_fn_tools(tools, strict=self.provider == "openai"))
        if probe:
            kw["tool_choice"] = "none"
        if self.provider == "gemini":
            # thought summaries come back inline as <thought>...</thought>
            kw["max_tokens"] = self.max_tokens
            kw["extra_body"] = {"extra_body": {"google": {"thinking_config": {
                "include_thoughts": True, "thinking_level": self.effort}}}}
        elif self.provider == "openrouter":
            kw["max_tokens"] = self.max_tokens
            body = {"reasoning": {"effort": self.effort}, "usage": {"include": True}}
            if self.model in HOSTS:
                body["provider"] = {"order": HOSTS[self.model], "allow_fallbacks": False}
            kw["extra_body"] = body
        else:
            kw["max_completion_tokens"] = self.max_tokens
            kw["reasoning_effort"] = self.effort
        resp = self.client.chat.completions.create(**kw)
        ch = resp.choices[0]
        msg = ch.message
        content = msg.content or ""
        thinking = [t.strip() for t in THOUGHT.findall(content) if t.strip()]
        text = THOUGHT.sub("", content).strip()
        rc = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if isinstance(rc, str) and rc.strip():
            thinking.append(rc.strip())
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed": tc.function.arguments}
            calls.append(Call(tc.id, tc.function.name, args if isinstance(args, dict) else {"_unparsed": args}))
        # keep the message as returned (Gemini's tool calls carry thought signatures in extra_content),
        # minus the inline thought text
        a = msg.model_dump(exclude_none=True)
        a = {k: v for k, v in a.items() if k not in ("reasoning_content", "reasoning", "refusal", "annotations", "audio")}
        a["content"] = text or None
        if a["content"] is None and not a.get("tool_calls"):
            a["content"] = ""
        u = resp.usage
        p_in = getattr(u, "prompt_tokens", 0) or 0
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        # some endpoints leave reasoning tokens out of completion_tokens but count them in total_tokens
        out = max(getattr(u, "completion_tokens", 0) or 0, (getattr(u, "total_tokens", 0) or 0) - p_in)
        pr = self.price
        cost = ((p_in - cached) * pr["in"] + cached * pr["cache_read"] + out * pr["out"]) / 1e6
        billed = getattr(u, "cost", None)  # OpenRouter reports what it actually charged
        if isinstance(billed, (int, float)):
            cost = float(billed)
        host = getattr(resp, "provider", None)
        return Reply(stop="tool_use" if calls else "end", text=text, assistant=[a], calls=calls, thinking=thinking,
                     cost=cost, out_tokens=out, cache_read=cached, host=host,
                     raw=f"finish={ch.finish_reason} host={host} out={out}/{self.max_tokens} "
                         f"usage={u.model_dump() if u else None}\n"
                         + json.dumps(msg.model_dump(exclude_none=True), default=str))


class OpenAIResponsesBackend:
    """Stateless Responses API (store=False): reasoning items come back encrypted and are passed
    back in the history so the model keeps its chain of thought across tool calls."""

    def __init__(self, label, model, price, effort, max_tokens=32000):
        from openai import OpenAI
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit(f"OPENAI_API_KEY is not set (needed for {label})")
        self.label, self.provider, self.model, self.price = label, "openai", model, price
        self.effort, self.max_tokens = effort, max_tokens
        self.cache = True   # prompt caching is on by default at the provider; False asks for explicit mode with no breakpoints
        self.client = OpenAI(max_retries=4, timeout=900)

    def user(self, text):
        return {"role": "user", "content": text}

    def results(self, results, note=None):
        items = [{"type": "function_call_output", "call_id": i, "output": ("ERROR: " if e else "") + t}
                 for i, t, e in results]
        if note:
            items.append({"role": "user", "content": note})
        return items

    def call(self, system, messages, tools, probe=False, **_):
        fns = [{"type": "function", "name": t["name"], "description": t.get("description", ""),
                "parameters": t["input_schema"], "strict": True} for t in tools if "input_schema" in t]
        kw = dict(model=self.model, instructions=system, input=messages, tools=fns,
                  reasoning={"effort": self.effort, "summary": "auto"}, max_output_tokens=self.max_tokens,
                  store=False, include=["reasoning.encrypted_content"])
        if not self.cache:
            # documented opt-out (OpenAI, Prompt caching, checked 2026-11-17): explicit mode with no
            # breakpoints placed neither reads the cache nor creates cache writes
            kw["extra_body"] = {"prompt_cache_options": {"mode": "explicit"}}
        if probe:
            kw["tool_choice"] = "none"
        resp = self.client.responses.create(**kw)
        items, text, thinking, calls = [], [], [], []
        for it in resp.output:
            items.append(it.model_dump(exclude_none=True))
            if it.type == "reasoning":
                thinking += [s.text for s in (it.summary or []) if getattr(s, "text", "")]
            elif it.type == "message":
                text += [c.text for c in it.content if getattr(c, "type", "") == "output_text"]
            elif it.type == "function_call":
                try:
                    args = json.loads(it.arguments or "{}")
                except json.JSONDecodeError:
                    args = {"_unparsed": it.arguments}
                calls.append(Call(it.call_id, it.name, args if isinstance(args, dict) else {"_unparsed": args}))
        u = resp.usage
        det = getattr(u, "input_tokens_details", None)
        cached = getattr(det, "cached_tokens", 0) or 0
        wrote = getattr(det, "cache_write_tokens", 0) or 0  # billed above the input rate
        pr = self.price
        cost = ((u.input_tokens - cached - wrote) * pr["in"] + wrote * pr.get("cache_write", pr["in"])
                + cached * pr["cache_read"] + u.output_tokens * pr["out"]) / 1e6
        return Reply(stop="tool_use" if calls else "end", text="".join(text).strip(), assistant=items, calls=calls,
                     thinking=thinking, cost=cost, out_tokens=u.output_tokens, cache_read=cached,
                     request_id=getattr(resp, "_request_id", None), response_id=getattr(resp, "id", None),
                     usage={"input_tokens": u.input_tokens - cached - wrote, "cached_input_tokens": cached,
                            "cache_write_tokens": wrote, "output_tokens": u.output_tokens,
                            "reasoning_tokens": getattr(getattr(u, "output_tokens_details", None),
                                                        "reasoning_tokens", None),
                            "reported_model": getattr(resp, "model", None)},
                     raw=f"status={resp.status} out={u.output_tokens}/{self.max_tokens} usage={u.model_dump()}\n"
                         + json.dumps([i for i in items if i.get("type") != "reasoning"], default=str))


def backend(spec, effort):
    label, prov, model, price = resolve(spec)
    if prov == "anthropic":
        return AnthropicBackend(label, model, price, effort)
    if prov == "openai":
        return OpenAIResponsesBackend(label, model, price, effort)
    # Gemini Flash used 22.8K of a 32K cap on one smoke-test turn (mostly thinking); its limit is 65,536
    return OpenAICompatBackend(label, prov, model, price, effort, max_tokens=60000 if prov == "gemini" else 32000)
