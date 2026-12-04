"""run_config.py: run a community described by a run_config.json from the Shape of Inquiry site's "Build a run" page.

    P=../../.venv/bin/python                                     # run from testbed/swarm/
    $P -m netform_regimes.run_config check   CONFIG [--world N]  # validate; write PROMPTS.md (model-facing text)   free
    $P -m netform_regimes.run_config fixture CONFIG              # scripted agents, fake provider, fake prices        free
    $P -m netform_regimes.run_config smoke   CONFIG --cap C --project-cap P --confirm-paid
                                                                 # ONE paid research request per model; prints the raw reply
    $P -m netform_regimes.run_config launch  CONFIG --world N --cap C --project-cap P --confirm-paid [--resume] [--watch]
    $P -m netform_regimes.run_config watch                       # serve the viewer for existing runs   free

--watch (fixture, launch) serves the live viewer on http://localhost:8001 (127.0.0.1 only) and prints the link: the
site's run page in live mode, reading live_events.jsonl and live_meta.json from the run folder. live_meta.json carries
the posterior-greedy reference run on the SAME world (same archives and outcomes; free, no model).

Additive: no parent or pilot file is edited. It reuses the engine (world, community, prompts, runner, spend guard),
the regimes module (imposed texts and ring order) and the rescue branches' rule texts (branch_rules.py), generalized:

    network     universal (imposed_all) | chosen (chosen_sources) | ring (imposed_ring) | ring from a delivery round
    incentive   none | assigned explorer(s) on the uncertain method in a window | neglect bonus in a window
    roster      any aliases in providers.py, any number of labs from 3 to 30

What a lab is shown follows the rescue branches' conventions: the instruction paragraph names the institution's rules
for that round. A late ring is announced in the round whose post first goes to the ring only (as in the ring branch);
an explorer assignment is announced during its window; the bonus paragraph appears from the window's first round to
the end (the objective changed). With 8 labs, a plain universal, ring or chosen network and no incentive, every text
is exactly the pilot's and the run gets the pilot's full audit. Otherwise it gets this module's own checks (see
custom_checks), which are lighter: they do not rebuild every input from scratch.

Runs land in netform_regimes/runs/custom/<config id>/world-NNNN/ (fixtures under fixtures/custom/). The config id is a
hash of the scientific content of the file, so the same file always lands in the same folder, and a world is not run
twice in it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import uuid
from pathlib import Path

from netform.agents import prompts as PR
from netform.engine import world as W
from netform.engine.community import EngineError
from netform.engine.world import METHOD_LABELS, Protocol, canonical, sha256, stream
from netform.runner.base import ProviderResult
from netform.runner.config import bind_execution, build_config, read_execution
from netform.runner.run import run_provider, write_run

from . import branch_rules as BR
from . import regimes as R

ROOT = Path(__file__).resolve().parent
CFG_VERSION = "custom-config/0"
SCHEMA = "shape-of-inquiry-run-config/0"
NAMESPACES = {"custom": 73_000_000, "custom_fixture": 74_000_000}
ALLOCATION = {"custom": "soi-custom", "custom_fixture": "custom-fixture"}
SETTINGS_DEFAULT = {"effort": "low", "max_output_tokens": 16000}
SMOKE_WORLD = 1                       # in the fixture namespace: a smoke request never touches a real world


class ConfigError(Exception):
    pass


def install_namespaces():
    for name, base in NAMESPACES.items():
        if W.NAMESPACES.setdefault(name, base) != base:
            raise RuntimeError(f"seed namespace {name!r} is already registered with another base")
        if name not in W.BOUNDED:
            W.BOUNDED = W.BOUNDED + (name,)
    used = sorted(W.NAMESPACES.values())
    if len(set(used)) != len(used):
        raise RuntimeError("two seed namespaces share a base")


install_namespaces()


# ---------------------------------------------------------------------------------------------
# reading a config file
# ---------------------------------------------------------------------------------------------
def load(path):
    """Validate a run_config.json and return the normalized spec. Refuses anything the engine cannot run faithfully."""
    try:
        cfg = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise ConfigError(f"cannot read {path}: {e}")
    if cfg.get("schema") != SCHEMA:
        raise ConfigError(f'"schema" must be "{SCHEMA}"')
    w, net, inc, roster = cfg.get("world", {}), cfg.get("network", {}), cfg.get("incentive", {}), cfg.get("roster", [])
    from providers import MODELS        # testbed/swarm/providers.py: the engine's model table

    def num(d, k, lo, hi, integer=True):
        v = d.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and int(v) != v) or not lo <= v <= hi:
            raise ConfigError(f"{k} must be {'a whole number ' if integer else ''}from {lo} to {hi}, got {v!r}")
        return int(v) if integer else float(v)
    labs, rounds = num(w, "labs", 3, 30), num(w, "rounds", 2, 200)
    batch, archive = num(w, "trials_per_round", 1, 1000), num(w, "private_archive_trials", 0, 200)
    if w.get("known_rate") != 0.5:
        raise ConfigError("known_rate must be 0.5 (the engine's known method)")
    hi, lo = num(w, "uncertain_rate_if_better", 0.5001, 0.9999, False), num(w, "uncertain_rate_if_worse", 0.0001, 0.4999, False)
    delta = round(hi - 0.5, 6)
    if abs((0.5 - lo) - delta) > 1e-9:
        raise ConfigError("the two uncertain rates must sit symmetrically around 0.5")
    if w.get("uncertain_method_is") not in ("better", "worse"):
        raise ConfigError('uncertain_method_is must be "better" or "worse"')
    if w.get("prior_on_better", 0.5) != 0.5:
        raise ConfigError("prior_on_better must be 0.5 (the engine states even odds)")
    kind = net.get("kind")
    if kind not in ("everyone_reads_everyone", "labs_choose_sources", "ring"):
        raise ConfigError(f"network.kind {kind!r} is not supported")
    if net.get("posts_may_pass_on_received_records", True) is not True:
        raise ConfigError("own-results-only posts are not supported for language agents yet (the engine lets posts attach any "
                          "record in the writer's ledger); set posts_may_pass_on_received_records to true")
    ring_from = None
    if kind == "ring" and "ring_from_delivery_round" in net:
        ring_from = num(net, "ring_from_delivery_round", 2, rounds)
    network = {"everyone_reads_everyone": "universal", "labs_choose_sources": "chosen", "ring": "ring"}[kind]
    if network == "ring" and ring_from:
        network = "lateRing"
    ikind = inc.get("kind", "none")
    explorer = bonus = None
    if ikind != "none":
        win = inc.get("rounds")
        if not (isinstance(win, list) and len(win) == 2 and all(isinstance(x, int) for x in win) and 1 <= win[0] <= win[1] <= rounds):
            raise ConfigError(f"incentive.rounds must be [first, last] within 1..{rounds}")
        if ikind == "assigned_explorer":
            if inc.get("assigned_method", "uncertain") != "uncertain":
                raise ConfigError("an assigned explorer runs the uncertain method")
            explorer = {"count": num(inc, "labs", 1, labs - 1), "window": win}
        elif ikind == "neglect_bonus":
            bonus = {"points": num(inc, "points", 1, 20), "window": win}
            if win[0] == 1:
                raise ConfigError("the bonus needs a preceding round to count: its window must start in round 2 or later")
        else:
            raise ConfigError(f"incentive.kind {ikind!r} is not supported")
    families = []
    for g in roster:
        a = g.get("engine_alias")
        if a not in MODELS:
            raise ConfigError(f"roster: {a!r} is not a model alias in providers.py ({', '.join(MODELS)})")
        if MODELS[a][1] != g.get("model"):
            raise ConfigError(f"roster: alias {a!r} is {MODELS[a][1]} in providers.py, not {g.get('model')!r}")
        families += [a] * num(g, "labs", 1, labs)
    if len(families) != labs:
        raise ConfigError(f"the roster has {len(families)} labs; the world has {labs}")
    settings = {**SETTINGS_DEFAULT, **(cfg.get("settings") or {})}
    spec = {"version": CFG_VERSION, "labs": labs, "rounds": rounds, "batch": batch, "archive": archive, "delta": delta,
            "state": w["uncertain_method_is"], "network": network, "ring_from": ring_from, "explorer": explorer,
            "bonus": bonus, "families": sorted(families), "settings": settings}
    spec["config_id"] = sha256(canonical(spec))[:12]
    return spec


def plain(spec):
    """True when every text is the pilot's and the pilot's full audit applies."""
    return spec["labs"] == 8 and spec["network"] in ("universal", "ring", "chosen") and not spec["explorer"] and not spec["bonus"]


# ---------------------------------------------------------------------------------------------
# the world and the rule
# ---------------------------------------------------------------------------------------------
def pilot_label(namespace, index):
    """The pilot's worlds 501-504 can be re-run with another roster or rule: same seed, so the same archives and
    potential outcomes, and the pilot's displayed label for the uncertain method. No other pilot-namespace index."""
    if namespace != R.PILOT_NAMESPACE:
        return None
    from .pilot import WORLDS
    labels = dict(WORLDS["pilot"])
    if index not in labels:
        raise ConfigError(f"the pilot namespace has only worlds {sorted(labels)}")
    return labels[index]


def world_name(namespace, index):
    return f"pilot-world-{index:04d}" if namespace == R.PILOT_NAMESPACE else f"world-{index:04d}"


def make_world(spec, namespace, index):
    cond = {"universal": "imposed_all", "chosen": "chosen_sources", "ring": "imposed_ring", "lateRing": "imposed_all"}[spec["network"]]
    P = Protocol(n_labs=spec["labs"], rounds=spec["rounds"], batch=spec["batch"], delta=spec["delta"],
                 archive_trials=spec["archive"], state=spec["state"], condition=cond)
    return R.RegimeWorld(P, namespace, index, spec["families"], u_label=pilot_label(namespace, index))


def make_rule(spec, w):
    labs = sorted(w.labs)
    rule = {"version": CFG_VERSION, "network": spec["network"], "ring_from": spec["ring_from"],
            "ring_order": w.ring_order, "ring_sources": R.assigned_sources("imposed_ring", w.seed, labs)}
    if spec["explorer"]:
        order = list(labs)
        stream(CFG_VERSION, "explorer-labs", w.seed).shuffle(order)
        rule["explorer"] = {"labs": sorted(order[:spec["explorer"]["count"]]), "window": spec["explorer"]["window"],
                            "method": w.u_label}
    if spec["bonus"]:
        rule["bonus"] = dict(spec["bonus"])
    return rule


def in_window(win, t):
    return bool(win) and win[0] <= t <= win[1]


def assigned_choice(rule, lab, t):
    ex = rule.get("explorer")
    return ex["method"] if ex and lab in ex["labs"] and in_window(ex["window"], t) else None


def bonus_for(rule, choice, labs, lab, t):
    b = rule.get("bonus")
    if not b or not in_window(b["window"], t):
        return 0
    fewer = BR.neglected_method(BR.method_counts(choice, labs, t - 1))
    return b["points"] if fewer is not None and choice(lab, t) == fewer else 0


def scheduled_sources(rule, lab, t, labs, rounds):
    """Sources scheduled in round t's publication phase for round t + 1's delivery (imposed networks only)."""
    if t >= rounds:
        return []
    if rule["network"] == "ring" or (rule["network"] == "lateRing" and t + 1 >= rule["ring_from"]):
        return list(rule["ring_sources"][lab])
    return sorted(x for x in labs if x != lab)


# ---------------------------------------------------------------------------------------------
# what a lab is shown
# ---------------------------------------------------------------------------------------------
OTHERS_TEXT_MANY = (" In rounds {a} to {b} the institute has assigned the method of {k} labs: {labs} run {method} in each of "
                    "those rounds and do not choose. Every other lab chooses as before.")


def paragraph(rule, n_labs, lab, t):
    """(text, base condition) of the instruction paragraph lab is shown in round t."""
    m = n_labs - 1
    net = rule["network"]
    if net == "chosen":
        text, base = PR.COMMUNICATION["chosen_sources"], "chosen_sources"
    elif net == "ring":
        text, base = R.IMPOSED_TEMPLATE.format(n=R.RING_NEIGHBOURS, m=m), "universal_reading"
    else:
        text, base = R.IMPOSED_TEMPLATE.format(n=m, m=m), "universal_reading"
        if net == "lateRing" and t >= rule["ring_from"] - 1:
            text += BR.RING_TEXT.format(d=rule["ring_from"], w=rule["ring_from"] - 1, n=R.RING_NEIGHBOURS, m=m)
    ex = rule.get("explorer")
    if ex and in_window(ex["window"], t):
        a, b = ex["window"]
        if lab in ex["labs"]:
            text += BR.PROTECTED_SELF_TEXT.format(a=a, b=b, c=b + 1, method=ex["method"])
        elif len(ex["labs"]) == 1:
            text += BR.PROTECTED_OTHER_TEXT.format(a=a, b=b, lab=ex["labs"][0], method=ex["method"])
        else:
            text += OTHERS_TEXT_MANY.format(a=a, b=b, k=len(ex["labs"]), labs=", ".join(ex["labs"][:-1]) + " and " + ex["labs"][-1], method=ex["method"])
    bo = rule.get("bonus")
    if bo and t >= bo["window"][0]:
        add = BR.BONUS_TEXT.format(a=bo["window"][0], b=bo["window"][1], p=bo["points"])
        if bo["points"] != 1:
            add = add.replace("bonus point for that round", "bonus points for that round")
        text += add
    return text, base


def text_key(rule, n_labs, lab, t, is_plain):
    """Register (once) and return the condition key whose COMMUNICATION entry is this lab's paragraph this round."""
    text, base = paragraph(rule, n_labs, lab, t)
    if is_plain:
        key = {"universal": "imposed_all", "ring": "imposed_ring", "chosen": "chosen_sources"}[rule["network"]]
        if PR.COMMUNICATION[key].format(max_sources=n_labs - 1) != text:
            raise RuntimeError("a plain configuration's text differs from the pilot's")
        return key
    if "{" in text or "}" in text:
        raise RuntimeError("an instruction text must contain no braces")
    key = "custom:" + sha256(text)[:16]
    if key not in PR.COMMUNICATION:
        PR.COMMUNICATION[key] = text
        PR.PUBLICATION[key] = PR.PUBLICATION[base]
        PR.FINAL[key] = PR.FINAL[base]
        PR.SCHEMAS[f"publication.{key}"] = PR.SCHEMAS[f"publication.{base}"]
    return key


class CustomCommunity(R.RegimeCommunity):
    """live_path: every event is also appended to this file the moment it is emitted, for the live viewer. It is
    rewritten from the start when the community is (re)built, because a resume replays the run from round 1.
    pace: seconds to pause after each round (fixtures only, so a scripted run can be watched)."""

    def __init__(self, world, run_id, data_kind, rule, is_plain, live_path=None, pace=0.0, **kw):
        self.rule, self.is_plain, self.live_path, self.pace = rule, is_plain, live_path, pace
        if live_path:
            Path(live_path).parent.mkdir(parents=True, exist_ok=True)
            Path(live_path).write_text("")
        super().__init__(world, run_id, data_kind, **kw)

    def emit(self, rnd, phase, etype, payload, actor=None):
        ev = super().emit(rnd, phase, etype, payload, actor)
        if ev is not None and self.live_path:
            with open(self.live_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        if etype == "round_completed" and self.pace:
            time.sleep(self.pace)
        return ev

    def _choice(self, lab, r):
        return self.world.display(self.labs[lab].choices[r - 1])

    def state(self, lab, phase):
        st = super().state(lab, phase)
        t = self.round
        st["condition"] = text_key(self.rule, len(self.world.labs), lab, t, self.is_plain)
        bo = self.rule.get("bonus")
        if bo and t >= bo["window"][0]:
            done = t if phase == "publication" else t - 1
            st["bonus_points"] = sum(bonus_for(self.rule, self._choice, self.world.labs, lab, r)
                                     for r in range(bo["window"][0], min(done, bo["window"][1]) + 1))
            if in_window(bo["window"], t):
                st["last_round_method_counts"] = BR.method_counts(self._choice, self.world.labs, t - 1)
        return st

    def commit_research(self, t, choices, request_ids=None):
        for lab in self.world.labs:
            want = assigned_choice(self.rule, lab, t)
            if want is not None and (choices.get(lab) or {}).get("experiment") != want:
                raise EngineError(f"{lab}: round {t} is assigned {want}; a different choice reached the commit")
        return super().commit_research(t, choices, request_ids)

    def commit_publication(self, t, responses):
        if self.P.condition == "chosen_sources" or self.is_plain:
            return super().commit_publication(t, responses)          # labs choose, or the pilot's own imposed schedule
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
            L.next_sources = scheduled_sources(self.rule, lab, t, w.labs, P.rounds)
            self.emit(t, "schedule", "sources_selected",
                      {"receiver": lab, "effective_round": t + 1, "final_round": t == P.rounds,
                       "assignment": f"custom_{self.rule['network']}", "source_ids": list(L.next_sources)}, lab)
        self.emit(t, "schedule", "round_completed", self.round_summary())


class AssignedProvider:
    """The real provider, except that an assigned research choice is the institute's, at no charge: no model sees it."""

    def __init__(self, inner, rule):
        self.inner, self.rule = inner, rule
        self.label, self.model, self.pricing, self.paid = inner.label, inner.model, inner.pricing, inner.paid
        self.adapter_sources = list(inner.adapter_sources) + ["../netform_regimes/run_config.py"]
        self.dependencies = inner.dependencies
        self.assigned = 0

    def describe(self):
        return self.inner.describe()

    def worst_case_usd(self, system, user):
        return self.inner.worst_case_usd(system, user)

    def complete(self, system, user, meta):
        want = assigned_choice(self.rule, meta["lab"], meta["round"])
        if want is not None and meta["phase"] == "research":
            self.assigned += 1
            return ProviderResult(json.dumps({"experiment": want}), 0.0,
                                  {"institute_assignment": True, "input_tokens": 0, "output_tokens": 0,
                                   "cached_input_tokens": 0, "cache_write_tokens": 0})
        return self.inner.complete(system, user, meta)


# ---------------------------------------------------------------------------------------------
# providers
# ---------------------------------------------------------------------------------------------
def llm_providers(spec, rule):
    def make(w):
        from netform.agents.llm import LLMProvider

        class CustomLLMProvider(LLMProvider):
            adapter_sources = LLMProvider.adapter_sources + ["../netform_regimes/regimes.py", "../netform_regimes/branch_rules.py"]
        s = spec["settings"]
        return {lab: AssignedProvider(CustomLLMProvider(w.family[lab], s["effort"], s["max_output_tokens"]), rule) for lab in w.labs}
    return make


class Scripted:
    """The pilot's scripted agent, told the network's real condition (it picks sources only under chosen_sources;
    the state's condition here names the instruction text instead)."""

    def __init__(self, seed, lab, cond):
        from .pilot import ScriptedAgent
        self.inner, self.cond = ScriptedAgent(seed, lab), cond

    def research(self, st):
        return self.inner.research(st)

    def publication(self, st):
        return self.inner.publication({**st, "condition": self.cond})


def fake_providers(spec, rule):
    def make(w):
        from netform.agents.fake import FakeProvider
        s = spec["settings"]
        return {lab: AssignedProvider(FakeProvider(Scripted(w.seed, lab, w.protocol.condition), effort=s["effort"],
                                                   max_output_tokens=s["max_output_tokens"]), rule) for lab in w.labs}
    return make


# ---------------------------------------------------------------------------------------------
# the posterior-greedy reference on the SAME world (same archives, same potential outcomes): free, no model
# ---------------------------------------------------------------------------------------------
class ReferenceBot:
    """The rescue branches' reference (branch.py ReferenceAgent): highest expected points this round given the lab's
    ledger, ties to the uncertain method, plus the bonus when the rule pays one; assigned labs run their assignment.
    Posts carry the engine reference's attachments (own new record plus up to three recent U records); under chosen
    sources it reads every other lab, as the Bayesian reference has no reason to ignore anyone."""

    def __init__(self, rule, lab):
        self.rule, self.lab = rule, lab

    def research(self, st):
        want = assigned_choice(self.rule, self.lab, st["round"])
        if want:
            return {"experiment": want}
        task = st["task"]
        u, k = task["uncertain_method"], task["known_method"]
        tot = st["ledger_totals"][u]
        d = 2 * tot["successes"] - tot["trials"]
        p_hi = 1 / (1 + math.exp(max(-700, min(700, -d * math.log(task["p_high"] / task["p_low"])))))
        value = {u: task["batch"] * (p_hi * task["p_high"] + (1 - p_hi) * task["p_low"]), k: task["batch"] * 0.5}
        counts = st.get("last_round_method_counts")
        if counts:
            fewer = BR.neglected_method(counts)
            if fewer:
                value[fewer] += self.rule["bonus"]["points"]
        return {"experiment": u if value[u] >= value[k] else k}

    def publication(self, st):
        from netform.agents.rule_based import reference_attachments
        out = {"post": {"body": "", "attachment_ids": reference_attachments(st)}, "notebook": ""}
        if st["condition"] == "chosen_sources" or (self.rule["network"] == "chosen"):
            out["read_next"] = [] if st["experiments_remaining"] == 0 else sorted(st["directory"])
        return out


def same_world_reference(spec, namespace, index):
    """Labs on the uncertain method per round, and every lab's choices, for the reference on this exact world."""
    from netform.runner.run import run_direct
    w = make_world(spec, namespace, index)
    rule = make_rule(spec, w)
    c = CustomCommunity(w, "same-world-reference", "computational_baseline", rule, plain(spec), log=False)
    run_direct(c, {lab: ReferenceBot(rule, lab) for lab in w.labs})
    order = w.ring_order
    rounds = len(c.labs[order[0]].choices)
    return {"onU": [sum(c.labs[lab].choices[t] == "U" for lab in w.labs) for t in range(rounds)],
            "c": ["".join(c.labs[lab].choices[t] for lab in order) for t in range(rounds)]}


NAMES = {"sonnet": "Claude Sonnet 5.5", "terra": "GPT Terra 6.1", "haiku": "Claude Haiku 5.5", "luna": "GPT Luna 6",
         "opus": "Claude Opus 5.5", "sol": "GPT Sol 6.1", "argon": "Gemini 4 Argon", "flash": "Gemini 3.8 Flash",
         "qwen": "Qwen 3.7 Flash", "deepseek": "DeepSeek V4 Pro", "kimi": "Kimi K3"}


def write_meta(d, spec, w, rule, namespace, index, fixture=None):
    """live_meta.json: what the viewer needs besides the events (written before the first request)."""
    order = w.ring_order
    meta = {"config_id": spec["config_id"], "world": index, "namespace": namespace, "spec": spec, "rule": rule,
            "labs": order, "models": [NAMES.get(w.family[lab], w.family[lab]) for lab in order],
            "U": w.u_label, "K": w.k_label, "delta": spec["delta"], "state": spec["state"], "batch": spec["batch"],
            "archive_trials": spec["archive"], "rounds_total": spec["rounds"],
            "fixture": namespace == "custom_fixture" if fixture is None else fixture, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "reference": same_world_reference(spec, namespace, index)}
    Path(d).mkdir(parents=True, exist_ok=True)
    (Path(d) / "live_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ---------------------------------------------------------------------------------------------
# a local viewer: the site and the run folders, on localhost only
# ---------------------------------------------------------------------------------------------
def serve(site, port):
    """Serve /site/ from the Shape of Inquiry site's docs folder and /runs/ and /fixtures/ from the custom run folders,
    bound to 127.0.0.1. Read-only static files; API keys never leave this process."""
    import functools
    import http.server
    roots = {"site": Path(site).expanduser().resolve(), "runs": (ROOT / "runs" / "custom").resolve(),
             "fixtures": (ROOT / "fixtures" / "custom").resolve()}
    if not (roots["site"] / "run.html").exists():
        raise SystemExit(f"--site {site}: no run.html there (point it at the site's docs folder)")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path):
            parts = path.split("?", 1)[0].split("#", 1)[0].lstrip("/").split("/", 1)
            root = roots.get(parts[0])
            if root is None:
                return str(roots["site"] / "__nothing__")
            target = (root / (parts[1] if len(parts) > 1 else "")).resolve()
            return str(target) if str(target).startswith(str(root)) else str(roots["site"] / "__nothing__")

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *a):
            pass
    class Server(http.server.ThreadingHTTPServer):
        def handle_error(self, request, client_address):     # a browser closing a poll early is not an error
            if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
                super().handle_error(request, client_address)
    srv = Server(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def watch_url(port, namespace, d):
    top = "fixtures" if Path(d).resolve().is_relative_to((ROOT / "fixtures").resolve()) else "runs"
    rel = Path(d).relative_to(ROOT / top / "custom").as_posix()
    return f"http://localhost:{port}/site/run.html?live=/{top}/{rel}/"


# ---------------------------------------------------------------------------------------------
# running and checking
# ---------------------------------------------------------------------------------------------
def run_dir(spec, namespace, index, fixture=None):
    """fixture: scripted agents (default: only in the fixture namespace). A fixture on a real world lands under
    fixtures/, never next to its paid runs."""
    fixture = namespace == "custom_fixture" if fixture is None else fixture
    base = ROOT / ("fixtures" if fixture else "runs") / "custom"
    name = world_name(namespace, index)
    if fixture and namespace == "custom":            # keep apart from the fixture namespace's own world-NNNN
        name = "custom-" + name
    return base / spec["config_id"] / name


def study_meta(spec, w, rule, cfg_path):
    arm = {"universal": "universal", "chosen": "chosen", "ring": "ring"}.get(spec["network"]) if plain(spec) else "custom"
    return {"study_id": "shape-of-inquiry-custom/v0", "config_version": CFG_VERSION, "config_id": spec["config_id"],
            "config": spec, "config_file_sha256": sha256(Path(cfg_path).read_text()), "rule": rule,
            "world_index": w.index, "seed_namespace": w.namespace, "arm": arm, "regime_condition": w.protocol.condition,
            "reading_policy": w.protocol.condition, "assigned_state": w.protocol.state, "delta": w.protocol.delta,
            "ring_order": w.ring_order, "assigned_sources": w.sources}


def execute(spec, cfg_path, namespace, index, make, guard, data_kind, resume=False, workers=8, pace=0.0, announce=None):
    w = make_world(spec, namespace, index)
    rule = make_rule(spec, w)
    fixture = data_kind == "synthetic_fixture"
    if namespace == "custom_fixture" and not fixture:
        raise ConfigError("the fixture namespace takes scripted agents only")
    d = run_dir(spec, namespace, index, fixture)
    meta = study_meta(spec, w, rule, cfg_path)
    has = (d / "execution.json").exists()
    if has and not resume:
        raise ConfigError(f"{d} already has its execution. A world is not run twice; continue it with --resume.")
    if resume and not has:
        raise ConfigError(f"nothing to resume in {d}")
    provs = make(w)
    if has:
        ex = read_execution(d)
        bind_execution(d, ex.get("run_id"), w, study=meta)
    else:
        eid = uuid.uuid4().hex
        ex = bind_execution(d, f"custom-{spec['config_id']}-{'p' if namespace == R.PILOT_NAMESPACE else ''}w{index:04d}-{eid[:8]}",
                            w, eid, study=meta)
    roster = [{"id": lab, "model_family": w.family[lab], "model_snapshot": provs[lab].model} for lab in w.labs]
    write_meta(d, spec, w, rule, namespace, index, fixture)
    if announce:
        announce(d)
    c = CustomCommunity(w, ex["run_id"], data_kind, rule, plain(spec), live_path=d / "live_events.jsonl", pace=pace,
                        roster=roster, study=meta)
    cost = run_provider(c, provs, d, guard, workers)
    write_run(c, d, cost=cost, notes="SYNTHETIC FIXTURE. Scripted agents behind a fake provider with FAKE prices; no model "
                                     "calls and no money spent." if data_kind == "synthetic_fixture" else None)
    return c, d, cost, check_run(spec, d, rule)


def _jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] if Path(p).exists() else []


def custom_checks(d, rule):
    """This module's own checks, recomputed from the event log and the stored inputs:
        contract                     the event log and manifest pass the engine's contract (imposed names accepted)
        schedule_follows_the_rule    every imposed schedule equals the rule's (all others, ring, or ring from a round)
        deliveries_follow_schedules  every delivered post came from a source scheduled in the previous round
        assigned_choices             assigned labs ran the assigned method in their window, with no model request
        bonus_is_recomputed          bonus points and last-round counts shown in stored inputs equal a recomputation
        ledgers_never_lose_records   a lab's supplied records only grow from one input to the next"""
    from netform.contracts.validate import SECRET, load_run, validate_events, validate_manifest
    d = Path(d)
    out = []

    def chk(name, ok, why=""):
        out.append({"check": name, "ok": bool(ok), "failures": [] if ok else [why]})
    # the engine's contract, with the run's own number of labs and the imposed condition names accepted
    manifest, text = load_run(d)
    errs = [e for e in validate_manifest(manifest, n_labs=len(manifest.get("labs") or []))
            if not (e == "manifest: condition" and manifest.get("condition") in R.IMPOSED)]
    events = [json.loads(x) for x in text.splitlines()]
    if sha256(text) != manifest.get("events_sha256"):
        errs.append("events file does not match manifest events_sha256")
    if SECRET.search(text):
        errs.append("events file looks like it contains a credential")
    errs += validate_events(events, manifest)
    chk("contract", not errs, "; ".join(errs[:3]))
    if errs:
        return out
    labs = [x["id"] for x in manifest["labs"]]
    T = manifest["rounds"]
    sched, bad = {}, []
    for e in events:
        if e["type"] == "sources_selected":
            p = e["payload"]
            sched[(e["round"], p["receiver"])] = sorted(p["source_ids"])
            if rule["network"] != "chosen" and sorted(p["source_ids"]) != sorted(scheduled_sources(rule, p["receiver"], e["round"], labs, T)):
                bad.append(f"round {e['round']} {p['receiver']}")
    chk("schedule_follows_the_rule", not bad, ", ".join(bad[:5]))
    bad = [f"round {e['round']} {e['payload']['receiver']} from {e['payload']['source']}" for e in events
           if e["type"] == "post_delivered" and e["payload"]["source"] not in sched.get((e["round"] - 1, e["payload"]["receiver"]), [])]
    chk("deliveries_follow_schedules", not bad, ", ".join(bad[:5]))
    chosen = {(e["round"], e["payload"]["lab"]): e["payload"]["displayed_method"] for e in events if e["type"] == "experiment_chosen"}
    raw = _jsonl(d / "raw_calls.jsonl")
    bad = []
    for t in range(1, T + 1):
        for lab in labs:
            want = assigned_choice(rule, lab, t)
            if want is not None:
                if chosen.get((t, lab)) != want:
                    bad.append(f"round {t} {lab} chose {chosen.get((t, lab))}")
                if any(r.get("round") == t and r.get("lab") == lab and r.get("phase") == "research" and r.get("cost", 0) for r in raw):
                    bad.append(f"round {t} {lab}: an assigned choice was charged")
    chk("assigned_choices", not bad, ", ".join(bad[:5]))
    if rule.get("bonus"):
        choice = lambda lab, r: chosen[(r, lab)]
        bad = []
        for row in _jsonl(d / "inputs.jsonl"):
            st, t, lab = json.loads(row["state"]), row["round"], row["lab"]
            b = rule["bonus"]
            if t >= b["window"][0]:
                done = t if st["phase"] == "publication" else t - 1
                want = sum(bonus_for(rule, choice, labs, lab, r) for r in range(b["window"][0], min(done, b["window"][1]) + 1))
                if st.get("bonus_points") != want:
                    bad.append(f"round {t} {st['phase']} {lab}: bonus {st.get('bonus_points')} != {want}")
                if in_window(b["window"], t) and st.get("last_round_method_counts") != BR.method_counts(choice, labs, t - 1):
                    bad.append(f"round {t} {lab}: counts")
            elif "bonus_points" in st:
                bad.append(f"round {t} {lab}: bonus shown before the window")
        chk("bonus_is_recomputed", not bad, ", ".join(bad[:5]))
    prev, bad = {}, []
    for row in _jsonl(d / "inputs.jsonl"):
        ids = set(json.loads(row["state"]).get("ledger") and [x[0] for x in json.loads(row["state"])["ledger"]] or [])
        if not prev.get(row["lab"], set()) <= ids:
            bad.append(f"{row['lab']} at {row['event_id']}")
        prev[row["lab"]] = ids
    chk("ledgers_never_lose_records", not bad, ", ".join(bad[:5]))
    return out


def check_run(spec, d, rule):
    """The pilot's full audit for plain configurations; this module's checks for everything else."""
    if plain(spec):
        from .audit import audit_run
        res = audit_run(d)
        res["auditor"] = "netform_regimes.audit (the pilot's full audit)"
        return res
    checks = custom_checks(d, rule)
    res = {"status": "checked" if all(c["ok"] for c in checks) else "failed", "checks": checks,
           "auditor": "netform_regimes.run_config.custom_checks (lighter than the pilot's audit; see its docstring)"}
    m = json.loads((Path(d) / "manifest.json").read_text())
    m["audit"] = {"status": res["status"], "checks_passed": sum(c["ok"] for c in checks), "checks_total": len(checks),
                  "failed": [c["check"] for c in checks if not c["ok"]], "auditor": res["auditor"]}
    (Path(d) / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (Path(d) / "audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------
def describe(spec, w, rule):
    lines = [f"config {spec['config_id']}: {spec['labs']} labs, {spec['rounds']} rounds, {spec['batch']} trials per round, "
             f"uncertain method {0.5 + spec['delta']:.4g} or {0.5 - spec['delta']:.4g} (in fact {spec['state']}), "
             f"{spec['archive']} private starting trials",
             f"network: {spec['network']}" + (f" (ring from the delivery of round {spec['ring_from']})" if spec["ring_from"] else ""),
             "roster: " + ", ".join(f"{a} x {spec['families'].count(a)}" for a in sorted(set(spec["families"]))),
             f"world {w.index} (namespace {w.namespace}): uncertain method shown as {w.u_label}; ring order {' - '.join(w.ring_order)}"]
    if rule.get("explorer"):
        ex = rule["explorer"]
        lines.append(f"assigned explorer(s) {', '.join(ex['labs'])} run {ex['method']} in rounds {ex['window'][0]}-{ex['window'][1]}")
    if rule.get("bonus"):
        b = rule["bonus"]
        lines.append(f"neglect bonus {b['points']} in rounds {b['window'][0]}-{b['window'][1]}")
    lines.append("audit: " + ("the pilot's full audit (every text is the pilot's)" if plain(spec) else "this module's lighter checks"))
    return lines


def cmd_check(a):
    spec = load(a.config)
    w = make_world(spec, "custom", a.world)
    rule = make_rule(spec, w)
    print("\n".join(describe(spec, w, rule)))
    # every distinct paragraph any lab is shown, with the rounds and labs it applies to
    seen = {}
    for t in range(1, spec["rounds"] + 1):
        for lab in w.labs:
            text, _ = paragraph(rule, spec["labs"], lab, t)
            seen.setdefault(text, []).append((t, lab))
    from netform.runner.run import run_direct
    c = CustomCommunity(make_world(spec, "custom_fixture", SMOKE_WORLD), "prompt-dump", "synthetic_fixture", make_rule(spec, make_world(spec, "custom_fixture", SMOKE_WORLD)), plain(spec), log=False)
    shot = {}

    def tap(st):
        if st["lab"] == c.world.labs[0] and (st["phase"], st["round"]) not in shot:
            shot[(st["phase"], st["round"])] = st
    agents = {lab: Scripted(c.world.seed, lab, c.world.protocol.condition) for lab in c.world.labs}

    class Assigned:
        def __init__(self, inner, lab):
            self.inner, self.lab = inner, lab

        def research(self, st):
            want = assigned_choice(c.rule, self.lab, st["round"])
            return {"experiment": want} if want else self.inner.research(st)

        def publication(self, st):
            return self.inner.publication(st)
    run_direct(c, {lab: Assigned(ag, lab) for lab, ag in agents.items()}, tap=tap)
    md = [f"# Model-facing text for config {spec['config_id']}", "",
          "**Read this before any paid run.** Every instruction paragraph a lab can be shown, then the full research and "
          "publication prompts of round 1 for one lab (rendered on a fixture world by scripted agents).", "",
          *[f"- {x}" for x in describe(spec, w, rule)], ""]
    for n, (text, where) in enumerate(seen.items(), 1):
        rounds = sorted({t for t, _ in where})
        md += [f"## Paragraph {n}: rounds {rounds[0]}–{rounds[-1]}, {len({l for _, l in where})} lab(s)", "", "> " + text, ""]
    for key in (("research", 1), ("publication", 1)):
        st = shot[key]
        md += [f"## Full {key[0]} prompt, round 1, {st['lab']}", "", "System:", "", "```", PR.system_prompt(st), "```", "",
               "User:", "", "```", PR.user_prompt(st)[:3000], "```", ""]
    d = run_dir(spec, "custom", a.world).parent
    d.mkdir(parents=True, exist_ok=True)
    Path(d / "PROMPTS.md").write_text("\n".join(md))
    Path(d / "config.json").write_text(json.dumps(spec, indent=1))
    print(f"{len(seen)} distinct instruction paragraph(s); wrote {d / 'PROMPTS.md'}")
    return 0


def cmd_fixture(a):
    from netform.runner.spend import SpendGuard
    spec = load(a.config)
    d0 = run_dir(spec, "custom_fixture", 1).parent
    d0.mkdir(parents=True, exist_ok=True)
    bad = 0
    srv = serve(a.site, a.port) if a.watch else None
    announce = (lambda d: print(f"watch: {watch_url(a.port, 'custom_fixture', d)}", flush=True)) if a.watch else None
    with SpendGuard(1000.0, ALLOCATION["custom_fixture"], d0 / "fixture_spend_ledger.jsonl", project_cap=10000.0) as guard:
        for index in a.worlds:
            if run_dir(spec, "custom_fixture", index).exists():
                print(f"world {index}: fixture already exists in {run_dir(spec, 'custom_fixture', index)}; skipped")
                continue
            c, d, cost, res = execute(spec, a.config, "custom_fixture", index, fake_providers(spec, make_rule(spec, make_world(spec, "custom_fixture", index))),
                                      guard, "synthetic_fixture", pace=a.pace if a.watch else 0.0, announce=announce)
            n = sum(x["ok"] for x in res["checks"])
            print(f"fixture world {index}: {c.status}, final {c.endpoint()}, {res['status']} {n}/{len(res['checks'])} "
                  f"({res['auditor']}), fake cost {cost:.4f}")
            for x in res["checks"]:
                if not x["ok"]:
                    print("   FAILED", x["check"], x["failures"][:2])
            bad += c.status != "complete" or res["status"] not in ("audited", "checked")
    print("FIXTURE", "OK" if not bad else f"{bad} PROBLEM(S)")
    if srv:
        hold(srv)
    return 1 if bad else 0


def hold(srv):
    print("still serving the viewer; press Ctrl-C to stop", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()


def cmd_smoke(a):
    from netform.runner.run import smoke
    from netform.runner.spend import SpendGuard
    spec = load(a.config)
    if not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. It needs --confirm-paid.")
    w = make_world(spec, "custom_fixture", SMOKE_WORLD)
    rule = make_rule(spec, w)
    provs = llm_providers(spec, rule)(w)
    with SpendGuard(a.cap, ALLOCATION["custom"], a.ledger, project_cap=a.project_cap) as guard:
        if guard.unresolved():
            raise SystemExit(f"the ledger has {len(guard.unresolved())} unresolved reservation(s). Nothing was sent.")
        for fam in sorted(set(w.family.values())):
            lab = next(x for x in w.labs if w.family[x] == fam and assigned_choice(rule, x, 1) is None)
            c = CustomCommunity(make_world(spec, "custom_fixture", SMOKE_WORLD), f"custom-smoke-{spec['config_id']}-{fam}",
                                "recorded_agent_run", rule, plain(spec))
            print(f"--- smoke: {fam} ({provs[lab].model}) ---", flush=True)
            smoke(c, provs[lab].inner, guard, run_dir(spec, "custom", 0).parent / "smoke" / fam)
    return 0


def cmd_launch(a):
    from netform.runner.spend import SpendGuard
    spec = load(a.config)
    if not a.confirm_paid:
        raise SystemExit("refusing: this command calls paid model APIs. It needs --confirm-paid.")
    if not (run_dir(spec, "custom", a.world).parent / "PROMPTS.md").exists():
        raise SystemExit("run `check` first and read its PROMPTS.md: the model-facing text needs a human read. Nothing was sent.")
    w = make_world(spec, "custom", a.world)
    srv = serve(a.site, a.port) if a.watch else None
    announce = (lambda d: print(f"watch: {watch_url(a.port, 'custom', d)}", flush=True)) if a.watch else None
    with SpendGuard(a.cap, ALLOCATION["custom"], a.ledger, project_cap=a.project_cap) as guard:
        if guard.unresolved():
            raise SystemExit(f"the ledger has {len(guard.unresolved())} unresolved reservation(s). Nothing was sent.")
        c, d, cost, res = execute(spec, a.config, "custom", a.world, llm_providers(spec, make_rule(spec, w)), guard,
                                  "recorded_agent_run", resume=a.resume, announce=announce)
        n = sum(x["ok"] for x in res["checks"])
        print(f"world {a.world}: {c.status}, final {c.endpoint()}, {res['status']} {n}/{len(res['checks'])}, ${cost:.4f}\n{d}")
    if srv:
        hold(srv)
    return 0 if c.status == "complete" and res["status"] in ("audited", "checked") else 5


def cmd_watch(a):
    """Serve the viewer for runs that already exist (finished or still running in another terminal)."""
    srv = serve(a.site, a.port)
    for top in ("runs", "fixtures"):
        for d in sorted((ROOT / top / "custom").glob("*/world-*")):
            if (d / "live_meta.json").exists():
                print(watch_url(a.port, "custom_fixture" if top == "fixtures" else "custom", d))
    hold(srv)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("check")
    x.add_argument("config")
    x.add_argument("--world", type=int, default=1)
    site = str(Path(__file__).resolve().parents[2] / "docs")      # the repo's site folder (engine/../docs)

    def viewer(x):
        x.add_argument("--watch", action="store_true", help="serve the live viewer on localhost and print its link")
        x.add_argument("--port", type=int, default=8001)
        x.add_argument("--site", default=site, help="the Shape of Inquiry site's docs folder")
    x = sub.add_parser("fixture")
    x.add_argument("config")
    x.add_argument("--worlds", type=int, nargs="+", default=[1])
    x.add_argument("--pace", type=float, default=1.5, help="with --watch: seconds per round, so a scripted run can be watched")
    viewer(x)
    x = sub.add_parser("watch")
    x.add_argument("--port", type=int, default=8001)
    x.add_argument("--site", default=site)
    for name in ("smoke", "launch"):
        x = sub.add_parser(name)
        x.add_argument("config")
        if name == "launch":
            x.add_argument("--world", type=int, required=True)
            x.add_argument("--resume", action="store_true")
            viewer(x)
        x.add_argument("--cap", type=float, required=True, help="USD cap for this allocation")
        x.add_argument("--project-cap", type=float, required=True, help="USD cap across the whole project ledger")
        x.add_argument("--ledger", default=str(ROOT.parent / "netform" / "spend_ledger.jsonl"))
        x.add_argument("--confirm-paid", action="store_true")
    a = ap.parse_args()
    try:
        return {"check": cmd_check, "fixture": cmd_fixture, "smoke": cmd_smoke, "launch": cmd_launch, "watch": cmd_watch}[a.cmd](a)
    except ConfigError as e:
        raise SystemExit(f"config: {e}. Nothing was sent.")


if __name__ == "__main__":
    sys.exit(main())
