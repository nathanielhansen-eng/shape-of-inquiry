"""config.py: the configuration identity of a run, and the frozen protocol (review finding 2).

Every provider run has a configuration with two parts:

  scientific   everything that could change what an agent is asked or how it answers: task and
               institution parameters (limits included), condition, roster, assignment rules,
               requested model IDs, reasoning effort, output limit, sampling settings, prompt
               templates, response schemas, retry and repair policy, source hashes of the engine,
               prompt and adapter code, and dependency versions.
  accounting   the price schedule used for reservations and cost estimates.

scientific_id is the sha256 of the scientific part. It is written to run_config.json when a run
starts, to every provider attempt, to every checkpoint and to the manifest. A resume whose
scientific_id differs is refused before any request is sent: a changed configuration is a
different run and needs a different run directory. Accounting may change between sessions (a
provider changes a price); each accounting_id seen is kept in run_config.json.

pairing_id is the scientific part with the condition removed: the two conditions of one protocol
share it, which is what the paired comparison checks.

THE FREEZE FILE (netform/protocol_frozen.json) unlocks the held-out core seeds. Its format:

    {"freeze_version": "netform-freeze/1",
     "frozen_at": "<ISO date>", "frozen_by": "<who>",
     "core_seed_indices": [1, 2, ..., 20],
     "configs": {"chosen_sources": {"scientific_id": "<sha256>", "scientific": {...}},
                 "random_sources": {"scientific_id": "<sha256>", "scientific": {...}}}}

A core run starts only if the file parses, has this version, lists the seed index, has an entry for
the run's condition whose stored scientific_id equals the hash of its stored scientific part, and
that id equals the run's own. An empty, malformed or stale file unlocks nothing.

EXECUTION IDENTITY (review round 2) is a third thing, separate from seed and configuration.

  environmental seed   which world: the potential outcomes and assignments
  scientific_id        which protocol and model configuration
  execution_id         which actual attempt to run it: a random UUID, one per run directory

Lifecycle. An execution is born when a run directory is first used: execution.json is written
there (atomically, before the configuration is recorded and long before the first reservation)
with a fresh UUID, the run ID, the seed and the condition. Every reservation ID starts with the
execution ID; every saved provider attempt, every checkpoint and the manifest carry it. Resuming
means using the same directory: the ID is read back, never regenerated, and must agree with the
world being run and with every saved attempt and checkpoint, or the run is refused before any
request. Starting again, with the same or a different configuration, means a new directory and
therefore a new execution ID: nothing of the earlier execution (responses, failures, charges) can
be picked up, because no reservation or record of it matches. Two executions may share a seed and
a configuration; they are independent samples of the models' behaviour. A directory that has run
state but no execution.json has no identity and cannot be resumed.

LIMITATION. "terra" and "sonnet" resolve to provider-managed model IDs (gpt-6.1-terra,
claude-sonnet-5-5). The ID is frozen; the weights behind it are the provider's to change. Where a
dated snapshot ID exists it should be used in the roster; otherwise this is recorded as
"pinning": "provider-managed alias" and reported.
"""
from __future__ import annotations

import json
import os
import platform
import time
import uuid
from pathlib import Path

from ..agents import prompts
from ..engine.world import ENGINE_VERSION, SCHEMA_VERSION, canonical, sha256
from .base import MAX_REPAIRS, MAX_TRANSPORT_RETRIES

ROOT = Path(__file__).resolve().parents[1]
CONFIG_VERSION = "netform-config/1"
FREEZE_VERSION = "netform-freeze/1"
FREEZE_PATH = ROOT / "protocol_frozen.json"
CORE_SOURCES = ["engine/world.py", "engine/community.py", "agents/prompts.py", "runner/run.py", "runner/base.py",
                "runner/config.py", "runner/journal.py"]
ASSIGNMENT_RULES = {
    "environmental_seed": "namespace base + index (engine/world.py NAMESPACES)",
    "outcomes": "sha256 key (engine version, stream tag, seed, lab, round or archive, method, trial)",
    "label_mapping": "keyed shuffle of ten A and ten B within each block of twenty indices",
    "model_slots": "keyed shuffle of the sorted roster over lab-01..lab-08, per seed, same in both conditions",
    "directory_order": "keyed shuffle per lab, per seed, fixed within the run",
    "random_contacts": "keyed sample per lab and round (random_sources condition only)",
}


STUDY_VARIANT_FIELDS = ("delta", "condition", "state")     # the only protocol fields that differ within a study


class ConfigMismatch(Exception):
    pass


class FreezeError(Exception):
    pass


class ExecutionMismatch(Exception):
    """The run directory's identity does not match what is being run. Investigate; send nothing."""


def write_atomic(path: Path, text: str):
    """Whole file or nothing: write beside it, flush to disk, rename over."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


RUN_STATE_FILES = ("raw_calls.jsonl", "smoke_calls.jsonl", "checkpoint.json", "run_config.json")


def read_execution(run_dir: Path):
    f = Path(run_dir) / "execution.json"
    try:
        ex = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(ex, dict) or not isinstance(ex.get("execution_id"), str) or len(ex["execution_id"]) < 16:
            raise ValueError("no execution_id")
    except FileNotFoundError:
        raise ExecutionMismatch(f"{run_dir} has no execution.json: it is not a run directory that can be resumed") from None
    except (json.JSONDecodeError, ValueError) as e:
        raise ExecutionMismatch(f"{f} is unreadable ({e}). Investigate before resuming; nothing was sent.") from None
    return ex


def bind_execution(run_dir: Path, run_id: str, world, execution_id=None, study=None):
    """Give a fresh run directory its execution identity, or check that an existing one is the
    execution being resumed. Called before the configuration is bound and before any reservation."""
    run_dir = Path(run_dir)
    f = run_dir / "execution.json"
    want = {"run_id": run_id, "environmental_seed": world.seed, "seed_namespace": world.namespace,
            "seed_index": world.index, "condition": world.protocol.condition}
    if study is not None:       # a study execution is also bound to its scheduled row, state and delta
        want.update(study=study, delta=world.protocol.delta, actual_state=world.protocol.state)
    if f.exists():
        ex = read_execution(run_dir)
        bad = [k for k, v in want.items() if ex.get(k) != v]
        if execution_id is not None and ex["execution_id"] != execution_id:
            bad.append("execution_id")
        if bad:
            raise ExecutionMismatch(f"{run_dir} belongs to execution {ex['execution_id']} ({ex.get('run_id')}), which differs "
                                    f"from what is being run in: {', '.join(bad)}. Nothing was sent. Resume it with its own "
                                    "settings, or start a new execution in a new directory.")
        return ex
    present = [n for n in RUN_STATE_FILES if (run_dir / n).exists()]
    if present:
        raise ExecutionMismatch(f"{run_dir} holds run state ({', '.join(present)}) but no execution.json, so its identity "
                                "is unknown. It cannot be resumed. Nothing was sent.")
    ex = {"execution_id": execution_id or uuid.uuid4().hex, **want, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
          "identity_version": "netform-execution/1"}
    write_atomic(f, json.dumps(ex, indent=1))
    return ex


def source_hashes(paths):
    out = {}
    for rel in sorted(set(paths)):
        f = (ROOT / rel).resolve()
        out[rel] = sha256(f.read_text(encoding="utf-8"))
    return out


def dependency_versions(names):
    from importlib import metadata
    out = {"python": platform.python_version()}
    for n in sorted(set(names)):
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = "not installed"
    return out


def build_config(world, providers):
    P = world.protocol
    models, pricing, sources, deps = {}, {}, list(CORE_SOURCES), []
    for lab in world.labs:
        fam, prov = world.family[lab], providers[lab]
        d = prov.describe()
        if models.setdefault(fam, d) != d:
            raise ConfigMismatch(f"labs of family {fam!r} have different provider configurations")
        pricing[fam] = prov.pricing
        sources += prov.adapter_sources
        deps += prov.dependencies
    fams = sorted(world.family.values())
    scientific = {
        "config_version": CONFIG_VERSION, "engine_version": ENGINE_VERSION, "event_schema_version": SCHEMA_VERSION,
        "protocol": P.as_dict(),
        "roster": {f: fams.count(f) for f in sorted(set(fams))},
        "assignment_rules": ASSIGNMENT_RULES,
        "models": models,
        "prompt_templates_sha256": prompts.templates_hash(),
        "response_schemas": prompts.SCHEMAS,
        "retry_policy": {"transport_retries": MAX_TRANSPORT_RETRIES, "schema_repairs": MAX_REPAIRS,
                         "response_format": "JSON object parsed from reply text; validated; one fixed repair"},
        "memory_rules": "state rebuilt from the event log each request; inbox = selected feeds' posts of the "
                        "previous round only; notebook replaced each publication phase; no provider conversation",
        "source_sha256": source_hashes(sources),
        "dependencies": dependency_versions(deps),
    }
    accounting = {"pricing": pricing}
    sans = json.loads(canonical(scientific))
    sans["protocol"].pop("condition")
    # Shape of Inquiry: what every cell and true state of one study must share. It is NOT what makes two
    # runs comparable: each run is first checked exactly against its own frozen variant (study freeze),
    # and only the three fields the cell table and the plan prescribe are left out here.
    fam = json.loads(canonical(scientific))
    for k in STUDY_VARIANT_FIELDS:
        fam["protocol"].pop(k)
    return {"scientific": scientific, "scientific_id": sha256(canonical(scientific)),
            "pairing_id": sha256(canonical(sans)), "study_family_id": sha256(canonical(fam)),
            "accounting": accounting, "accounting_id": sha256(canonical(accounting))}


def diff(a, b, path=""):
    """Dotted paths at which two configurations differ (for a useful refusal message)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k), b.get(k), f"{path}.{k}" if path else str(k))
        return out
    return [] if a == b else [path]


def bind_run(run_dir: Path, config):
    """First start: record the configuration. Resume: refuse unless the scientific part is identical."""
    f = Path(run_dir) / "run_config.json"
    if f.exists():
        try:
            old = json.loads(f.read_text(encoding="utf-8"))
            old_id = old["scientific_id"]
        except (json.JSONDecodeError, KeyError) as e:
            raise ConfigMismatch(f"{f} is unreadable ({e}); this run cannot be resumed safely") from None
        if old_id != config["scientific_id"]:
            where = diff(old.get("scientific", {}), config["scientific"])
            raise ConfigMismatch("this execution was started under a different configuration; differs at: "
                                 + ", ".join(where[:12]) + ". An execution keeps one configuration. To run the new "
                                 "configuration, start a new execution: run the command again without --resume (it "
                                 "creates a new directory and a new execution identity), or pass a fresh directory.")
        seen = old.get("accounting_ids_seen", [])
    else:
        seen = []
    if config["accounting_id"] not in seen:
        seen.append(config["accounting_id"])
    write_atomic(f, json.dumps({**config, "accounting_ids_seen": seen}, indent=1))


def write_freeze(path: Path, configs: dict, core_seed_indices, frozen_by):
    """configs: {condition: config from build_config}."""
    doc = {"freeze_version": FREEZE_VERSION, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "frozen_by": frozen_by,
           "core_seed_indices": sorted(core_seed_indices),
           "configs": {c: {"scientific_id": cfg["scientific_id"], "scientific": cfg["scientific"]}
                       for c, cfg in configs.items()}}
    if len({cfg["pairing_id"] for cfg in configs.values()}) != 1:
        raise FreezeError("the conditions in one freeze must differ only in the condition")
    Path(path).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc


def check_freeze(config, condition, seed_index, path: Path = FREEZE_PATH):
    """Raise FreezeError unless the freeze file validly covers exactly this configuration."""
    path = Path(path)
    if not path.exists():
        raise FreezeError(f"the held-out core is locked: {path.name} does not exist")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise FreezeError(f"the freeze file is not valid JSON ({e})") from None
    if not isinstance(doc, dict) or doc.get("freeze_version") != FREEZE_VERSION:
        raise FreezeError("the freeze file has no recognised freeze_version")
    idx = doc.get("core_seed_indices")
    if not isinstance(idx, list) or not idx or any(not isinstance(i, int) for i in idx):
        raise FreezeError("the freeze file does not list core_seed_indices")
    if seed_index not in idx:
        raise FreezeError(f"core seed index {seed_index} is not in the frozen list")
    entry = (doc.get("configs") or {}).get(condition)
    if not isinstance(entry, dict) or not isinstance(entry.get("scientific"), dict):
        raise FreezeError(f"the freeze file has no configuration for condition {condition!r}")
    if sha256(canonical(entry["scientific"])) != entry.get("scientific_id"):
        raise FreezeError("the frozen configuration does not match its own stored hash")
    if entry["scientific_id"] != config["scientific_id"]:
        where = diff(entry["scientific"], config["scientific"])
        raise FreezeError("this run's configuration is not the frozen one; differs at: " + ", ".join(where[:12]))
    return doc


# ---------------------------------------------------------------------------------------------
# The Shape of Inquiry: study freeze (spec section 10.2)
# ---------------------------------------------------------------------------------------------
# The study has four cells, but the exact protocol also contains the true state, so there are EIGHT
# configuration variants, one per (cell, true state). All eight are frozen, together with the plan
# that says which block has which state. Format of netform/study/soi_frozen.json:
#
#   {"freeze_version": "soi-freeze/1", "study_id": "shape-of-inquiry/v1",
#    "frozen_at": "...", "frozen_by": "...",
#    "calibration_id": "<sha256>", "study_family_id": "<sha256>",
#    "plan": {...the whole main plan, with its plan_hash...},
#    "variants": {"cell-a|better": {"scientific_id": "<sha256>", "scientific": {...}},
#                 "cell-a|worse": {...}, ... eight entries ...}}
#
# A main run starts only if: the file parses and has this version; the plan matches its own hash
# and its balance rules; the plan and the freeze come from the calibration now in force, and the
# reference code has not changed since; the (block, cell) is a scheduled row; all eight variants
# are present, each matching its own stored hash, the cell table (delta, policy) and its state,
# and all sharing one study family; and the run's own configuration is exactly the variant for
# its cell and its block's assigned state. Anything else unlocks nothing.
STUDY_FREEZE_VERSION = "soi-freeze/1"
STUDY_FREEZE_PATH = ROOT / "study" / "soi_frozen.json"


def variant_key(cell_id, state):
    return f"{cell_id}|{state}"


def _check_variants(variants, reg):
    from .cells import CELLS
    want = {variant_key(c, s) for c in CELLS for s in ("better", "worse")}
    if not isinstance(variants, dict) or set(variants) != want:
        raise FreezeError("the study freeze must hold exactly the eight (cell, true state) variants")
    fams = set()
    for key, v in variants.items():
        cell, state = key.split("|")
        sci = v.get("scientific") if isinstance(v, dict) else None
        if not isinstance(sci, dict) or sha256(canonical(sci)) != v.get("scientific_id"):
            raise FreezeError(f"variant {key} does not match its own stored hash")
        p = sci.get("protocol", {})
        c = reg["cells"][cell]
        if p.get("delta") != c["delta"] or p.get("condition") != c["policy"] or p.get("state") != state:
            raise FreezeError(f"variant {key} does not have its cell's calibrated delta, reading policy and state")
        fam = json.loads(canonical(sci))
        for k in STUDY_VARIANT_FIELDS:
            fam["protocol"].pop(k, None)
        fams.add(sha256(canonical(fam)))
    if len(fams) != 1:
        raise FreezeError("the eight variants differ in more than delta, reading policy and true state")
    return fams.pop()


def write_study_freeze(path: Path, plan, variants: dict, reg, frozen_by):
    """variants: {"cell-a|better": config from build_config, ...}. Refuses anything inconsistent."""
    from .cells import PlanError, validate_plan
    try:
        validate_plan(plan, reg)
    except PlanError as e:
        raise FreezeError(f"the plan cannot be frozen: {e}") from None
    if plan["phase"] != "main":
        raise FreezeError("only a main-phase plan is frozen")
    stored = {k: {"scientific_id": cfg["scientific_id"], "scientific": cfg["scientific"]} for k, cfg in variants.items()}
    fam = _check_variants(stored, reg)
    doc = {"freeze_version": STUDY_FREEZE_VERSION, "study_id": plan["study_id"],
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "frozen_by": frozen_by,
           "calibration_id": reg["calibration_id"], "study_family_id": fam, "plan": plan, "variants": stored}
    write_atomic(Path(path), json.dumps(doc, indent=1))
    return doc


def check_study_freeze(config, block_id, cell_id, reg, path: Path = STUDY_FREEZE_PATH):
    """Raise FreezeError unless the study freeze validly covers exactly this run. Returns (doc, plan row)."""
    from .cells import PlanError, plan_row, validate_plan
    path = Path(path)
    if not path.exists():
        raise FreezeError(f"the main study is locked: {path.name} does not exist")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise FreezeError(f"the study freeze is not valid JSON ({e})") from None
    if not isinstance(doc, dict) or doc.get("freeze_version") != STUDY_FREEZE_VERSION:
        raise FreezeError("the study freeze has no recognised freeze_version")
    if doc.get("calibration_id") != reg["calibration_id"]:
        raise FreezeError("the study freeze was made under a different calibration than the one now in force")
    try:
        plan = validate_plan(doc.get("plan"), reg)
        row = plan_row(plan, block_id, cell_id)
    except PlanError as e:
        raise FreezeError(f"frozen plan: {e}") from None
    if plan["phase"] != "main":
        raise FreezeError("the frozen plan is not a main-phase plan")
    fam = _check_variants(doc.get("variants"), reg)
    if fam != doc.get("study_family_id"):
        raise FreezeError("the study freeze's family identity does not match its variants")
    entry = doc["variants"][variant_key(cell_id, row["true_state"])]
    if entry["scientific_id"] != config["scientific_id"]:
        where = diff(entry["scientific"], config["scientific"])
        raise FreezeError(f"this run is not the frozen variant for {cell_id} in a {row['true_state']}-U block; differs at: "
                          + ", ".join(where[:12]))
    return doc, row


# ---------------------------------------------------------------------------------------------
# Expected configurations (review of 16 November: outcome validation, fix 2)
# ---------------------------------------------------------------------------------------------
# An outcome is admitted to analysis only if its run is exactly the configuration that was written
# down BEFORE any outcome of that phase existed. Admissibility is never inferred from what the
# runs themselves have in common.
#   main phase              the study freeze (study/soi_frozen.json)
#   development, fixtures   an expectation file with the same content, <out>/soi/<phase>/expected.json,
#                           version "soi-expected/1". It is written before the first execution of the
#                           phase and cannot be written once any scheduled row has one. It never
#                           unlocks the main phase.
EXPECTED_VERSION = "soi-expected/1"


def write_expected(path: Path, plan, variants: dict, reg, written_by, any_execution_exists=False):
    """The eight expected (cell, true state) variants for a development or fixture phase."""
    from .cells import PlanError, validate_plan
    if any_execution_exists:
        raise FreezeError("expected configurations must be written before any row of the phase is executed")
    try:
        validate_plan(plan, reg)
    except PlanError as e:
        raise FreezeError(f"the plan is not valid: {e}") from None
    if plan["phase"] == "main":
        raise FreezeError("the main phase is validated against the study freeze, not an expectation file")
    stored = {k: {"scientific_id": cfg["scientific_id"], "scientific": cfg["scientific"]} for k, cfg in variants.items()}
    fam = _check_variants(stored, reg)
    doc = {"freeze_version": EXPECTED_VERSION, "study_id": plan["study_id"], "phase": plan["phase"],
           "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "written_by": written_by,
           "calibration_id": reg["calibration_id"], "study_family_id": fam, "plan": plan, "variants": stored}
    write_atomic(Path(path), json.dumps(doc, indent=1))
    return doc


def load_expected(path: Path, reg, plan):
    """The validated expectation document for the plan's phase, or FreezeError. For the main phase the
    document must be the study freeze; for other phases an expectation file."""
    from .cells import PlanError, validate_plan
    path = Path(path)
    if not path.exists():
        raise FreezeError(f"no expected configuration for the {plan['phase']} phase ({path.name} does not exist)")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise FreezeError(f"the expected-configuration file is not valid JSON ({e})") from None
    want = STUDY_FREEZE_VERSION if plan["phase"] == "main" else EXPECTED_VERSION
    if not isinstance(doc, dict) or doc.get("freeze_version") != want:
        raise FreezeError(f"the expected-configuration file is not a {want} document")
    if doc.get("calibration_id") != reg["calibration_id"]:
        raise FreezeError("the expected configurations were written under a different calibration")
    try:
        validate_plan(doc.get("plan"), reg)
    except PlanError as e:
        raise FreezeError(f"expected-configuration plan: {e}") from None
    if doc["plan"]["plan_hash"] != plan["plan_hash"]:
        raise FreezeError("the expected configurations were written for a different plan")
    if _check_variants(doc.get("variants"), reg) != doc.get("study_family_id"):
        raise FreezeError("the expected configurations do not match their own family identity")
    return doc


def check_expected(doc, config, cell_id, state):
    """Raise FreezeError unless config is exactly the expected variant for this cell and true state."""
    entry = doc["variants"][variant_key(cell_id, state)]
    if entry["scientific_id"] != config["scientific_id"] or entry["scientific"] != config["scientific"]:
        where = diff(entry["scientific"], config["scientific"])
        raise FreezeError(f"not the expected configuration for {cell_id} in a {state}-U block; differs at: " + ", ".join(where[:12]))
    return entry
