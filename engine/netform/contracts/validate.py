"""validate.py: the versioned event and manifest contract (spec section 12).

Loading a malformed bundle must fail loudly, never be repaired. validate_run() returns a list of
problems; an empty list means the files satisfy the contract (not that the science is sound: that
is analysis/audit.py).
"""
import json
import re
from pathlib import Path

from ..engine.world import SCHEMA_VERSION, sha256

PHASES = ["setup", "delivery", "research", "experiment", "publication", "schedule", "terminal"]
DATA_KINDS = ["recorded_agent_run", "computational_baseline", "synthetic_fixture"]

# type -> (allowed phases, required payload keys)
EVENT_TYPES = {
    "run_started": (["setup"], ["engine_version", "protocol", "protocol_hash", "environmental_seed", "roster",
                                "label_mapping", "directory_orders", "actual_state", "condition", "data_kind"]),
    "archive_generated": (["setup"], ["record", "owner", "visibility"]),
    "input_committed": (["research", "publication"], ["lab", "input_phase", "input_hash", "event_cutoff",
                                                      "supplied_post_ids"]),
    "experiment_chosen": (["research"], ["lab", "displayed_method", "internal_method", "model_request_id"]),
    "experiment_completed": (["experiment"], ["record", "score_increment", "cumulative_score"]),
    "post_published": (["publication"], ["post_id", "author", "round", "body", "attachment_ids", "empty"]),
    "notebook_updated": (["publication"], ["lab", "text", "sha256", "visibility"]),
    "sources_selected": (["schedule"], ["receiver", "source_ids", "effective_round"]),
    "post_delivered": (["delivery"], ["post_id", "source", "receiver", "delivery_round", "empty"]),
    "record_delivered": (["delivery"], ["record_id", "origin_lab", "immediate_sender", "receiver", "post_id",
                                        "arrival", "arrival_round"]),
    "request_failed": (["research", "publication"], ["lab", "request_phase", "error_category", "attempt", "request_ref"]),
    "request_repaired": (["research", "publication"], ["lab", "request_phase", "error_category", "attempt", "request_ref"]),
    "usage_recorded": (["research", "publication"], ["lab", "usage", "pricing_snapshot", "billed_estimate_usd", "request_ref"]),
    "round_completed": (["schedule"], ["round", "choices", "u_investigators", "reading_adjacency",
                                       "delivery_adjacency", "scheduled_next", "ledger_hashes"]),
    "run_completed": (["terminal"], ["final_round_choice_class", "completed_rounds", "cost_usd", "audit_status"]),
    "run_incomplete": (["terminal"], ["category", "failed_round", "failed_phase", "completed_rounds", "cost_usd", "audit_status"]),
}
RECORD_KEYS = {"record_id", "origin_lab", "generated_round", "displayed_method", "trials", "successes", "record_kind"}
MANIFEST_KEYS = ["schema_version", "run_id", "data_kind", "condition", "status", "rounds", "labs", "task",
                 "protocol_hash", "events_path", "events_sha256", "event_count", "timing",
                 "observer_metadata_not_visible_to_agents"]
PLACEHOLDER = re.compile(r"resolved-at-freeze|sha256-of-|TODO|TBD|<[^>]*>|\{[a-z_]+\}", re.I)
SECRET = re.compile(r"sk-[A-Za-z0-9_\-]{16,}|sk-ant-|AIza[0-9A-Za-z_\-]{20,}|Bearer\s+[A-Za-z0-9._\-]{20,}")


def validate_manifest(m, n_labs=8):
    errs = [f"manifest: missing {k}" for k in MANIFEST_KEYS if k not in m]
    if errs:
        return errs
    if m["schema_version"] != SCHEMA_VERSION:
        errs.append(f"manifest: schema_version {m['schema_version']!r}")
    if m["data_kind"] not in DATA_KINDS:
        errs.append(f"manifest: data_kind {m['data_kind']!r}")
    if m["condition"] not in ("chosen_sources", "random_sources", "universal_reading"):
        errs.append("manifest: condition")
    if m["status"] not in ("complete", "incomplete"):
        errs.append("manifest: status")
    labs = m["labs"]
    if not isinstance(labs, list) or len(labs) != n_labs or len({x.get("id") for x in labs}) != n_labs:
        errs.append(f"manifest: roster must list {n_labs} distinct labs")
    for field in (m["protocol_hash"], m["events_sha256"], *[str(x.get("model_snapshot")) for x in labs]):
        if PLACEHOLDER.search(str(field)):
            errs.append(f"manifest: unresolved placeholder {field!r}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(m["events_sha256"])):
        errs.append("manifest: events_sha256 is not a sha256 hex digest")
    if SECRET.search(json.dumps(m)):
        errs.append("manifest: looks like it contains a credential")
    return errs


def validate_events(events, manifest):
    errs = []
    ids = set()
    T = manifest["rounds"]
    for i, e in enumerate(events):
        where = f"event {i}"
        for k in ("schema_version", "run_id", "event_id", "sequence", "round", "phase", "type", "payload"):
            if k not in e:
                errs.append(f"{where}: missing {k}")
        if errs:
            return errs[:20]
        if e["schema_version"] != SCHEMA_VERSION or e["run_id"] != manifest["run_id"]:
            errs.append(f"{where}: wrong schema_version or run_id")
        if e["sequence"] != i:
            errs.append(f"{where}: sequence {e['sequence']} is not monotone from zero")
        if e["event_id"] in ids:
            errs.append(f"{where}: duplicate event_id")
        ids.add(e["event_id"])
        if e["type"] not in EVENT_TYPES:
            errs.append(f"{where}: unknown type {e['type']!r}")
            continue
        phases, keys = EVENT_TYPES[e["type"]]
        if e["phase"] not in phases:
            errs.append(f"{where}: {e['type']} in phase {e['phase']!r}")
        if not isinstance(e["round"], int) or not 0 <= e["round"] <= T or (e["phase"] == "setup") != (e["round"] == 0):
            errs.append(f"{where}: round {e['round']!r} out of range for phase {e['phase']}")
        for k in keys:
            if k not in e["payload"]:
                errs.append(f"{where}: {e['type']} payload missing {k}")
        if e["type"] == "input_committed" and not ("supplied_record_ids" in e["payload"] or "supplied_record_count" in e["payload"]):
            errs.append(f"{where}: input_committed needs supplied_record_ids (or its count, in a public export)")
        rec = e["payload"].get("record")
        if rec is not None and set(rec) != RECORD_KEYS:
            errs.append(f"{where}: malformed record")
        if len(errs) > 20:
            return errs[:20]
    if not events or events[0]["type"] != "run_started":
        errs.append("log does not start with run_started")
    if not events or events[-1]["type"] not in ("run_completed", "run_incomplete"):
        errs.append("log does not end with run_completed or run_incomplete")
    elif (events[-1]["type"] == "run_completed") != (manifest["status"] == "complete"):
        errs.append("manifest status disagrees with the terminal event")
    order = [(e["round"], PHASES.index(e["phase"])) for e in events if e["type"] in EVENT_TYPES and e["phase"] != "terminal"]
    if order != sorted(order):
        errs.append("events are not in round and phase order")
    return errs


def load_run(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    text = (run_dir / manifest.get("events_path", "events.jsonl")).read_text(encoding="utf-8")
    return manifest, text


def validate_run(run_dir):
    try:
        manifest, text = load_run(run_dir)
    except (OSError, json.JSONDecodeError) as e:
        return [f"cannot load: {e}"], None, None
    errs = validate_manifest(manifest)
    if errs:
        return errs, manifest, None
    if sha256(text) != manifest["events_sha256"]:
        return ["events file does not match manifest events_sha256"], manifest, None
    if SECRET.search(text):
        return ["events file looks like it contains a credential"], manifest, None
    try:
        events = [json.loads(line) for line in text.splitlines()]
    except json.JSONDecodeError as e:
        return [f"events file is not JSON lines: {e}"], manifest, None
    if len(events) != manifest["event_count"]:
        errs.append("event_count disagrees with the events file")
    return errs + validate_events(events, manifest), manifest, events
