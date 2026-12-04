"""Replace provider request and response ids in published event logs with "redacted".

The ids (Anthropic req_/msg_, OpenAI resp_) identify calls on the account that made them and mean nothing to
anyone else. Fields are kept, so the logs still match the engine's event schema; only their values change.
tools/extract.py applies this to every log it writes. Run directly to redact logs already in docs/data/logs:

    python3 tools/redact_logs.py
"""
import gzip, json, re, sys
from pathlib import Path

ID = re.compile(r"\b(req|msg|resp|rs)_(?!redacted\b)[A-Za-z0-9]{8,}\b")


def _scrub(x):
    if isinstance(x, dict):
        return {k: ("redacted" if k.endswith(("request_id", "response_id")) and isinstance(v, str) and v else _scrub(v))
                for k, v in x.items()}
    if isinstance(x, list):
        return [_scrub(v) for v in x]
    if isinstance(x, str):
        return ID.sub(lambda m: f"{m.group(1)}_redacted", x)
    return x


def redact_event(e):
    """Every *request_id / *response_id field, and any provider id inside a string, in usage events."""
    if e.get("type") == "usage_recorded":
        e["payload"] = _scrub(e["payload"])
    return e


def redact_lines(lines):
    for line in lines:
        if line.strip():
            yield json.dumps(redact_event(json.loads(line)), ensure_ascii=False, separators=(",", ":")) + "\n"


def redact_file(path):
    with gzip.open(path, "rt", encoding="utf-8") as g:
        out = list(redact_lines(g))
    with gzip.open(path, "wt", encoding="utf-8") as g:
        g.writelines(out)
    return len(out)


if __name__ == "__main__":
    logs = sorted((Path(__file__).resolve().parents[1] / "docs" / "data" / "logs").glob("*.events.jsonl.gz"))
    for f in logs:
        print(f.name, redact_file(f), "events")
    left = sum(len(ID.findall(gzip.open(f, "rt").read())) for f in logs)
    print("ids left:", left)
    sys.exit(1 if left else 0)
