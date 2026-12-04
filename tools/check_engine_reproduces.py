"""Check that the released engine regenerates every experimental and archive record in the published logs.

Each pilot and rescue run in docs/data/logs was played in a fixed "world": every trial a lab could run is
decided in advance by the world's seed. This script rebuilds worlds 501-504 with engine/ and checks that
every record in every published log has exactly the successes the engine draws for that lab, round and method.
Free: no model calls, no API keys.

Usage (from the repo root):  python3 tools/check_engine_reproduces.py
"""
import gzip, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from netform_regimes import pilot, regimes as R          # noqa: E402

labels = dict(pilot.WORLDS["pilot"])                      # world index -> label shown for the uncertain method
arm = sorted(R.ARMS)[0]                                   # draws do not depend on the network arm
worlds = {i: pilot.make_world("pilot", i, arm, labels[i]) for i in labels}

checked, bad, per_file = 0, [], Counter()
for f in sorted((ROOT / "docs" / "data" / "logs").glob("*.events.jsonl.gz")):
    with gzip.open(f, "rt") as g:
        for line in g:
            e = json.loads(line)
            if e["type"] not in ("archive_generated", "experiment_completed"):
                continue
            rec = e["payload"]["record"]
            w = worlds[int(rec["record_id"].split(":")[0].split("-")[1])]
            slot = "archive" if rec["record_kind"] == "setup_archive" else rec["generated_round"]
            want = w.successes(rec["origin_lab"], slot, w.internal(rec["displayed_method"]))
            checked += 1; per_file[f.name] += 1
            if want != rec["successes"]:
                bad.append((f.name, rec["record_id"], rec["displayed_method"], rec["successes"], want))

for name, n in per_file.items():
    print(f"{name:45s} {n:4d} records")
print(f"\n{checked} records checked across {len(per_file)} logs; {len(bad)} mismatches")
for b in bad[:20]:
    print("MISMATCH", b)
sys.exit(1 if bad or not checked else 0)
