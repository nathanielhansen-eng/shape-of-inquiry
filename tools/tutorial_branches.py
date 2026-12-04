"""Put the World 504 continuations into the tutorial (docs/tutorial/index.html) in its own compact format.

Reads docs/data/runs/w504-rescue-*.json (built by tools/extract.py) and writes one line, `const RGB = {...};`, after
the tutorial's `const RG = ...;` line (replacing an earlier RGB line). Each round: c choices, s results, p Bayes's
reading, es/en evidence held, e who each seat received from (bit mask), and for the prize runs k = 1 where a lab
tested the uncertain method that round and did not attach the result to its post.

Check: the same conversion applied to the pilot's Universal run of World 504 must reproduce the tutorial's own data.

Usage: python3 tools/tutorial_branches.py
"""
import json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS, PAGE = ROOT / "docs/data/runs", ROOT / "docs/tutorial/index.html"
ARMS = {"explorer": "rescue-protected", "bonus": "rescue-bonus", "prize75": "rescue-prize-075", "prize150": "rescue-prize-150",
        "prize300": "rescue-prize-300", "prize150s": "rescue-prize-150-shared"}


def compact(run, arm):
    d = json.load(open(RUNS / f"w504-{run}.json"))
    rounds = []
    for row in d["rounds"]:
        r = dict(c=row["c"], s=row["s"], p=row["p"], es=[h[0] for h in row["h"]], en=[h[1] for h in row["h"]],
                 e=[sum(1 << j for j in src) for src in row["src"]])
        if "att" in row and "pz" in row:
            r["k"] = [int(ch == "U" and not a) for ch, a in zip(row["c"], row["att"])]
        rounds.append(r)
    return dict(w=504, arm=arm, U=d["U"], labs=[int(l[-2:]) for l in d["labs"]],
                fam="".join("s" if "Sonnet" in m else "t" for m in d["models"]), arch=d["archive"], rounds=rounds)


def main():
    text = PAGE.read_text()
    rg = json.loads(re.search(r"const RG\s*=\s*(\{.*?\});\n", text, re.S).group(1))
    theirs = next(c for c in rg["comms"] if c["w"] == 504 and c["arm"] == "universal")
    mine = compact("universal", "universal")
    for a, b in zip(theirs["rounds"], mine["rounds"]):
        assert a["c"] == b["c"] and a["s"] == b["s"] and a["es"] == b["es"] and a["en"] == b["en"] and a["e"] == b["e"], "conversion differs"
        assert all(abs(x - y) < 0.002 for x, y in zip(a["p"], b["p"]))
    assert {k: theirs[k] for k in ("labs", "fam", "arch", "U")} == {k: mine[k] for k in ("labs", "fam", "arch", "U")}
    line = "const RGB = " + json.dumps({"comms": [compact(run, arm) for arm, run in ARMS.items()]}, separators=(",", ":")) + ";\n"
    text = re.sub(r"const RGB = \{.*?\};\n", "", text, flags=re.S)
    i = text.index("\n", text.index("const RG = ")) + 1
    PAGE.write_text(text[:i] + line + text[i:])
    print("tutorial data written:", ", ".join(ARMS), f"({len(line) // 1024} KB); conversion check against the pilot run passes")


if __name__ == "__main__":
    main()
