"""metrics.py: descriptive network summaries and scientific endpoints (spec section 9).

Everything is computed from the event log. The community is the unit: run_metrics() gives one
community's summaries, cohort() puts communities side by side with descriptive intervals.
These are descriptions. A reading edge means "was included in the model input", not trust or
influence; an association between a network statistic and an outcome is not a cause.

    python -m netform.analysis.metrics netform/fixtures/runs/*      # markdown table + metrics.json per run
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from ..contracts.validate import validate_run
from ..engine.bayes import evidence_balance, posterior_better
from ..engine.world import canonical, sha256, stream

BRANDS = re.compile(r"\b(gpt|openai|chatgpt|claude|anthropic|sonnet|opus|haiku|terra|gemini|google|llama|deepseek|qwen)\b", re.I)


def jaccard(a, b):
    a, b = set(a), set(b)
    return None if not (a | b) else len(a & b) / len(a | b)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def run_metrics(manifest, events, null_draws=2000):
    rs = events[0]["payload"]
    labs = [r["id"] for r in rs["roster"]]
    fam = {r["id"]: r["model_family"] for r in rs["roster"]}
    u_label, delta = rs["label_mapping"]["U"], rs["protocol"]["delta"]
    n, window = len(labs), rs["protocol"]["window"]
    rounds = [e["payload"] for e in events if e["type"] == "round_completed"]
    per_round, prev = [], None
    same_edges = edges_total = aligned = 0
    jacc, empty_empty = [], 0
    sizes = []                                   # (round, receiver, k) for the size-preserving randomization
    for r in rounds:
        adj = r["reading_adjacency"]
        e = sum(len(v) for v in adj.values())
        readers = {lab: sum(lab in v for v in adj.values()) for lab in labs}
        conc = sum((c / e) ** 2 for c in readers.values()) if e else None
        al = sum(r["choices"][i] == r["choices"][j] for i, v in adj.items() for j in v)
        same = sum(fam[i] == fam[j] for i, v in adj.items() for j in v)
        row = {"round": r["round"], "density": e / (n * (n - 1)), "edges": e,
               "delivery_edges": sum(len(v) for v in r["delivery_adjacency"].values()),
               "readers_per_source": readers, "attention_concentration": conc,
               "u_investigators": r["u_investigators"],
               "same_choice_edge_fraction": al / e if e else None,
               "empty_read_sets": sum(not v for v in adj.values()), "full_read_sets": sum(len(v) == n - 1 for v in adj.values())}
        if prev is not None:
            for lab in labs:
                j = jaccard(prev[lab], adj[lab])
                if j is None:
                    empty_empty += 1
                else:
                    jacc.append(j)
        prev = adj
        same_edges, edges_total, aligned = same_edges + same, edges_total + e, aligned + al
        sizes += [(r["round"], lab, len(v)) for lab, v in adj.items()]
        per_round.append(row)

    # size-preserving randomization: each lab keeps its number of sources each round, identities random.
    # A benchmark for assortment and persistence, not a simulated scientific counterfactual.
    rng = stream("metrics-null", manifest["run_id"])
    null_same, null_j = [], []
    others = {lab: [x for x in labs if x != lab] for lab in labs}
    for _ in range(null_draws if edges_total else 0):
        s, js, last = 0, [], {}
        for t, lab, k in sizes:
            pick = rng.sample(others[lab], k)
            s += sum(fam[lab] == fam[x] for x in pick)
            if lab in last:
                j = jaccard(last[lab], pick)
                if j is not None:
                    js.append(j)
            last[lab] = pick
        null_same.append(s / edges_total)
        null_j.append(mean(js))

    def interval(xs):
        xs = sorted(x for x in xs if x is not None)
        return None if not xs else [xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]]

    # evidence access
    recs, held = {}, {lab: set() for lab in labs}
    stats = {lab: {"distinct": 0, "from_others": 0, "repeats": 0, "delays": []} for lab in labs}
    att = {"original": 0, "forwarded": 0}
    numeric_text = disclosures = posts_nonempty = 0
    cost = defaultdict(float)
    fails = defaultdict(int)
    first_valid = requests = 0
    for e in events:
        p, typ = e["payload"], e["type"]
        if typ in ("archive_generated", "experiment_completed"):
            rec = p["record"]
            recs[rec["record_id"]] = rec
            held[rec["origin_lab"]].add(rec["record_id"])
        elif typ == "record_delivered":
            st = stats[p["receiver"]]
            if p["record_id"] in held[p["receiver"]]:
                st["repeats"] += 1
            else:
                held[p["receiver"]].add(p["record_id"])
                st["from_others"] += 1
                st["delays"].append(p["arrival_round"] - recs[p["record_id"]]["generated_round"])
        elif typ == "post_published":
            for k in p.get("attachment_kinds", {}).values():
                att[k] += 1
            posts_nonempty += not p["empty"]
            numeric_text += bool(re.search(r"\d", p["body"]))
            disclosures += bool(BRANDS.search(p["body"]))
        elif typ == "usage_recorded":
            cost[f"{p['request_phase']}"] += p["billed_estimate_usd"]
            requests += p["attempt"] == 0
            first_valid += p["attempt"] == 0
        elif typ == "request_failed":
            fails[p["error_category"]] += 1
            first_valid -= p["attempt"] == 0 and p["error_category"] == "schema"
    for lab in labs:
        stats[lab]["distinct"] = len(held[lab])
        d = stats[lab].pop("delays")
        stats[lab]["mean_delay_rounds"] = mean(d)
        stats[lab]["fraction_from_others"] = stats[lab]["from_others"] / len(held[lab])
        stats[lab]["bayes_reference_p_better"] = posterior_better(
            evidence_balance([recs[x] for x in held[lab]], u_label), delta)

    u = [r["u_investigators"] for r in rounds]
    spells, run = [], 0
    for x in u:
        if x == 0:
            run += 1
        elif run:
            spells.append(run)
            run = 0
    if run:
        spells.append(run)
    zero = [i + 1 for i, x in enumerate(u) if x == 0]
    term = events[-1]["payload"]
    scores = rounds[-1]["scores"] if rounds else {}
    by_fam = defaultdict(list)
    for row in per_round:
        for lab, c in row["readers_per_source"].items():
            by_fam[fam[lab]].append(c)
    last_w = defaultdict(int)
    for r in rounds[-window:]:
        for i, v in r["delivery_adjacency"].items():
            for j in v:
                last_w[f"{j}->{i}"] += 1
    return {
        "run_id": manifest["run_id"], "data_kind": manifest["data_kind"], "condition": manifest["condition"],
        "status": manifest["status"], "completed_rounds": len(rounds),
        "seed_namespace": rs["seed_namespace"], "environmental_seed": rs["environmental_seed"],
        "technical_failure": None if manifest["status"] == "complete" else term.get("category"),
        "pairing": {     # what two runs must share to be a valid chosen/random pair
            "protocol_without_condition": sha256(canonical({k: v for k, v in rs["protocol"].items() if k != "condition"})),
            "assignments": sha256(canonical({"model_slots": fam, "directory": rs["directory_orders"],
                                             "label_mapping": rs["label_mapping"]})),
            "config_pairing_id": (manifest.get("config") or {}).get("pairing_id")},
        "network": {
            "mean_density": mean([r["density"] for r in per_round[1:]]),          # round 1 has no reading by design
            "mean_attention_concentration": mean([r["attention_concentration"] for r in per_round]),
            "rounds_with_empty_graph": sum(r["edges"] == 0 for r in per_round),
            "mean_source_overlap_jaccard": mean(jacc), "empty_to_empty_transitions": empty_empty,
            "null_source_overlap": {"mean": mean(null_j), "interval95": interval(null_j)},
            "same_model_edge_fraction": same_edges / edges_total if edges_total else None,
            "null_same_model": {"simple_expectation": 3 / 7, "mean": mean(null_same), "interval95": interval(null_same)},
            "same_choice_edge_fraction": aligned / edges_total if edges_total else None,
            "mean_readers_by_model_family": {k: mean(v) for k, v in sorted(by_fam.items())},
            "final_round_reading_edges": per_round[-1]["edges"] if per_round else None,
            f"trailing_{window}_round_delivery_weights_at_end": dict(sorted(last_w.items())),
        },
        "evidence": {"per_lab": stats, "attachments": att, "posts_nonempty": posts_nonempty,
                     "posts_with_numbers_in_text": numeric_text, "possible_model_identity_disclosures": disclosures},
        "endpoints": {
            "u_fraction_of_lab_rounds": sum(u) / (n * len(u)) if u else None, "u_investigators_by_round": u,
            "first_zero_u_round": zero[0] if zero else None, "zero_u_spell_lengths": spells,
            "u_resumed_after_zero": bool(zero) and any(x > 0 for x in u[zero[0]:]),
            "final_round_choice_class": term.get("final_round_choice_class"),
            "erroneous_final_round_unanimity": term.get("erroneous_final_round_unanimity"),
            "scores": scores, "community_score": sum(scores.values()),
        },
        "operations": {"cost_usd_by_phase": dict(cost), "failures_by_category": dict(fails),
                       "first_attempt_valid_rate": first_valid / requests if requests else None},
        "per_round": per_round,
    }


# -- cohort-level description -------------------------------------------------------------------
def clopper_pearson(k, n, alpha=0.05):
    """Exact binomial interval (bisection on the binomial tail; no SciPy needed)."""
    def cdf(p, kk):
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(kk + 1))

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: 1 - cdf(p, k - 1) < alpha / 2)
    high = 1.0 if k == n else solve(lambda p: cdf(p, k) > alpha / 2)
    return [low, high]


def bootstrap_mean(xs, draws=20000, key="cohort"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    rng = stream("bootstrap", key, len(xs))
    ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(draws))
    return {"mean": sum(xs) / len(xs), "interval95": [ms[int(0.025 * draws)], ms[int(0.975 * draws) - 1]], "n": len(xs)}


def paired_bootstrap(a, b, draws=20000, key="paired"):
    """Mean of a - b over pairs, resampling whole pairs (environmental-seed blocks) jointly (spec 9.4).
    Callers pass values already joined by seed: see paired_comparison."""
    d = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    out = bootstrap_mean(d, draws, key)
    if out:
        out["paired_differences"] = d
    return out


class CohortError(ValueError):
    pass


def _one_kind(metrics, what):
    kinds = {(m["condition"], m["data_kind"]) for m in metrics}
    if len(kinds) > 1:
        raise CohortError(f"{what} mixes conditions or data kinds: {sorted(kinds)}. Summarise each separately.")
    seeds = [m["environmental_seed"] for m in metrics]
    dup = sorted({s for s in seeds if seeds.count(s) > 1})
    if dup:
        raise CohortError(f"{what} has more than one community for environmental seed(s) {dup}")


def endpoint_bounds(metrics, endpoint="erroneous_final_round_unanimity"):
    """An endpoint rate over SCHEDULED communities, with the incomplete ones bounded, not guessed.

    k communities completed with the endpoint, n completed, m did not complete, N = n + m scheduled.
    Reported: k/n among completed communities (with its exact interval), and the range the
    scheduled-community rate must lie in whatever the incomplete ones would have done:
    k/N (none of them) to (k + m)/N (all of them). Incomplete communities are technical failures.
    They are never counted as having or not having the endpoint, and never replaced."""
    done = [m for m in metrics if m["status"] == "complete"]
    N, n = len(metrics), len(done)
    k = sum(bool(m["endpoints"][endpoint]) for m in done)
    miss = N - n
    return {"endpoint": endpoint, "scheduled": N, "complete": n, "incomplete": miss, "observed": k,
            "among_completed": {"rate": k / n if n else None, "denominator": n,
                                "exact95": clopper_pearson(k, n) if n else None,
                                "label": f"{k}/{n} of completed communities" if n else "no community completed"},
            "scheduled_bounds": {"lower": k / N if N else None, "upper": (k + miss) / N if N else None,
                                 "label": f"between {k}/{N} and {k + miss}/{N} of scheduled communities" if N else "nothing scheduled"},
            "incomplete_runs": [{"run_id": m["run_id"], "environmental_seed": m["environmental_seed"],
                                 "technical_failure": m["technical_failure"], "completed_rounds": m["completed_rounds"]}
                                for m in metrics if m["status"] != "complete"]}


def cohort(metrics, draws=20000):
    """One condition, one data kind. Community is the unit; incomplete communities are bounded."""
    _one_kind(metrics, "this cohort")
    done = [m for m in metrics if m["status"] == "complete"]
    get = lambda *path: [_dig(m, path) for m in done]
    lab = f"completed communities only (n={len(done)} of {len(metrics)} scheduled)"
    return {
        "condition": metrics[0]["condition"] if metrics else None, "data_kind": metrics[0]["data_kind"] if metrics else None,
        "scheduled": len(metrics), "complete": len(done), "incomplete": len(metrics) - len(done),
        "erroneous_final_round_unanimity": endpoint_bounds(metrics),
        "final_class_counts": {"denominator": lab, **{c: sum(m["endpoints"]["final_round_choice_class"] == c for m in done)
                                                      for c in ("all_U", "all_K", "split")}},
        "completion_conditioned_means": {
            "denominator": lab,
            "u_fraction_of_lab_rounds": bootstrap_mean(get("endpoints", "u_fraction_of_lab_rounds"), draws, "u"),
            "mean_density": bootstrap_mean(get("network", "mean_density"), draws, "density"),
            "mean_source_overlap_jaccard": bootstrap_mean(get("network", "mean_source_overlap_jaccard"), draws, "jaccard"),
            "same_model_edge_fraction": bootstrap_mean(get("network", "same_model_edge_fraction"), draws, "same"),
            "community_score": bootstrap_mean(get("endpoints", "community_score"), draws, "score")},
        "analyses_reported": 6,
    }


def paired_comparison(chosen, random_, measures=(("endpoints", "u_fraction_of_lab_rounds"), ("endpoints", "community_score"),
                                                 ("network", "mean_density")), draws=20000):
    """Chosen-source minus random-source, joined EXPLICITLY by environmental seed.

    Order of the inputs is irrelevant. A pair is eligible only if both communities completed and they
    share the protocol (apart from the condition), the population and label assignments, and, where
    recorded, the frozen configuration. Seeds without a partner, incomplete partners and incompatible
    pairs are listed, not dropped silently."""
    for group, cond in ((chosen, "chosen_sources"), (random_, "random_sources")):
        _one_kind(group, f"the {cond} side")
        if group and group[0]["condition"] != cond:
            raise CohortError(f"expected {cond} communities, got {group[0]['condition']}")
    if chosen and random_ and chosen[0]["data_kind"] != random_[0]["data_kind"]:
        raise CohortError("the two sides are different data kinds")
    a = {m["environmental_seed"]: m for m in chosen}
    b = {m["environmental_seed"]: m for m in random_}
    eligible, incompatible, incomplete = [], [], []
    for seed in sorted(set(a) & set(b)):
        x, y = a[seed], b[seed]
        diff = [k for k in ("protocol_without_condition", "assignments", "config_pairing_id") if x["pairing"][k] != y["pairing"][k]]
        if diff:
            incompatible.append({"environmental_seed": seed, "differs_in": diff})
        elif x["status"] != "complete" or y["status"] != "complete":
            incomplete.append({"environmental_seed": seed, "chosen": x["status"], "random": y["status"]})
        else:
            eligible.append(seed)
    out = {"joined_by": "environmental_seed", "eligible_pairs": eligible,
           "missing_partner": {"chosen_only": sorted(set(a) - set(b)), "random_only": sorted(set(b) - set(a))},
           "incomplete_pairs": incomplete, "incompatible_pairs": incompatible,
           "erroneous_final_round_unanimity": {"chosen": endpoint_bounds(chosen), "random": endpoint_bounds(random_)},
           "contrasts": {}}
    for path in measures:
        xs = [_dig(a[s], path) for s in eligible]
        ys = [_dig(b[s], path) for s in eligible]
        out["contrasts"][".".join(path)] = {"direction": "chosen minus random", "pairs": len(eligible),
                                            **(paired_bootstrap(xs, ys, draws, "paired:" + ".".join(path)) or {"mean": None})}
    return out


def _dig(m, path):
    for k in path:
        m = m[k]
    return m


def f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


if __name__ == "__main__":
    rows = []
    for d in sys.argv[1:]:
        errs, manifest, events = validate_run(d)
        if errs:
            print(f"{d}: INVALID {errs[:2]}")
            continue
        m = run_metrics(manifest, events)
        (Path(d) / "metrics.json").write_text(json.dumps(m, indent=1))
        rows.append(m)
    print("| run | kind | status | final class | U share | first zero-U | density | overlap (null) | same-model (null) | same-choice edges |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for m in rows:
        nw, ep = m["network"], m["endpoints"]
        print(f"| {m['run_id']} | {m['data_kind']} | {m['status']} | {ep['final_round_choice_class']} | "
              f"{f(ep['u_fraction_of_lab_rounds'])} | {ep['first_zero_u_round']} | {f(nw['mean_density'])} | "
              f"{f(nw['mean_source_overlap_jaccard'])} ({f(nw['null_source_overlap']['mean'])}) | "
              f"{f(nw['same_model_edge_fraction'])} ({f(nw['null_same_model']['mean'])}) | {f(nw['same_choice_edge_fraction'])} |")
