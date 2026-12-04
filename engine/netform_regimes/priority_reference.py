"""Discovery prize (after Kitcher 1990's priority rule): what the posterior-greedy reference does under it. Free.

The rule under test, from the world-504 branch point (after round 5, universal reading, 8 labs):

    At the end of the final round the state is revealed. If the uncertain method is the better one, a prize of P
    points is divided among the labs in proportion to the trials each ran on it from round 6 on. Otherwise no prize.

The reference lab is the rescue branches' ReferenceAgent with one term added. Each round it compares
    known method:      batch * 0.5                  + q * P * share_if_it_runs_the_known_method
    uncertain method:  batch * E[rate | evidence]   + q * P * share_if_it_runs_the_uncertain_method
where q is its posterior that the uncertain method is better and the shares are the lab's share of prize trials at
the end of THIS round, assuming every other lab repeats its previous round's choice. It does not plan ahead. Ties
go to the uncertain method. With P = 0 this is exactly the unchanged reference.

Additive: imports the engine read-only, writes only study/priority_reference.{json,md}. No model, no money.

    python -m netform_regimes.priority_reference            # Monte Carlo from the branch point + world 504 itself
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent
PRIZES = [0, 2, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 600, 800]
LABS, BATCH, P_HI, P_LO = 8, 10, 0.525, 0.475
FIRST, LAST = 6, 40
DEFICIT = 22                      # world 504 after round 5: 94 successes, 116 failures on the uncertain method
LLR = math.log(P_HI / P_LO)


def posterior(bal):
    return 1.0 / (1.0 + np.exp(np.clip(-bal * LLR, -700, 700)))


def chooses_u(q, own, total, others_prev, prize):
    """The reference's choice. own/total: prize trials so far (this lab, all labs); others_prev: labs other than
    this one that ran the uncertain method in the preceding round."""
    exp_u = BATCH * (q * P_HI + (1 - q) * P_LO)
    o = BATCH * others_prev
    share_u = (own + BATCH) / (total + o + BATCH)
    with np.errstate(divide="ignore", invalid="ignore"):
        share_k = np.where(total + o > 0, own / np.maximum(total + o, 1), 0.0)
    return exp_u + q * prize * share_u >= BATCH * 0.5 + q * prize * share_k


def monte_carlo(prize, rate, n=200_000, seed=20261201):
    """All eight labs hold the same evidence and the same prize trials, so they move together: 0 or 8 on U."""
    rng = np.random.default_rng(seed)
    bal = np.full(n, -DEFICIT, dtype=np.int64)
    total = np.zeros(n, dtype=np.int64)
    prev = np.zeros(n, dtype=np.int64)
    succ = np.zeros(n, dtype=np.int64)                  # experimental successes, all labs, rounds 6-40
    flips = np.zeros(n, dtype=np.int64)
    for t in range(FIRST, LAST + 1):
        on = np.where(chooses_u(posterior(bal), total / LABS, total, (LABS - 1) * (prev > 0), prize), LABS, 0)
        s = rng.binomial(BATCH * on, rate)
        succ += s + rng.binomial(BATCH * (LABS - on), 0.5)
        bal = bal + 2 * s - BATCH * on
        total = total + BATCH * on
        if t > FIRST:
            flips += on != prev
        prev = on
    fav = bal >= 0
    return {"on_uncertain_round_40": float((prev == LABS).mean()),
            "evidence_favours_uncertain_after_40": float(fav.mean()),
            "mean_uncertain_trials_6_40": float(total.mean()),
            "median_uncertain_trials_6_40": float(np.median(total)),
            "mean_successes_per_lab_6_40": float(succ.mean() / LABS),
            "mean_switches": float(flips.mean())}


def world_504(prize):
    """The same reference on world 504's own potential outcomes (the pilot's seed), lab by lab."""
    from netform.engine.world import Protocol
    from . import regimes as R
    from .pilot import WORLDS
    P = Protocol(n_labs=LABS, rounds=LAST, batch=BATCH, delta=0.025, archive_trials=10, state="better", condition="imposed_all")
    w = R.RegimeWorld(P, R.PILOT_NAMESPACE, 504, None, u_label=dict(WORLDS["pilot"])[504])
    bal, own, prev, traj, succ = -DEFICIT, {lab: 0 for lab in w.labs}, {lab: False for lab in w.labs}, [], 0
    for t in range(FIRST, LAST + 1):
        q, total = float(posterior(np.float64(bal))), sum(own.values())
        pick = {lab: bool(chooses_u(q, own[lab], total, sum(prev[x] for x in w.labs if x != lab), prize)) for lab in w.labs}
        for lab in w.labs:
            if pick[lab]:
                s = w.successes(lab, t, "U")
                bal += 2 * s - BATCH
                own[lab] += BATCH
                succ += s
            else:
                succ += w.successes(lab, t, "K")
        prev = pick
        traj.append(sum(pick.values()))
    return {"labs_on_uncertain_rounds_6_40": traj, "balance_after_40": bal, "uncertain_trials_6_40": sum(own.values()),
            "successes_6_40": succ}


def main():
    out = {"rule": "prize P split by uncertain-method trials from round 6, paid only if the uncertain method is better",
           "branch_point": {"balance": -DEFICIT, "posterior_better": float(posterior(np.float64(-DEFICIT)))},
           "prizes": PRIZES, "better": {}, "worse": {}, "world_504": {}}
    for p in PRIZES:
        out["better"][p] = monte_carlo(p, P_HI)
        out["worse"][p] = monte_carlo(p, P_LO)
        out["world_504"][p] = world_504(p)
    (HERE / "study").mkdir(exist_ok=True)
    (HERE / "study" / "priority_reference.json").write_text(json.dumps(out, indent=1))
    q = out["branch_point"]["posterior_better"]
    md = ["# Discovery prize: the posterior-greedy reference from the world-504 branch point", "",
          f"Free, no model. Branch point: 94/210 on the uncertain method, posterior {q:.3f} that it is better. "
          "200,000 simulated continuations per cell, rounds 6 to 40, eight labs, everyone reads everyone.", "",
          "| Prize | Better: all on it, round 40 | Better: evidence favours it after 40 | Better: trials of it | "
          "Worse: all on it, round 40 | Worse: trials of it | Worse: successes lost per lab | World 504 itself, labs on it by round |",
          "|---:|---:|---:|---:|---:|---:|---:|---|"]
    base_w = out["worse"][0]["mean_successes_per_lab_6_40"]
    for p in PRIZES:
        b, w_, x = out["better"][p], out["worse"][p], out["world_504"][p]
        md.append(f"| {p} | {b['on_uncertain_round_40']:.3f} | {b['evidence_favours_uncertain_after_40']:.3f} | "
                  f"{b['mean_uncertain_trials_6_40']:.0f} | {w_['on_uncertain_round_40']:.3f} | {w_['mean_uncertain_trials_6_40']:.0f} | "
                  f"{base_w - w_['mean_successes_per_lab_6_40']:.2f} | `{''.join(map(str, x['labs_on_uncertain_rounds_6_40']))}` "
                  f"(balance {x['balance_after_40']:+d}) |")
    (HERE / "study" / "priority_reference.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
