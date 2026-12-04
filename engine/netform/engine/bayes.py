"""bayes.py: the investigators' Bayesian reference, conditional on authenticated records only.

Because the two possible rates are symmetric about 0.5, the likelihood ratio for a set of U trials
depends only on d = successes - failures:  LR(better : worse) = (p_high / p_low) ** d.
Records of the known method carry no information about the state. This is NOT the posterior for
everything an agent has read: post text can carry further claims (spec section 3.3).
"""
import math


def evidence_balance(records, uncertain_label):
    """d = successes - failures over the distinct U records (rows or record dicts)."""
    d = 0
    for r in records:
        if isinstance(r, dict):
            method, s, n = r["displayed_method"], r["successes"], r["trials"]
        else:
            method, s, n = r[3], r[4], r[5]
        if method == uncertain_label:
            d += 2 * s - n
    return d


def posterior_better(d, delta, prior=0.5):
    log_odds = math.log(prior / (1 - prior)) + d * math.log((0.5 + delta) / (0.5 - delta))
    return 1 / (1 + math.exp(-log_odds))
