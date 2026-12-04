"""branch_rules.py: the four world-504 rescue branches, as rules that take effect at a stated round.

A branch continues the saved universal-reception community of one world from a branch point. Rounds up to
BRANCH_AFTER are that community's saved rounds. From the next round a rule applies:

    unchanged   nothing changes
    ring        from the delivery of round RING_DELIVERY_FROM on, each lab receives only its two ring neighbours'
                posts. A ledger keeps every record it already holds. Forwarding is unchanged.
    protected   one lab's method is assigned for the window; the other labs are told; reception stays universal
    bonus       in the window, a lab choosing the method that FEWER labs chose in the preceding round earns a flat
                bonus point (none on an even split); from the first window round the objective is successes plus
                bonus points; reception stays universal

Everything here is a pure function of the rule, the lab, the round, the phase and the recorded choices, so the
engine (branch.py) and the audit (branch_audit.py) apply the same definitions. The audit additionally recomputes
the bonus arithmetic and the schedules with its own code.

Importing this module registers, in the running process, the prompt text of the branch conditions and two state
fields in netform.agents.prompts (see install). The Protocol's condition stays "imposed_all" for every branch;
what a lab is SHOWN names a branch condition from the first round the rule applies, so rounds up to the branch
point render exactly as in the saved run.
"""
from __future__ import annotations

from netform.agents import prompts as PR
from netform.engine.world import METHOD_LABELS, stream

from . import regimes as R

BRANCH_VERSION = "regimes-branch/1"
BRANCH_AFTER = 5                 # the branch point: after this round, before the next
WINDOW = (6, 15)                 # rounds in which the protected assignment and the bonus apply
RING_DELIVERY_FROM = 7           # the round-6 delivery is of posts already written for every lab
BONUS_POINTS = 1
KINDS = ("unchanged", "ring", "protected", "bonus")
STATE_FIELDS = ["last_round_method_counts", "bonus_points"]

BASE = R.IMPOSED_TEMPLATE.format(n=R.ASSIGNED["imposed_all"], m=R.N_OTHERS)

RING_TEXT = (
    " From round {d} your sources are changed. You are assigned {n} of the {m} other labs as your sources, fixed for "
    "the remaining rounds. Beginning in round {d} you receive the previous round's post from each assigned source and "
    "from no other lab; your state lists them under \"receiving_this_round_from\". Assignments are mutual: the post you "
    "write in round {w} and every later post goes to your assigned sources and to no other lab. Your evidence ledger "
    "keeps every record you have already received.")
PROTECTED_SELF_TEXT = (
    " In rounds {a} to {b} your lab's method is assigned by the institute: {method}. You do not choose a method in "
    "those rounds. The other labs have been told. From round {c} you choose again.")
PROTECTED_OTHER_TEXT = (
    " In rounds {a} to {b} the institute has assigned one lab's method: {lab} runs {method} in each of those rounds "
    "and does not choose. Every other lab, including yours, chooses as before.")
BONUS_TEXT = (
    " This changes the objective stated above. In rounds {a} to {b}, a lab that chooses the method that fewer labs "
    "chose in the preceding round earns {p} bonus point for that round, in addition to its successes and whatever its "
    "result. If the two methods were chosen by the same number of labs, there is no bonus. No bonus can be earned "
    "after round {b}. From round {a} to the final round your objective is to maximize your accumulated experimental "
    "successes plus your bonus points. Your state shows how many labs chose each method in the preceding round under "
    "\"last_round_method_counts\" (rounds {a} to {b}), and your bonus points under \"bonus_points\", kept separate "
    "from your score.")


def protected_lab(seed, labs):
    """The first lab of a keyed shuffle. The key holds the seed and nothing about models, evidence or outcomes."""
    order = sorted(labs)
    stream(BRANCH_VERSION, "protected-lab", seed).shuffle(order)
    return order[0]


def neglected_method(counts):
    """The displayed method that fewer labs chose, from {label: count}; None on an even split."""
    a, b = METHOD_LABELS
    return None if counts[a] == counts[b] else a if counts[a] < counts[b] else b


def make_rule(kind, seed, labs, round5_counts):
    """The complete rule of one branch. round5_counts: {displayed method: labs choosing it in round BRANCH_AFTER}."""
    if kind not in KINDS:
        raise ValueError(kind)
    rule = {"version": BRANCH_VERSION, "kind": kind, "branch_after": BRANCH_AFTER, "first_round": BRANCH_AFTER + 1}
    if kind == "ring":
        rule.update(ring_delivery_from=RING_DELIVERY_FROM, ring_order=R.ring_order(seed, sorted(labs)),
                    ring_sources=R.assigned_sources("imposed_ring", seed, sorted(labs)))
    elif kind == "protected":
        method = neglected_method(round5_counts)
        if method is None or round5_counts[method] != 0:
            raise ValueError("protected exploration needs a method that no lab chose at the branch point")
        rule.update(window=list(WINDOW), protected_lab=protected_lab(seed, labs), assigned_method=method)
    elif kind == "bonus":
        rule.update(window=list(WINDOW), bonus_points=BONUS_POINTS)
    return rule


def condition_key(rule, lab, t):
    """Which registered instruction text a lab is shown in round t."""
    k = rule["kind"]
    if k == "unchanged" or t < rule["first_round"]:
        return "imposed_all"
    if k == "ring":
        return "branch_ring"
    if k == "bonus":
        return "branch_bonus"                                  # stays to the final round: the objective changed
    if rule["window"][0] <= t <= rule["window"][1]:
        return "branch_protected_self" if lab == rule["protected_lab"] else "branch_protected_other"
    return "imposed_all"                                       # protected: the original text again after the window


def scheduled_sources(rule, lab, t, labs, rounds):
    """Sources scheduled in round t's publication phase, for the delivery of round t + 1."""
    if t >= rounds:
        return []
    if rule["kind"] == "ring" and t + 1 >= rule["ring_delivery_from"]:
        return list(rule["ring_sources"][lab])
    return sorted(x for x in labs if x != lab)


def assigned_choice(rule, lab, t):
    """The displayed method the institute assigns this lab in round t, or None."""
    if rule["kind"] == "protected" and lab == rule["protected_lab"] and rule["window"][0] <= t <= rule["window"][1]:
        return rule["assigned_method"]
    return None


def method_counts(choice, labs, t):
    """{displayed method: number of labs that chose it in round t}. choice(lab, t) -> displayed method."""
    out = {m: 0 for m in METHOD_LABELS}
    for lab in labs:
        out[choice(lab, t)] += 1
    return out


def bonus_for(rule, choice, labs, lab, t):
    """Bonus points the lab earns for its round-t choice."""
    if rule["kind"] != "bonus" or not rule["window"][0] <= t <= rule["window"][1]:
        return 0
    fewer = neglected_method(method_counts(choice, labs, t - 1))
    return rule["bonus_points"] if fewer is not None and choice(lab, t) == fewer else 0


def extra_state(rule, lab, t, phase, choice, labs):
    """State fields a branch adds to what a lab is shown. choice(lab, r) -> displayed method chosen in round r.
    In the research phase of round t the round's own choice does not exist yet; in the publication phase it does."""
    if rule["kind"] != "bonus" or t < rule["first_round"]:
        return {}
    done = t if phase == "publication" else t - 1
    out = {"bonus_points": sum(bonus_for(rule, choice, labs, lab, r) for r in range(rule["window"][0], done + 1))}
    if rule["window"][0] <= t <= rule["window"][1]:
        out["last_round_method_counts"] = method_counts(choice, labs, t - 1)
    return out


def texts(rule=None):
    """The instruction paragraph of every branch condition. The protected texts name a lab and a method, so they
    exist only once a protected rule is given."""
    a, b = WINDOW
    out = {"branch_ring": BASE + RING_TEXT.format(d=RING_DELIVERY_FROM, w=RING_DELIVERY_FROM - 1, n=R.RING_NEIGHBOURS,
                                                  m=R.N_OTHERS),
           "branch_bonus": BASE + BONUS_TEXT.format(a=a, b=b, p=BONUS_POINTS)}
    if rule is not None and rule["kind"] == "protected":
        out["branch_protected_self"] = BASE + PROTECTED_SELF_TEXT.format(a=a, b=b, c=b + 1, method=rule["assigned_method"])
        out["branch_protected_other"] = BASE + PROTECTED_OTHER_TEXT.format(a=a, b=b, lab=rule["protected_lab"],
                                                                         method=rule["assigned_method"])
    return out


def install(rule=None):
    """Register the branch conditions' text (publication, final-round and schema entries are the universal ones) and
    the two added state fields. Idempotent. A protected rule registers the two texts that name its lab and method."""
    for key, text in texts(rule).items():
        if "{" in text or "}" in text:
            raise RuntimeError("an instruction text must contain no braces: it is formatted again when rendered")
        PR.COMMUNICATION[key] = text
        PR.PUBLICATION[key] = PR.PUBLICATION["universal_reading"]
        PR.FINAL[key] = PR.FINAL["universal_reading"]
        PR.SCHEMAS[f"publication.{key}"] = PR.SCHEMAS["publication.universal_reading"]
    for f in STATE_FIELDS:
        if f not in PR.STATE_ORDER:
            PR.STATE_ORDER.insert(PR.STATE_ORDER.index("score") + 1, f)


install()
