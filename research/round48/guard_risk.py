"""Exploratory R48 cell 10. Joint account inference on the reused panel only."""
from math import log, sqrt

import numpy as np

from dmpm.person_risk import paired_risk


MAIN = "guard10"
CONTROLS = ("unordered_fixed", "unordered_static", "switch", "person48", "tuned",
            "step90", "equal", "fixed90", "q", "window", "adaptive")
ARMS = (MAIN,) + CONTROLS
ALPHA = .025
EPS = 1e-14


def analyze(scores, prior, split):
    """Compare aligned losses in A-then-B order. No selection or cost adjustment.

    Use one max-standardized bootstrap over 33 contrasts and, separately,
    paired Hoeffding bounds over all 11 crossing contrasts (three in the primary).
    """
    n = len(prior)
    if set(scores) != set(ARMS) or n < 100 or type(split) is not int or not 0 < split < n:
        raise ValueError("need all arms, at least 100 accounts and both banks")
    ref = np.asarray(prior, dtype=float)
    x = np.asarray([scores[k] for k in ARMS], dtype=float).T
    if (x.shape != (n, len(ARMS)) or ref.shape != (n,) or not np.isfinite(ref).all()
            or (ref < 0).any() or (ref > 1).any()):
        raise ValueError("need matched account losses and bounded prior")
    risk = paired_risk(x, ARMS, seed=48001, draws=2000, alpha=ALPHA)
    crossed = x - ref[:, None] > EPS
    for k, col in zip(ARMS, crossed.T, strict=True):
        risk["policies"][k]["affected"] = int(col.sum())
    sides = {k: dict(n=len(v), mean=dict(zip(ARMS, v.mean(axis=0).tolist(), strict=True)))
             for k, v in (("A", x[:split]), ("B", x[split:]))}
    # For each account the difference in indicators is in [-1, 1].
    radius = sqrt(2 * log(2 * len(CONTROLS) / ALPHA) / n)
    incidence, summary = {}, {}
    active = crossed[:, 0]
    for arm, old in zip(CONTROLS, crossed.T[1:], strict=True):
        new, spared = int((active & ~old).sum()), int((~active & old).sum())
        d = (new - spared) / n
        joint = [max(-1., d-radius), min(1., d+radius)]
        incidence[arm] = dict(new=new, spared=spared, difference=d, joint=joint)
        c = risk["contrasts"][arm]
        a, b, t = (c[k]["bootstrap_simultaneous"]
                   for k in ("mean_harm", "delta_cvar95", "cvar95_harm"))
        gates = dict(direction=all(v["mean"][MAIN] < v["mean"][arm] for v in sides.values()),
                     mean=bool(a and a[1] < 0), marginal=bool(b and b[1] <= .001),
                     paired=bool(t and t[1] <= .01), incidence=joint[1] < 0)
        summary[arm] = dict(**gates, joint=all(gates.values()))
    risk.update(exploratory=True, reused_panel=True, release="BLOCKED", sides=sides,
                incidence=incidence, incidence_alpha=ALPHA, summary=summary)
    return risk


def evaluate(folder, bill):
    """Rebuild the complete cell, then pair only with controls in its own batch."""
    from dmpm import safe_strength
    from dmpm.account_holdout import digest
    from dmpm.activation_cost import encode
    from . import cost, factorial, unordered_cost as meter

    meta = cost.validate(folder)
    fit = cost.fit(folder)
    if ARMS != meter.GUARD_ARMS:
        raise ValueError("account and timed arms differ")
    methods = {k: meter.predictor(k) for k in ARMS}
    columns, prior = {k: [] for k in ARMS}, []
    targets = days = 0
    for history in cost.histories(folder):
        expected, trace = [], []
        reference = factorial.cross(history, fit, trace=expected)["10"]
        candidate = methods[MAIN](history, MAIN, fit, trace=trace)
        reversed_day = [(ts, cs[::-1]) for ts, cs in history]
        rerun = []
        reversed_score = methods[MAIN](reversed_day, MAIN, fit, trace=rerun)
        if (reference != candidate or trace != [row["10"] for row in expected]
                or rerun != trace or reversed_score != candidate):
            raise ValueError("cell 10 or reverse order drift")
        targets += sum(map(len, trace))
        days += len(trace)
        prior.append(safe_strength.predict(history, "item", fit))
        columns[MAIN].append(candidate)
        for arm in CONTROLS:
            columns[arm].append(methods[arm](history, arm, fit))
    hashes = {k: digest(encode(v)) for k, v in columns.items()}
    valid = dict(receipt=meter.RECEIPT, model=digest(encode(fit)), accounts=len(prior),
                 targets=targets, days=days, adapter="common_day_topic_v1",
                 native_receipt=meter.NATIVE_RECEIPT, factorial_receipt=meter.FACTORIAL_RECEIPT,
                 persisted_bytes={k: len(encode(v)) for k, v in columns.items()},
                 scores={k: hashes[k] for k in meter.CONTROLS})
    meter.check(bill, valid, hashes, guard=True)
    if (len(prior) != sum(meta["flow"][k] for k in "AB")
            or digest(encode(prior)) != meter._frozen()["scores"]["item"]
            or cost.validate(folder) != meta):
        raise ValueError("changed account packet")
    risk = analyze(columns, prior, meta["flow"]["A"])
    costs = {a: all(bill[p]["paired_cost_pass"][a] for p in meter.PHASES) for a in CONTROLS}
    risk.update(selected_after_scoring=True, adjusted_for_selection=False, targets=targets,
                days=days, forward_match=True, reverse_match=True, score_hashes=hashes,
                paired_cost_pass=costs,
                combined={a: costs[a] and risk["summary"][a]["joint"] for a in CONTROLS})
    return risk


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from dmpm.activation_cost import encode
    from dmpm.account_holdout import digest

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_suffix(".json")
    bill = json.loads(path.with_name("guard_budget.json").read_bytes())
    data = encode(evaluate(args.folder, bill))+b"\n"
    if args.replay:
        if path.read_bytes() != data:
            raise ValueError("guard replay mismatch")
    else:
        with path.open("xb") as out:
            out.write(data)
    print(digest(data))
