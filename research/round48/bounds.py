"""Deterministic hindsight lower bounds on the realized R48 support.

Give the policy the answers, even allowing different decisions for repeated
targets. This can only LOWER squared loss. A paired tail above the registered
limit even here rules out the whole stated class on this particular packet.
These are diagnostics, never model scores or prospective confidence bounds.
"""
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.cross_memory import clip
from dmpm.guarded_exit import endpoint
from dmpm.person_risk import cvar95
from dmpm.safe_strength import GATE, MAIN, State, predict
from .cost import LOCK, fit, histories, validate

CLASSES = ("locked", "unmuted", "free_strength", "both_anchors")
LIMIT = .01


def nearest(y, lower, upper):
    if y not in (0, 1) or not 0 <= lower <= upper <= 1:
        raise ValueError("outside binary forecast support")
    return lower if y == 0 else upper


def limits(i, a, u, w, y):
    """The last two sets relax the coefficient constraint or even the anchor."""
    lo, hi = sorted((endpoint(i, a, w, False), endpoint(i, a, w, True)))
    low, high = sorted((endpoint(i, u, w, False), endpoint(i, u, w, True)))
    # Muting can move the entire interval. Its union with unmuted is
    # contained in the unrestricted segment from the prior to U.
    return (nearest(y, lo, hi), nearest(y, low, high),
            nearest(y, min(i, u), max(i, u)))


def lower_bound(history, model):
    state = State()
    path, equal = [], []
    predict(history, "equal", model, trace=equal)
    for targets, context in history:
        if targets:
            batch = []
            for (k, y), alt in zip(targets, equal[len(path)], strict=True):
                i, a, _, shift = state.components(k, model)
                u = clip(model[k]+shift)
                p, q, free = limits(i, a, u, state.w, y)
                hull = nearest(y, min(i, u, alt[0]), max(i, u, alt[0]))
                losses = tuple((v-y)**2 for v in (p, q, free, hull))
                if losses[3] > losses[2]+1e-14 or losses[2] > min(losses[:2])+1e-14:
                    raise ArithmeticError("relaxation increased the loss floor")
                batch.append(losses)
            path.append([fmean(column) for column in zip(*batch)])
        state.update(context, model)
    if not path:
        raise ValueError("no score")
    return [fmean(column) for column in zip(*path)]


def proof(root, budget):
    meta = validate(root)
    if meta != budget["manifest"] or budget["protocol"] != LOCK:
        raise ValueError("panel changed")
    controls = (MAIN, *GATE, "full_signal", "item")
    model = fit(root)
    actual, floor = [], []
    for h in histories(root):
        actual.append([predict(h, p, model) for p in controls])
        floor.append(lower_bound(h, model))
    for arm, col in zip(controls, zip(*actual), strict=True):
        if digest(encode(list(col))) != budget["scores"][arm]:
            raise ValueError("comparator drift")
    x, b = np.asarray(actual).T, np.asarray(floor).T
    if np.any(b[0] > x[0]+1e-12) or np.any(b[1] > x[-2]+1e-12):
        raise ArithmeticError("invalid lower bound")
    output = {}
    for name, values in zip(CLASSES, b):
        tails = {arm: float(cvar95(values-x[controls.index(arm)])) for arm in GATE}
        output[name] = dict(mean_floor=float(values.mean()),
                            unavoidable_above_prior=int(np.sum(values-x[-1] > 1e-14)),
                            paired_cvar95_floor=tails,
                            incompatible=[k for k in GATE if tails[k] > LIMIT+1e-12])
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, limit=LIMIT,
                support=len(actual), hindsight=output)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for name in ("root", "budget", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = encode(proof(args.root, json.loads(args.budget.read_bytes())))+b"\n"
    if args.replay:
        if args.target.read_bytes() != data:
            raise ValueError("bound replay mismatch")
    else:
        with args.target.open("xb") as f:
            f.write(data)
    print(digest(data))
