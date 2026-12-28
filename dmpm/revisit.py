"""Test the incremental predictive value of retaining a person's coefficients.

No state is shared between visits. Day two outcomes are never used to select
the transfer fraction, comparator, cost, temporal split or target population.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.stats import t as student

from . import reversal as r

COST = 0.001
MODELS = ("linked", "Q", "window")
DRAWS = 9999
SEED = 282128


def fit_profiles(x, y):
    """Return a shared model and a half-shrunk model for every past visitor."""
    if x.ndim != 3 or x.shape[:2] != y.shape or not (y != 0).any(axis=1).all():
        raise ValueError("incomplete history")
    common = r.ridge(x, y, np.zeros(x.shape[-1]), 3.)
    own = np.stack([r.ridge(a, b, common, 10.) for a, b in zip(x, y)])
    return common, (common + own) / 2


def replay(x, y, common, profiles, warm=False):
    """Loss by recipient, trial and donor, with common prior in the last column."""
    n = len(x)
    if (x.ndim != 3 or y.shape != x.shape[:2] or profiles.shape != (n, x.shape[-1])
            or common.shape != (x.shape[-1],) or x.shape[1] != 2*r.CUT):
        raise ValueError("dimensions")
    priors = np.vstack((profiles, common))
    logits = []
    for a, b in zip(x, y):
        if warm:
            params = np.stack([r.ridge(a[:r.CUT], b[:r.CUT], prior, 5.) for prior in priors])
            logits.append(a[r.CUT:] @ params.T)
        else:
            logits.append(a[:r.CUT] @ priors.T)
    choices = y[:, r.CUT:] if warm else y[:, :r.CUT]
    return r.nll(choices[..., None], np.stack(logits)), choices != 0


def reduce_trials(loss, mask):
    if loss.shape[:2] != mask.shape or not mask.any(axis=1).all():
        raise ValueError("empty or misaligned segment")
    return np.where(mask[..., None], loss, 0.).sum(axis=1) / mask.sum(1)[:, None]


def contrasts(matrix, cost=COST):
    n = len(matrix)
    if n < 2 or matrix.shape != (n, n+1) or not np.isfinite(matrix).all():
        raise ValueError("recipient x (donors + common) matrix required")
    own = np.diag(matrix)
    other = (matrix[:, :-1].sum(axis=1) - own) / (n-1)
    return matrix[:, -1] - own - cost, other - own


def report(matrix):
    net, paired = contrasts(matrix)
    n = len(net)
    tail = max(1, n//4)
    return dict(shared=float(matrix[:, -1].mean()), own=float(np.diag(matrix).mean()),
                gross=float(net.mean()+COST), net=float(net.mean()), improved=int((net > 0).sum()),
                worst=float(net.min()), bottom_quarter=float(np.sort(net)[:tail].mean()),
                matched=float(paired.mean()))


def diagnostics(matrix, cost=COST):
    net, matched = contrasts(matrix, cost)
    n = len(matrix)
    if n < 4:
        raise ValueError("need at least four visitors")
    width = float(student.ppf(1 - .05/4, n-1)) / np.sqrt(n)

    def interval(values):
        half = width * values.std(ddof=1)
        return [float(values.mean()-half), float(values.mean()+half)]

    rng = np.random.Generator(np.random.PCG64(SEED))
    rows = np.arange(n)
    true = np.diag(matrix).sum()
    hits = sum(matrix[rows, rng.permutation(n)].sum() <= true for _ in range(DRAWS))
    return dict(net_interval=interval(net), matched_interval=interval(matched),
                net_drop_two_min=float(np.sort(net)[:-2].mean()),
                matched_drop_two_min=float(np.sort(matched)[:-2].mean()),
                permutation_hits=int(hits), p=float((1+hits)/(1+DRAWS)))


def evaluate(first, second):
    if first.shape != second.shape or first.shape[1:] != (160, 3) or len(first) < 4:
        raise ValueError("paired 160-slot visits required")
    cues, history = r.design(first)
    now, states = r.design(second)
    y = second[..., 0]
    out = dict(n=len(y), cost=COST, valid=[int(np.count_nonzero(z)) for z in np.split(y, 2, axis=1)])
    for model in MODELS:
        tx = np.concatenate((cues, history[model]), axis=-1)
        ex = np.concatenate((now, states[model]), axis=-1)
        common, own = fit_profiles(tx, first[..., 0])
        masks = dict(all=np.ones_like(common), cues=np.arange(len(common)) < cues.shape[-1],
                     memory=np.arange(len(common)) >= cues.shape[-1])
        for part, keep in masks.items():
            profile = np.where(keep, own, common)
            for warm in (False, True):
                loss, valid = replay(ex, y, common, profile, warm)
                scores = reduce_trials(loss, valid)
                key = model + "_" + part + ("_warm" if warm else "_cold")
                out[key] = report(scores)
                if key == "linked_all_cold":
                    out["primary"] = diagnostics(scores)
                    for i, span in enumerate((slice(0, 40), slice(40, 80))):
                        out["half_"+str(i+1)] = report(reduce_trials(loss[:, span], valid[:, span]))
    return out


# Ordered as no carryover, persistent carryover, 20-slot carryover.
PRIOR = np.array([.75, .125, .125])
SHORT = 20


def mix_losses(losses, mask):
    """Track causal predictions in log space and audit the protection identity.

    The two last dimensions index slots and experts. The common expert's
    initial mass gives a pathwise guarantee even when the others are wrong.
    """
    if losses.shape[-1] != 3 or mask.shape != losses.shape[:-1] or mask.dtype != bool:
        raise ValueError("expected a boolean mask for each prediction")
    if not np.isfinite(losses).all() or np.any(losses < 0):
        raise ValueError("invalid expert loss")
    observed = np.where(mask[..., None], losses, 0.)
    scores = np.log(PRIOR) - np.cumsum(observed, axis=-2)
    # Exclusive prefix: today's outcome must not be used to weight today's vote.
    lagged = np.empty_like(scores)
    lagged[..., 0, :] = np.log(PRIOR)
    lagged[..., 1:, :] = scores[..., :-1, :]
    weights = np.exp(lagged - np.logaddexp.reduce(lagged, axis=-1, keepdims=True))
    mix = -np.logaddexp.reduce(lagged - observed, axis=-1) + np.logaddexp.reduce(lagged, axis=-1)
    mix = np.where(mask, mix, 0.)
    total = np.cumsum(mix, axis=-1)
    if not np.allclose(total, -np.logaddexp.reduce(scores, axis=-1), atol=1e-9, rtol=0.):
        raise ArithmeticError("path probability mismatch")
    if np.any(total - np.cumsum(observed[..., 0], axis=-1) > -np.log(PRIOR[0])+1e-9):
        raise ArithmeticError("exceeded common-expert protection")
    return mix, weights


def online_row(x, y, priors, *, probabilities=False):
    """Refit each donor and the common comparator on the identical past only."""
    out = np.zeros((len(priors), len(y)))
    for t, target in enumerate(y):
        if not target and not probabilities:
            continue
        for j, prior in enumerate(priors):
            beta = r.ridge(x[:t], y[:t], prior, 5.)
            z = x[t] @ beta
            out[j, t] = np.clip(r.expit(z), 1e-6, 1.-1e-6) if probabilities else r.nll(target, z)
    return out


def protected_summary(loss):
    """Rows are recipients. Last column is the no-archive predictor."""
    n, cols, slots = loss.shape
    if cols != n+1 or n < 4 or slots != 160 or not np.isfinite(loss).all() or (loss < 0).any():
        raise ValueError("unexpected loss panel")
    # Clipped probabilities ensure strictly positive loss on every answered trial.
    mask = loss[:, -1] > 0
    counts = mask.sum(axis=1)
    if not counts.all() or not np.array_equal(loss > 0, np.broadcast_to(mask[:, None], loss.shape)):
        raise ValueError("answer masks disagree")
    shared = np.broadcast_to(loss[:, -1:], loss[:, :-1].shape)
    active = loss[:, :-1]
    short = np.where(np.arange(slots) < SHORT, active, shared)
    mixture, weights = mix_losses(np.stack([shared, active, short], axis=-1), shared > 0)
    index = np.arange(n)
    base = loss[:, -1].sum(axis=1) / counts
    overhead = COST * slots / counts
    result = dict(common=float(base.mean()), valid=int(counts.sum()),
                  fee=float(overhead.mean()), bound=float(-np.log(PRIOR[0])+COST*slots))
    for name, scores in (("persistent", active), ("early", short), ("mix", mixture)):
        total = scores.sum(axis=-1)
        gross = base - total[index, index] / counts
        net = gross - overhead
        result[name] = dict(gross=float(gross.mean()), net=float(net.mean()),
                            fee_limit=float(gross.mean() / (slots/counts).mean()),
                            wins=int((net > 0).sum()), worst=float(net.min()),
                            bottom_quarter=float(np.sort(net)[:n//4].mean()),
                            worst_total=float(np.min(net*counts)))
    # Charge ALL archive policies for all slots, including missed choices.
    pairs = np.column_stack([mixture.sum(axis=-1)/counts[:, None] + overhead[:, None], base])
    result["identity"] = diagnostics(pairs, cost=0.)
    result["matched"] = float(contrasts(pairs, cost=0.)[1].mean())
    w = weights[index, index]
    result["personal_weight"] = [float(w[:, t, 1:].sum(1).mean() if t < SHORT
                                       else w[:, t, 1].mean()) for t in (0, 19, 20, 79, 159)]
    return result


def retention_weight(shared, personal, balance, fraction):
    """Largest allowed personal share for either possible binary response.

    No current answer is an input. Reserve a fixed fraction of the remaining
    log-score budget. Equal forecasts use a weight of one by convention.
    """
    if not 0 < fraction <= 1:
        raise ValueError("invalid spending fraction")
    p, q, b = np.broadcast_arrays(shared, personal, balance)
    if not ((p > 0) & (p < 1) & (q > 0) & (q < 1) & np.isfinite(b) & (b >= 0)).all():
        raise ValueError("invalid probability or balance")
    risk = np.maximum((p-q)/p, (q-p)/(1.-p))
    available = -np.expm1(-fraction*b)
    return np.minimum(1., np.divide(available, risk, out=np.ones_like(risk), where=risk > 0))


def guarded_path(shared, personal, y, fraction):
    """Exploratory gate with the same worst-case bound as the mixture."""
    if shared.shape != personal.shape or shared.shape != y.shape or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("misaligned outcomes")
    reserve = -np.log(PRIOR[0])
    balance = np.full(len(y), reserve)
    losses = np.zeros_like(shared, dtype=float)
    weights = np.zeros_like(losses)
    for t in range(y.shape[1]):
        p = shared[:, t]
        w = retention_weight(p, personal[:, t], balance, fraction)
        q = p + w*(personal[:, t]-p)
        weights[:, t] = w
        # Only now use the answer to credit or debit the account.
        target = y[:, t]
        def score(prob):
            return np.where(target > 0, np.log(prob), np.where(target < 0, np.log1p(-prob), 0.))
        losses[:, t] = -score(q)
        balance += score(q) - score(p)
        if np.any(balance < -1e-11):
            raise ArithmeticError("per-person protection failed")
        balance = np.maximum(0., balance)
    return losses, weights


def guarded_summary(prob, y):
    """Scored only after the primary exercise. No retuning on these records."""
    n, slots = y.shape
    counts = np.count_nonzero(y, axis=1)
    if prob.shape != (n, 2, slots) or not counts.all() or n < 4:
        raise ValueError("expected paired nonempty streams")
    personal, shared = prob[:, 0], prob[:, 1]
    base = -np.where(y > 0, np.log(shared), np.where(y < 0, np.log1p(-shared), 0.)).sum(1)
    out = {}
    for key, fraction in (("full_budget", 1.), ("half_budget", .5)):
        losses, w = guarded_path(shared, personal, y, fraction)
        total = base - losses.sum(1) - COST*slots
        net = total/counts
        out[key] = dict(net=float(net.mean()), wins=int((net > 0).sum()),
                        worst_total=float(total.min()), worst=float(net.min()),
                        bottom_quarter=float(np.sort(net)[:n//4].mean()),
                        fee_limit=float(COST+net.mean()/(slots/counts).mean()),
                        share=float(np.mean(w)), full=int((w == 1).sum()))
    return out


def protect(train, previous, current, *, explore=False):
    """Training visitors never appear among the tested profile owners."""
    if (previous.shape != current.shape or current.shape[1:] != (160, 3)
            or train.shape[1:] != (160, 3)):
        raise ValueError("bad visit dimensions")
    output = {}
    panels = (train, previous, current)
    designs = [r.design(panel) for panel in panels]
    for model in MODELS:
        tx, px, cx = [np.concatenate((cues, states[model]), axis=-1) for cues, states in designs]
        shared = r.ridge(tx, train[..., 0], np.zeros(tx.shape[-1]), 3.)
        profiles = [(shared+r.ridge(x, y, shared, 10.))/2 for x, y in zip(px, previous[..., 0])]
        priors = np.vstack([*profiles, shared])
        loss = np.stack([online_row(x, y, priors) for x, y in zip(cx, current[..., 0])])
        output[model] = protected_summary(loss)
        if explore:
            p = np.stack([online_row(x, y, priors[[i, -1]], probabilities=True)
                          for i, (x, y) in enumerate(zip(cx, current[..., 0]))])
            output[model]["explore"] = guarded_summary(p, current[..., 0])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--protect", action="store_true", help="Score protected, online transfer on the complementary group")
    parser.add_argument("--explore", action="store_true", help="Include two post-hoc risk gates with --protect")
    args = parser.parse_args()
    if args.explore and not args.protect:
        parser.error("--explore requires --protect")
    first = r.load_panel(args.archive)
    if args.protect:
        result = protect(first, r.load_panel(args.archive, holdout_history=True),
                         r.load_panel(args.archive, test=True), explore=args.explore)
    else:
        result = evaluate(first, r.load_panel(args.archive, revisit=True))
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
