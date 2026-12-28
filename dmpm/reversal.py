"""Predict held-out choices in Waltmann et al. (2022), DOI 10.3758/s13428-021-01739-7.

Supply the unmodified public OSF archive. No networking, extraction, identifiers
or raw rows in outputs. This is a new specification, not a recovered old split.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import expit
from scipy.stats import t as student

DIGEST = "879e15c2d3317a558cf2f859af2ef6f8368864a1d975f87af4f338f569f0b769"
SOURCE = "https://osf.io/download/z8tu4/"
WIDTHS = (1, 2, 4, 8, 16, 32)
RATES = ((.125, .125), (.25, .25), (.5, .5), (.5, .125), (.125, .5), (.75, .25))
PRIORS = (.25, .5, 1., 2., 4., 8.)
NAME = re.compile(r"RL_retest_OSF_v3/data/raw_data_files/OPVOL_\d+_(\d+)_d([12])_\d+_WS\.mat")
SPLIT_SEED = 2821228
CUT = 80
GATE = "eager"
GRID = np.array(list(product((.5, 1., 2., 4., 8.), (0., .75, 1.5), (-.5, 0., .5))))
# Each row is [object sign, reward, layout]. Layout is +1 when object 2 is right.
# A zero action means a missed opportunity. Never shift its physical slot.


def validate(rows):
    x = np.asarray(rows)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x):
        raise ValueError("expected a nonempty trial x 3 matrix")
    if not np.isin(x, [-1, 0, 1]).all() or (x[:, 2] == 0).any():
        raise ValueError("invalid choice, outcome or layout")
    if np.any((x[:, 0] == 0) != (x[:, 1] == 0)):
        raise ValueError("a missing choice must have no reward, and vice versa")
    return x.astype(float)


def decode(d):
    a, r, side, flip = (np.asarray(d[key], float) for key in ("A", "R", "a_side", "random_lr"))
    clock = d["T"]
    start, press, feedback = (np.asarray(getattr(clock, k), float)
                              for k in ("trial_onset", "onset_choice", "onset_fb"))
    if any(z.shape != (160,) for z in (a, r, side, flip, start, press, feedback)):
        raise ValueError("bad trial count")
    valid = ~np.isnan(a)
    if not all(np.isfinite(z[valid]).all() and np.isnan(z[~valid]).all()
               for z in (r, side, press, feedback)):
        raise ValueError("inconsistent missingness")
    if not np.isin(flip, (1, 2)).all() or not np.isin(a[valid], (1, 2)).all():
        raise ValueError("invalid layout or object")
    if not np.isin(r[valid], (-1, 1)).all():
        raise ValueError("invalid reward")
    if not np.all(np.where(flip == 2, side, 3-side)[valid] == a[valid]):
        raise ValueError("object / screen side mismatch")
    if (not np.isfinite(start).all() or not (np.diff(start) > 0).all()
            or not (start[valid] <= press[valid]).all()
            or not (press[valid] < feedback[valid]).all()
            or np.any(feedback[:-1] >= start[1:])):
        raise ValueError("trial timing incompatible with immediate feedback")
    return validate(np.column_stack((np.where(valid, 2*a-3, 0),
                                     np.where(valid, r, 0), 2*flip-3)))


def load_panel(path, *, test=False, revisit=False, holdout_history=False):
    """Defaults are unchanged. Explicit revisit pairs the first 24 visitors."""
    if sum(map(bool, (test, revisit, holdout_history))) > 1:
        raise ValueError("choose the holdout or the development revisit")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("not the specified RL_retest_OSF_v3.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        pairs = {}
        for name in archive.namelist():
            match = NAME.fullmatch(name)
            if match:
                pair = tuple(map(int, match.groups()))
                if pair in pairs:
                    raise ValueError("duplicate visit")
                pairs[pair] = name
        ids = sorted({person for person, _ in pairs})
        if len(ids) != 40 or len(pairs) != 80:
            raise ValueError("expected 40 complete visit pairs")
        order = np.random.Generator(np.random.PCG64(SPLIT_SEED)).permutation(ids)
        chosen = order[24:] if (test or holdout_history) else order[:24]
        visit = 2 if (test or revisit) else 1
        return np.stack([decode(loadmat(io.BytesIO(archive.read(pairs[int(i), visit])),
                                        variable_names=["A", "R", "a_side", "random_lr", "T"],
                                        squeeze_me=True, struct_as_record=False))
                         for i in chosen])


@dataclass
class Trace:
    tick: int
    reward: float
    importance: float
    weight: float = 1.
    access: float = 1.
    conflicted: bool = False


def reads(rows, width):
    """Factorial controls share one state. Crossed factors affect only its readout.

    First toggle: remove past conflicting records from short reads forever.
    Second toggle: exclude such records at transfer to the long store.
    A shadow trace can be updated for a counterfactual arm without influencing
    deleted records' predictions in the other arms.
    """
    history = [[], []]
    seen = [0, 0]
    losses = [0, 0]
    # signed mass and total mass for ALL and CLEAN (never conflicted)
    long = np.zeros((2, 2, 2))
    for t, (a, r, _) in enumerate(rows):
        values = []
        for k in (0, 1):
            pool = history[k]
            # Prediction at t sees slots t-width ... t-1, including missing slots.
            w = sum(z.weight*z.access for z in pool)
            s = sum(z.weight*z.access*z.reward for z in pool)
            w0 = sum(z.weight for z in pool if not z.conflicted)
            s0 = sum(z.weight*z.reward for z in pool if not z.conflicted)
            (u, n), (v, m) = long[k]
            values.append([(s+u)/(1+w+n), (s0+u)/(1+w0+n),
                           (s+v)/(1+w+m), (s0+v)/(1+w0+m),
                           sum(z.reward for z in pool)/(1+len(pool)),
                           s/(1+w)])
        yield np.subtract(values[1], values[0])
        for k in (0, 1):
            pool = history[k]
            # Expire after this prediction but before the new feedback arrives.
            if pool and pool[0].tick == t-width:
                z = pool.pop(0)
                amount = .5*z.importance*np.array([z.reward, 1.])
                long[k, 0] += amount
                if not z.conflicted:
                    long[k, 1] += amount
        if not a:
            continue
        k = int(a > 0)
        for z in history[k]:
            sign = r*z.reward
            z.conflicted |= bool(sign < 0)
            z.access = 1. if sign > 0 else .25
            z.weight = min(2., max(.25, z.weight + .5*sign/(1+z.weight)))
        q = 2 if r < 0 and 4*(1+losses[k]) <= 2+seen[k] else 1
        history[k].append(Trace(t, r, q))
        seen[k] += 1
        losses[k] += int(r < 0)


BASIC = ("full", "cut_read", "cut_store", "delete", "window", "no_long")


def linked(rows, *, gate_type=GATE, dynamic=True, archive=True):
    """Bind both cards to one signed evidence axis. Six fixed persistence scales.

    Move displaced mass into a separate decaying store exactly once. Reactivate
    only a bounded fraction whose sign matches the most recent evidence.
    """
    keep = 1 - 1 / np.array(WIDTHS, float)
    fast, mass, slow, size = np.zeros((4, len(keep)))
    last = 0.
    for a, r, _ in rows:
        # Read-only. The archive cannot grow the output just by being long.
        archive_weight = np.where(last*slow > 0, .5/(1+size), 0.)
        yield (fast+archive_weight*slow)/(1+mass+archive_weight*size)
        evidence = a*r
        strength = fast/(1+mass)
        # Do not conflate generic ageing with extra suppression after conflict.
        factors = {"eager": .125 if last == evidence else .5,
                   "confirm": .125 if last == evidence else 1.,
                   "wins": .25 if r > 0 else .90,
                   "losses": .25 if r < 0 else .90,
                   "mild": .5 if last == evidence else .875,
                   "off": 1.}
        gate = keep*np.where(strength*evidence < 0, factors[gate_type], 1.)
        if archive:
            slow = .9375*slow + (1-gate)*fast
            size = .9375*size + (1-gate)*mass
        incoming = 1 + .5*evidence*strength if dynamic else 1.
        fast = gate*fast + incoming*evidence
        mass = gate*mass + incoming*abs(a)
        if a:
            last = evidence


def features(rows):
    rows = validate(rows)
    records = np.stack([np.stack(list(reads(rows, w))) for w in WIDTHS], axis=2)
    stats = {key: records[:, col] for col, key in enumerate(BASIC)}
    q = np.zeros((2, len(RATES)))
    sums = np.zeros(2)
    plays = np.zeros(2)
    up, down = np.array(RATES).T
    qs, counts, cues = [], [], []
    pair, windows = [], []
    both = np.zeros_like(q)
    evidence = rows[:, 0]*rows[:, 1]
    prev = side = signal = run = last_outcome = old_signal = 0.
    for t, (a, r, layout) in enumerate(rows):
        qs.append(q[1]-q[0])
        pair.append(both[1]-both[0])
        windows.append([evidence[max(0, t-w):t].sum() /
                        (1+np.count_nonzero(evidence[max(0, t-w):t])) for w in WIDTHS])
        counts.append(sums[1]/(plays[1]+PRIORS) - sums[0]/(plays[0]+PRIORS))
        # Cues available before choice. No success flag or reaction time.
        cues.append([prev, side*layout, signal, old_signal, prev*min(run, 5)/5,
                     prev*(last_outcome < 0 and old_signal == signal)])
        if a:
            k = int(a > 0)
            err = r-q[k]
            q[k] += np.where(err >= 0, up, down)*err
            # Inferred evidence, never a measured reward for the other card.
            inferred = np.array([-a*r, a*r])[:, None] - both
            both += np.where(inferred >= 0, up, down)*inferred
            plays[k] += 1
            sums[k] += r
            run = run + 1 if a == prev else 1
            prev, side, last_outcome = a, a*layout, r
            old_signal, signal = signal, a*r
    stats.update(Q=np.array(qs), count=np.array(counts),
                 dual=np.array(pair), shared=np.array(windows))
    for key, flags in (("linked", dict(gate_type=GATE)),
                       ("noF", dict(gate_type="off")),
                       ("noD", dict(gate_type=GATE, dynamic=False)),
                       ("noL", dict(gate_type=GATE, archive=False))):
        stats[key] = np.stack(list(linked(rows, **flags)))
    return np.array(cues), stats


def design(panel):
    cues, states = zip(*(features(x) for x in panel))
    return np.stack(cues), {k: np.stack([s[k] for s in states]) for k in states[0]}


def nll(y, logits):
    return np.logaddexp(0., -y*np.clip(logits, -np.log(999999.), np.log(999999.)))


def means(z, choice, start=CUT):
    use = choice[:, start:] != 0
    if not use.any(axis=1).all():
        raise ValueError("empty scoring segment")
    mask = use.reshape(use.shape + (1,)*(z.ndim-2))
    return np.where(mask, z[:, start:], 0.).sum(1)/mask.sum(1)


def grid_choice(signal, cues, choice):
    """270 candidates per family. Select with an equal vote per training person."""
    logits = signal[..., :, None]*GRID[:, 0] + (cues[..., :2] @ GRID[:, 1:].T)[..., None, :]
    risk = means(nll(choice[..., None, None], logits), choice).mean(axis=0)
    return divmod(int(risk.argmin()), len(GRID))


def grid_logits(signal, cues, params):
    col, j = params
    beta, rho, xi = GRID[j]
    return beta*signal[..., col] + rho*cues[..., 0] + xi*cues[..., 1]


def ridge(x, y, prior, penalty):
    """Binary logistic MAP, penalties in summed log loss units."""
    x = x[y != 0]
    y = (y[y != 0]+1)/2
    b = prior.copy()
    for _ in range(60):
        p = expit(x @ b)
        gradient = x.T @ (p-y) + penalty*(b-prior)
        H = x.T @ (x*(p*(1-p))[:, None]) + penalty*np.eye(len(b))
        step = np.linalg.solve(H, gradient)
        if np.max(np.abs(step)) < 1e-9:
            break
        # Damp large steps before reaching the quadratic region.
        b -= step/max(1., np.max(np.abs(x @ step), initial=0.)/2.)
    else:
        raise ArithmeticError("penalized fit did not converge")
    return b


def calibrate(x, y, prior):
    """Fit personal coefficients only on slots 1..80. Lock them for 81..160."""
    return np.array([xi @ ridge(xi[:CUT], yi[:CUT], prior, 5.) for xi, yi in zip(x, y)])


def predictors(train, test):
    """Fit on visit 1. No query to the evaluation suffix during selection."""
    cu, sx = design(train)
    cv, sy = design(test)
    a, b = train[..., 0], test[..., 0]
    pred, fits = {}, {}
    for k in (*BASIC, "Q", "count"):
        fits[k] = grid_choice(sx[k], cu, a)
        pred[k] = grid_logits(sy[k], cv, fits[k])
    # Matched-width factorial: change only one operation with the full model's
    # frozen width and action policy. No selecting widths on the holdout.
    for k in ("cut_read", "cut_store", "delete", "no_long"):
        pred["same_"+k] = grid_logits(sy[k], cv, fits["full"])
    # Both strong rivals get all six scale columns and identical nuisance cues,
    # regularization and personal warm-up. No blending Q into the new mechanism.
    for k in ("Q", "window", "dual", "shared", "full", "delete",
              "linked", "noF", "noD", "noL", "cues"):
        if k == "cues":
            prior = ridge(cu, a, np.zeros(cu.shape[-1]), 3.)
            pred["fit_cues"] = calibrate(cv, b, prior)
            continue
        tx = np.concatenate((cu, sx[k]), axis=-1)
        ex = np.concatenate((cv, sy[k]), axis=-1)
        prior = ridge(tx, a, np.zeros(tx.shape[-1]), 3.)
        pred["fit_"+k] = calibrate(ex, b, prior)
    return pred, fits


def paired(x, family):
    """One paired difference per person; two-sided simultaneous t intervals."""
    n = len(x)
    if n < 2:
        raise ValueError("need at least two people")
    m = x.mean()
    half = student.ppf(1-.025/family, n-1)*x.std(ddof=1)/np.sqrt(n)
    return [float(m), float(m-half), float(m+half), int((x > 0).sum())]


def evaluate(train, test):
    pred, fits = predictors(train, test)
    y = test[:, :, 0]
    losses = {k: means(nll(y, v), y) for k, v in pred.items()}
    brier = {k: means((expit(v)-(y+1)/2)**2, y) for k, v in pred.items()}
    summary = {k: [float(v.mean()), float(brier[k].mean())] for k, v in losses.items()}
    # Positive favors the named intervention. All comparisons share one family.
    effects = {k+" - fit_linked": losses[k]-losses["fit_linked"]
               for k in ("Q", "window", "count", "fit_Q", "fit_window", "fit_delete",
                         "fit_dual", "fit_shared", "fit_noF", "fit_noD", "fit_noL")}
    a, b, c, d = (losses[k] for k in ("full", "same_cut_read", "same_cut_store", "same_delete"))
    effects.update(delete_total=a-d, short_part=((a-b)+(c-d))/2, archive_part=((a-c)+(b-d))/2)
    if not np.allclose(effects["short_part"]+effects["archive_part"], a-d):
        raise AssertionError("decomposition does not close")
    effects.update(retuned_delete=a-losses["delete"], extra_joint_gain=b+c-a-d)
    intervals = {k: paired(v, len(effects)) for k, v in effects.items()}
    # Descriptive robustness only; no use of test labels to change the model.
    mat = np.column_stack(list(effects.values()))
    boots = np.random.Generator(np.random.PCG64(28221)).integers(
        len(test), size=(9999, len(test)))
    radius = np.quantile(abs(mat[boots].mean(1)-mat.mean(0)).max(1), .95, method="higher")
    leave_out = (mat.sum(0)-mat)/(len(test)-1)
    influence = {key: [float(z.min()), float(z.max())]
                 for key, z in zip(effects, leave_out.T)}
    return {"n": len(y), "responses": int(np.count_nonzero(y[:, CUT:])),
            "grid_indices": fits, "nll_brier": summary,
            "gain_low_high_people": intervals, "bootstrap_radius": float(radius),
            "leave_one_out_range": influence}


def development(panel):
    """Out-of-fold development predictions only; do not count folds as people."""
    folds = np.array_split(np.arange(len(panel)), 4)
    rows = []
    for f in folds:
        rows.append(evaluate(np.delete(panel, f, axis=0), panel[f]))
    return {"development_n": len(panel), "responses": sum(r["responses"] for r in rows),
            "mean_nll": {k: float(np.mean([r["nll_brier"][k][0] for r in rows]))
                         for k in rows[0]["nll_brier"]}}


def screen(panel):
    """Descriptive gate selection; only run on visit-1 development subjects."""
    y = panel[:, :, 0]
    cues, _ = design(panel)
    table = {}
    for rule in ("eager", "confirm", "wins", "losses", "mild", "off"):
        z = np.stack([np.stack(list(linked(person, gate_type=rule))) for person in panel])
        x = np.concatenate((cues, z), axis=-1)
        scores = []
        for f in np.array_split(np.arange(len(panel)), 4):
            train = np.ones(len(panel), bool)
            train[f] = False
            prior = ridge(x[train], y[train], np.zeros(x.shape[-1]), 3.)
            scores.extend(means(nll(y[f], calibrate(x[f], y[f], prior)), y[f]))
        table[rule] = float(np.mean(scores))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--test", action="store_true",
                        help="Score the fixed visit-2 group instead of development CV")
    args = parser.parse_args()
    train = load_panel(args.archive)
    result = (evaluate(train, load_panel(args.archive, test=True)) if args.test
              else development(train))
    if not args.test:
        result["development_gate_screen"] = screen(train)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
