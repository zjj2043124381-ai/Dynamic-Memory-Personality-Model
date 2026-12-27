"""History-dependent forgetting in public two-choice experiments.

All models predict the observed choice before reading its outcome. Data stay
with the user. This does not simulate rewards for choices that were not made.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import bandit, older, replication as rep

WIDTHS = (2, 3, 5, 8, 12)
ALPHA = (.05, .15, .35, .60, .85)
PRIOR = (.25, .5, 1., 2., 4.)
CUBE = tuple("".join(u for u, v in zip("FDL", b) if v) or "window"
             for b in product((False, True), repeat=3))
MODELS = (*CUBE, "Q", "counts", "recent", "erase", "fixed", "Q_asym")
PRIMARY = ("Q", "window", "counts", "recent", "Q_asym", "DL", "FL", "FD",
           "erase", "fixed")


def _options(seq):
    """Pre-choice, per-option statistics. Never read the other option's outcome."""
    n, steps = seq.action.shape
    idx = np.arange(n)
    sums = np.zeros((n, 2))
    visits = np.zeros_like(sums)
    alpha = np.array(ALPHA)
    q = np.zeros((n, 2, len(alpha)))
    asym = np.zeros_like(q)
    # Predefined learning rate pairs for positive and negative prediction errors.
    up = np.array([.15, .35, .60, .35, .85])
    down = np.array([.35, .15, .35, .60, .15])
    for t in range(steps):
        means = sums[:, :, None] / (visits[:, :, None] + np.array(PRIOR))
        yield (q[:, 1] - q[:, 0], asym[:, 1] - asym[:, 0],
               (means[:, 1] - means[:, 0]) / 2)
        use = seq.position[:, t] > 0
        at = idx[use], seq.action[use, t] - 1
        outcome = seq.reward[use, t].astype(float)
        sums[at] += outcome
        visits[at] += 1
        q[at] += alpha * (outcome[:, None] - q[at])
        err = outcome[:, None] - asym[at]
        asym[at] += np.where(err >= 0, up, down) * err


def rewrite(weights, old_choice, signed, action, reward, *, fixed=False):
    """All live records see the same pre-feedback state. No cross-pair access."""
    support = action * reward
    direct = np.where(old_choice == action[:, None], 1., .5)
    eta = .55 * direct * (.5 + .5*(.5 if fixed else weights))
    eta = eta * np.abs(reward[:, None]) * (signed != 0)
    same = np.sign(signed) == np.sign(support[:, None])
    return weights + eta * (same.astype(float) - weights)


def signals(seq, *, confirm=False, widths=WIDTHS):
    """One extra signed feature per model and setting on top of common controls."""
    if len(widths) != len(WIDTHS) or min(widths) < 1:
        raise ValueError("five positive widths required")
    n, steps = seq.action.shape
    out = {k: np.zeros((n, steps, len(WIDTHS))) for k in MODELS if k != "recent"}
    action = 2*seq.action.astype(float) - 3
    signed = action * seq.reward
    # Right-padding only, as constructed in replication.sequences.
    w = np.zeros((n, max(widths)))
    static = np.zeros_like(w)
    for t, (q, asym, counts) in enumerate(_options(seq)):
        out["Q"][:, t], out["Q_asym"][:, t], out["counts"][:, t] = q, asym, counts
        start = max(0, t - max(widths))
        hist = signed[:, start:t]
        size = t - start
        if size:
            # F is a reversible read filter. Even in conflict, the stored
            # weight and sign survive until eviction from the active window.
            directions = np.sign(hist)
            # An outcome of exactly 50 points is neutral. Use the most
            # recent nonzero direction for access, without updating on zero.
            last = size - 1 - np.argmax(directions[:, ::-1] != 0, axis=1)
            recent = directions[np.arange(n), last, None]
            agrees = (directions == recent) | (directions == 0)
            access = np.where(agrees, 1., .25)
            if confirm:
                ok = ((directions[:, -2] == directions[:, -1]) & (directions[:, -1] != 0)
                      if size >= 2 else np.zeros(n, dtype=bool))
                access[~ok] = 1.
            keep = np.logical_and.accumulate(agrees[:, ::-1], axis=1)[:, ::-1]
            long = counts[:, 2]  # prior mass 1, unaffected by F and D
            for j, width in enumerate(widths):
                r = slice(max(0, size - width), size)
                z, gate = hist[:, r], access[:, r]
                def read(weight):
                    return (weight * z).sum(axis=1) / (1 + weight.sum(axis=1))
                for name, weight in (("window", np.ones_like(z)), ("F", gate),
                                     ("D", w[:, r]), ("FD", w[:, r]*gate)):
                    short = read(weight)
                    out[name][:, t, j] = short
                    mix = "L" if name == "window" else name + "L"
                    out[mix][:, t, j] = .5*(short + long)
                for name, weight in (("erase", w[:, r]*keep[:, r]),
                                     ("fixed", static[:, r]*gate)):
                    out[name][:, t, j] = .5*(read(weight) + long)
        # At the final read no future prediction needs an update.
        if t + 1 < steps:
            reward = seq.reward[:, t]
            if confirm and size:
                ok = np.sign(signed[:, t]) == np.sign(hist[:, -1])
                reward = np.where(ok, reward, 0.)
            for weights, fixed in ((w, False), (static, True)):
                updated = rewrite(weights[:, :size], action[:, start:t], hist,
                                  action[:, t], reward, fixed=fixed)
                # Start at one, including for the window control. Drop the oldest
                # entry if full. Narrow widths use exact suffixes (local update).
                k = min(size, weights.shape[1]-1)
                if k:
                    weights[:, :k] = updated[:, -k:]
                weights[:, k] = 1.
    return out


def design(seq, *, widths=WIDTHS):
    base = older._matrix(seq.action, 50+49*seq.reward, (.5,))[:, :, :8]
    values = signals(seq, widths=widths)
    x = np.concatenate([base] + [values[k] for k in MODELS if k != "recent"], axis=-1)
    return x, (seq.action == 2).astype(float)


def choices():
    base = tuple(range(8))
    start = 8
    for name in MODELS:
        if name == "recent":
            yield name, [base]
        else:
            yield name, [base+(start+j,) for j in range(len(WIDTHS))]
            start += len(WIDTHS)



def _fit(x, y):
    scale = np.sqrt(np.mean(x*x, axis=0))
    scale[scale == 0] = 1.
    _, _, beta, g = bandit._solve((x/scale)[None, :, :], y[None, :], intercepts=False)
    if not np.isfinite(g) or g >= 1e-4:
        raise RuntimeError("fit failed gradient check")
    return beta / scale, float(g)


def train(seq, *, matrix=None, folds=None):
    """Person-disjoint width selection on development only. Never refit on test."""
    x, y = design(seq) if matrix is None else matrix
    good = seq.position > 0
    late = seq.position > 12
    if np.unique(seq.owner).size < 5:
        raise ValueError("development needs at least five participants")
    if folds is None:
        folds = seq.owner % 5
    fits, summary = {}, {}
    for name, candidates in choices():
        losses = []
        for cols in candidates:
            xx = x[..., cols]
            folded = np.zeros_like(y)
            for j in range(5):
                held = (folds == j)[:, None]
                if not held.any():
                    continue
                mask = good & ~held
                beta, _ = _fit(xx[mask], y[mask])
                valid = late & held
                folded[valid] = np.logaddexp(0, (1-2*y[valid])*(xx[valid] @ beta))
            losses.append(float(rep.per_person(folded, seq).mean()))
        best = int(np.argmin(losses))
        selected = candidates[best]
        beta, gradient = _fit(x[good][:, selected], y[good])
        fits[name] = (selected, beta)
        summary[name] = dict(index=best, cv=losses, gradient=gradient)
    return fits, summary


def evaluate(seq, fits, *, matrix=None, all_steps=False):
    x, y = design(seq) if matrix is None else matrix
    out = {}
    for k, (cols, beta) in fits.items():
        loss = np.logaddexp(0, (1-2*y)*(x[..., cols] @ beta))
        if all_steps:
            if not (seq.position > 0).all() or not np.array_equal(seq.owner, np.arange(len(y))):
                raise ValueError("all-step scoring requires one complete row per person")
            out[k] = loss.mean(axis=1)
        else:
            out[k] = rep.per_person(loss, seq)
    return out


def _paired_radius(gains, draws, seed):
    if draws < 100 or not gains or any(len(g) == 0 or not np.isfinite(g).all() for g in gains):
        raise ValueError("expected finite paired data and at least 100 draws")
    rng = np.random.default_rng(seed)
    point = np.mean([g.mean(axis=0) for g in gains], axis=0)
    boot = np.zeros((draws, len(gains[0][0])))
    for g in gains:
        for i in range(0, draws, 256):
            stop = min(i+256, draws)
            ids = rng.integers(0, len(g), size=(stop-i, len(g)))
            boot[i:stop] += g[ids].mean(axis=1)/len(gains)
    radius = float(np.quantile(np.max(abs(boot-point), axis=1), .95))
    return point, radius


def contrasts(scores, draws=4999, seed=281):
    """Simultaneous conditional intervals for ten paired contrasts.

    Resample people within each sample and keep each person's comparisons paired.
    The estimand weights datasets equally. No development or study resampling.
    """
    gains = [np.column_stack([s[k]-s["FDL"] for k in PRIMARY]) for s in scores]
    point, radius = _paired_radius(gains, draws, seed)
    rows = {}
    for j, key in enumerate(PRIMARY):
        values = np.concatenate([g[:, j] for g in gains])
        rows[key] = dict(gain=float(point[j]), simultaneous95=[float(point[j]-radius),
                         float(point[j]+radius)], improved=int((values > 0).sum()),
                         tied=int((values == 0).sum()), people=len(values),
                         worst_sample=float(min(g[:, j].mean() for g in gains)),
                         p10=float(np.quantile(values, .1)))
    return rows


def study(samples, draws=4999):
    fits, params = train(samples["L2017a"])
    tables, scores = {}, []
    for name in ("L2017b", "P2017a", "S2021p"):
        seq = samples[name]
        result = evaluate(seq, fits)
        scores.append(result)
        tables[name] = dict(people=len(result["FDL"]), trials=int((seq.position>12).sum()),
                            loss={k: float(v.mean()) for k,v in result.items()})
    pooled = {k: float(np.mean([x[k].mean() for x in scores])) for k in MODELS}
    return dict(source="public partial-feedback choice experiments", development="L2017a",
                settings=params, external=tables, equal_sample_loss=pooled,
                baseline_loss_minus_FDL=contrasts(scores, draws), bootstrap_draws=draws)


def _resample_development(seq, matrix, ids):
    """Keep copies of the same source participant in one validation fold."""
    chunks = [np.flatnonzero(seq.owner == k) for k in ids]
    rows = np.concatenate(chunks)
    owner = np.repeat(np.arange(len(ids)), [len(c) for c in chunks])
    sampled = rep.Sequences(seq.action[rows], seq.reward[rows], seq.position[rows], owner)
    return sampled, tuple(t[rows] for t in matrix), seq.owner[rows] % 5


def refit(samples, draws, seed=282):
    """Resample development and test participants, including five-fold reselection.

    Slower sensitivity analysis. Features for each trajectory are deterministic.
    L and the other single-factor comparisons are exploratory.
    """
    if draws < 2:
        raise ValueError("need at least two refits")
    rng = np.random.default_rng(seed)
    development = samples["L2017a"]
    n = np.unique(development.owner).size
    matrix = design(development)
    tests = [samples[k] for k in ("L2017b", "P2017a", "S2021p")]
    cached = [design(t) for t in tests]
    fits, _ = train(development, matrix=matrix)
    keys = (*PRIMARY, "L", "F", "D")

    def gain(frozen, resample):
        rows = []
        for s, m in zip(tests, cached):
            loss = evaluate(s, frozen, matrix=m)
            size = len(loss["FDL"])
            ix = rng.integers(size, size=size) if resample else slice(None)
            rows.append([(loss[k]-loss["FDL"])[ix].mean() for k in keys])
        return np.mean(rows, axis=0)

    base = gain(fits, False)
    selected = {k: [0]*len(v) for k,v in choices()}
    reps = []
    for _ in range(draws):
        ix = rng.integers(n, size=n)
        sample, features, folds = _resample_development(development, matrix, ix)
        if len(np.unique(folds)) < 2:
            raise ValueError("insufficient distinct development folds")
        fitted, params = train(sample, matrix=features, folds=folds)
        for k in selected:
            selected[k][params[k]["index"]] += 1
        reps.append(gain(fitted, True))
    reps = np.asarray(reps)
    m = len(PRIMARY)
    radius = float(np.quantile(np.abs(reps[:, :m]-base[:m]).max(axis=1), .95))
    rows = {}
    for j,k in enumerate(keys):
        rows[k] = dict(gain=float(base[j]), percentile95=np.quantile(
            reps[:, j], [.025, .975]).tolist(), positive=int((reps[:, j]>0).sum()))
        if j < m:
            rows[k]["simultaneous95"] = [float(base[j]-radius), float(base[j]+radius)]
    return dict(draws=draws, seed=seed, selection_counts=selected,
                baseline_loss_minus_FDL=rows)


def _confirmed_matrix(seq, original, *, widths=WIDTHS):
    # Use the original fit design except for this family. Nothing in the
    # persistence check sees the current choice at the current forecast.
    x, y = original
    xx = x.copy()
    alternative = signals(seq, confirm=True, widths=widths)
    for name, cols in choices():
        if name in ("FDL", "DL", "FL", "FD"):
            xx[..., [c[-1] for c in cols]] = alternative[name]
    return xx, y


def _compare_blocks(development, test, draws=4999):
    if draws < 100:
        raise ValueError("at least 100 draws")
    normal = design(development)
    final = design(test)
    fitted, params = train(development, matrix=normal)
    score = evaluate(test, fitted, matrix=final, all_steps=True)
    revised = _confirmed_matrix(development, normal)
    frozen, revised_params = train(development, matrix=revised)
    new = evaluate(test, frozen, matrix=_confirmed_matrix(test, final), all_steps=True)
    for k in ("FDL", "DL", "FL", "FD"):
        score["confirm_"+k] = new[k]
        params["confirm_"+k] = revised_params[k]
    refs = ("Q", "Q_asym", "window", "counts", "recent", "L", "FL", "DL", "FD", "fixed")
    pairs = [(k, "FDL") for k in refs] + [
        (k, "confirm_FDL") for k in ("Q", "Q_asym", "window", "counts", "L", "FDL",
                                     "confirm_FL", "confirm_DL", "confirm_FD")]
    paired = np.column_stack([score[b]-score[c] for b,c in pairs])
    point = paired.mean(axis=0)
    rng = np.random.default_rng(283)
    n = len(test.owner)
    boot = np.zeros((draws, len(pairs)))
    for i in range(0, draws, 128):
        j = min(i+128, draws)
        boot[i:j] = paired[rng.integers(n, size=(j-i, n))].mean(axis=1)
    rad = float(np.quantile(np.max(np.abs(boot-point), axis=1), .95))
    return dict(people=n, trials=test.action.size, selected={k:v["index"] for k,v in params.items()},
                mean_loss={k:float(x.mean()) for k,x in score.items()}, bootstrap_draws=draws,
                paired=[dict(baseline=b, candidate=c, gain=float(point[j]),
                             improved=int((paired[:, j]>0).sum()),
                             simultaneous95=[float(point[j]-rad), float(point[j]+rad)])
                        for j,(b,c) in enumerate(pairs)])


# Follow-up after inspecting the two-slot collapse of the confirmation rule.
WIDE_WINDOW = (3, 4, 5, 8, 12)
SPREAD = (0., .25, .5, 1., 2.)


def _personal_logits(fit, first, y, second, spread):
    """Calibrate on a participant's past only. No second-block labels here."""
    from .response import _personal
    beta, rms = fit
    scale = np.asarray(spread)[None, :, None]/rms
    z = (first @ beta)[:, None, :]
    signal = first[:, None, :, -1]*scale
    theta, _ = _personal(z, y[:, None, :], first[:, None, :, 0], signal)
    return ((second @ beta)[:, None, :] + theta[..., 0, None]
            + theta[..., 1, None]*second[:, None, :, 0]
            + theta[..., 2, None]*scale*second[:, None, :, -1])


def _pool(x, y):
    beta, _ = _fit(x.reshape(-1, x.shape[-1]), y.reshape(-1))
    rms = np.sqrt(np.mean(x[..., -1]**2))
    return beta, float(rms or 1.)


def _on_demand(seq, x, widths):
    """Replace long/short blends only if a previously observed option has left the window."""
    gates = np.zeros((*seq.action.shape, len(widths)), dtype=bool)
    last = np.full((len(x), 2), -1)
    for t in range(seq.action.shape[1]):
        age = t - last
        old = (last >= 0)[:, :, None] & (age[:, :, None] > np.array(widths))
        gates[:, t] = np.any(old, axis=1)
        rows = np.flatnonzero(seq.position[:, t] > 0)
        last[rows, seq.action[rows, t]-1] = t
    out = x.copy()
    cols = {k: [c[-1] for c in cs] for k,cs in choices()}
    for joint, short in (("FDL", "FD"), ("DL", "D"), ("FL", "F"), ("L", "window")):
        out[..., cols[joint]] = np.where(gates, x[..., cols[joint]], x[..., cols[short]])
    return out, gates


def on_demand_transfer(samples, draws=4999):
    """Exploratory transport of the gap rule, using unchanged external cohorts."""
    first = samples["L2017a"]
    matrix = design(first)
    new_x, _ = _on_demand(first, matrix[0], WIDTHS)
    base, _ = train(first, matrix=matrix)
    fits, options = train(first, matrix=(new_x, matrix[1]))
    # Same-width diagnostic: isolate the retrieval rule from grid selection.
    # Both models refit the readout using the same development examples.
    col = dict(choices())["FDL"][WIDTHS.index(3)]
    valid = first.position > 0
    fixed_readouts = [_fit(a[valid][:, col], matrix[1][valid])[0] for a in (matrix[0], new_x)]
    cohort, scores = {}, []
    j = options["FDL"]["index"]
    for name in ("L2017b", "P2017a", "S2021p"):
        seq = samples[name]
        x, y = design(seq)
        altered, gates = _on_demand(seq, x, WIDTHS)
        standard = evaluate(seq, base, matrix=(x, y))
        value = evaluate(seq, fits, matrix=(altered, y))["FDL"]
        check = [evaluate(seq, {"locked": (col, beta)}, matrix=(a,y))["locked"].mean()
                 for beta, a in zip(fixed_readouts, (x,altered))]
        cohort[name] = dict(loss=float(value.mean()), fixed_three_gain=float(check[0]-check[1]),
                            eligible=int((gates[..., j] & (seq.position>12)).sum()))
        scores.append((standard, value))
    refs = ("Q", "Q_asym", "window", "counts", "L", "FD", "FDL")
    diff = [np.column_stack([base[k]-v for k in refs]) for base,v in scores]
    point, radius = _paired_radius(diff, draws, 286)
    return dict(width=WIDTHS[j], external=cohort,
                mean_loss=float(np.mean([v.mean() for _,v in scores])),
                comparisons={k: dict(gain=float(point[i]),
                    simultaneous95=[float(point[i]-radius), float(point[i]+radius)],
                    improved=int(sum((v[:,i]>0).sum() for v in diff)))
                             for i,k in enumerate(refs)})


def _personal_scores(development, test):
    """Outer people never pick shared coefficients, window widths or spreads."""
    if len(development.owner) != len(test.owner) or len(development.owner) < 5:
        raise ValueError("need at least five matched participants")
    for seq in (development, test):
        if (seq.action.shape[1] != 72 or not (seq.position>0).all()
                or not np.array_equal(seq.owner, np.arange(len(seq.action)))):
            raise ValueError("expected two complete 72-step blocks aligned by person")
    train_x, y = design(development, widths=WIDE_WINDOW)
    test_x, target = design(test, widths=WIDE_WINDOW)
    checked = _confirmed_matrix(development, (train_x, y), widths=WIDE_WINDOW)[0]
    future = _confirmed_matrix(test, (test_x, target), widths=WIDE_WINDOW)[0]
    query = _on_demand(development, train_x, WIDE_WINDOW)[0]
    recall, gates = _on_demand(test, test_x, WIDE_WINDOW)
    folds = np.random.default_rng(284).permutation(len(y)) % 5
    scores, selected = {}, {}
    for label, cols in choices():
        if label == "recent":
            continue  # all remaining models have the same 5 by 5 search
        versions = [(label, train_x, test_x)]
        if label in ("FDL", "FD", "FL", "DL"):
            versions.append(("confirm_"+label, checked, future))
        if label in ("FDL", "DL", "FL", "L"):
            versions.append(("gap_"+label, query, recall))
        for name, past, later in versions:
            scores[name] = np.empty(len(y))
            selected[name] = []
            for i in range(5):
                held = folds == i
                old = past[~held]
                y0 = y[~held]
                candidates = []
                for c in cols:
                    first = old[:, :48, c]
                    fit = _pool(first, y0[:, :48])
                    eta = _personal_logits(fit, first, y0[:, :48], old[:, 48:, c], SPREAD)
                    losses = np.logaddexp(0, (1-2*y0[:, None, 48:])*eta)
                    candidates.append(losses.mean(axis=(0, 2)))
                j, k = divmod(int(np.argmin(candidates)), len(SPREAD))
                selected[name].append([j, k])
                c = cols[j]
                fit = _pool(old[..., c], y0)
                pred = _personal_logits(fit, past[held][..., c], y[held],
                                        later[held][..., c], [SPREAD[k]])[:, 0]
                scores[name][held] = np.logaddexp(0, (1-2*target[held])*pred).mean(axis=1)
    return scores, selected, folds, gates


def personalized(development, test, draws=4999):
    if draws < 100:
        raise ValueError("at least 100 draws")
    scores, selected, folds, gates = _personal_scores(development, test)
    refs = ("Q", "Q_asym", "window", "counts", "L")
    pairs = [(k, "FDL") for k in (*refs, "FD", "FL", "DL", "fixed", "erase")]
    pairs += [(k, "confirm_FDL") for k in (*refs, "FDL", "confirm_FD",
                                           "confirm_FL", "confirm_DL")]
    pairs += [(k, "gap_FDL") for k in (*refs, "FDL", "FD", "gap_FL", "gap_DL", "gap_L")]
    data = np.column_stack([scores[k]-scores[c] for k, c in pairs])
    point = data.mean(axis=0)
    rng = np.random.default_rng(285)
    boot = np.zeros((draws, len(point)))
    for i in range(5):
        rows = data[folds==i]
        for start in range(0, draws, 128):
            end = min(start+128, draws)
            ix = rng.integers(len(rows), size=(end-start, len(rows)))
            boot[start:end] += rows[ix].sum(axis=1)/len(data)
    radius = float(np.quantile(np.max(abs(boot-point), axis=1), .95))
    lookups = {name: sum(int(gates[folds==i, :, j].sum()) for i,(j,k) in enumerate(index))
               for name,index in selected.items() if name.startswith("gap_")}
    return dict(people=len(data), trials=test.action.size, settings=selected,
                eligible_lookups=lookups,
                mean_loss={k:float(v.mean()) for k,v in scores.items()},
                conditional_draws=draws,
                paired=[dict(baseline=k, candidate=c, gain=float(point[j]),
                             improved=int((data[:, j]>0).sum()),
                             simultaneous95=[float(point[j]-radius), float(point[j]+radius)])
                        for j,(k,c) in enumerate(pairs)])


def continuous(source, draws=4999, *, personal=False):
    """Wyart v1, train on the first block only. Reset every trace for block two."""
    action, reward = bandit.load_public(source)
    def block(j):
        a, r = action[:, j, :].astype(int), (reward[:, j, :].astype(float)-50)/49
        return rep.Sequences(a, r, np.tile(np.arange(1, a.shape[1]+1), (len(a), 1)),
                             np.arange(len(a)))
    study_blocks = personalized if personal else _compare_blocks
    return study_blocks(block(0), block(1), draws)


C4_SHA256 = "bec300be5fa5cb458b2a7c83e3f3f13b6a2361f6297843bbc9210c5f1e481245"


def _c4_sequences(states, actions, rewards):
    """Six 100-presentation histories per participant. No inference from motor mapping."""
    if any(a.shape != (20, 600) for a in (states, actions, rewards)):
        raise ValueError("C4 dimensions")
    if not np.isin(actions, (1, 2)).all() or not np.isin(rewards, (-1, 1)).all():
        raise ValueError("C4 release has an unexpected code")
    rows = []
    for i, labels in enumerate(states):
        if len(np.unique(labels)) != 6:
            raise ValueError("C4 context count")
        for key in np.unique(labels):
            take = labels == key
            if take.sum() != 100:
                raise ValueError("C4 context length")
            rows.append((actions[i,take], rewards[i,take], np.arange(1,101), i))
    return rep.Sequences(*(np.asarray(col, dtype=int) for col in zip(*rows)))


def _read_c4(raw):
    import hashlib
    import io
    if hashlib.sha256(raw).hexdigest() != C4_SHA256:
        raise ValueError("unexpected C2020d.mat version")
    from scipy.io import loadmat
    keys = ("sta", "cho", "out")
    d = loadmat(io.BytesIO(raw), squeeze_me=True, variable_names=keys)
    return _c4_sequences(*(np.stack(d[k]) for k in keys))


def c4_transfer(development, raw, draws=4999):
    """Freeze all task parameters on L2017a, then test C4 once. No C4 fitting."""
    test = _read_c4(raw)
    x, y = design(development)
    base, _ = train(development, matrix=(x, y))
    gap_fit, options = train(development, matrix=(_on_demand(development, x, WIDTHS)[0], y))
    cols = dict(choices())["FDL"][WIDTHS.index(3)]
    good = development.position > 0
    gaps = _on_demand(development, x, WIDTHS)[0]
    locked = (cols, _fit(gaps[good][:, cols], y[good])[0])
    new_x, target = design(test)
    gap_x, eligible = _on_demand(test, new_x, WIDTHS)
    late = test.position > 50
    def per_person(matrix, fit):
        columns, beta = fit
        loss = np.logaddexp(0, (1-2*target)*(matrix[..., columns] @ beta))
        return np.bincount(test.owner, weights=(loss*late).sum(axis=1)) / 300

    scores = {k:per_person(new_x,v) for k,v in base.items()}
    scores["gap_FDL"] = per_person(gap_x, gap_fit["FDL"])
    scores["gap_three"] = per_person(gap_x, locked)
    refs = ("Q", "Q_asym", "window", "counts", "recent", "L", "FD", "DL", "FL",
            "fixed", "erase", "gap_FDL", "gap_three")
    paired = np.column_stack([scores[k]-scores["FDL"] for k in refs])
    point, radius = _paired_radius([paired], draws, 287)
    return dict(people=len(paired), trials=int(late.sum()), draws=draws,
                eligible=int((eligible[..., options["FDL"]["index"]]&late).sum()),
                loss={k:float(v.mean()) for k,v in scores.items()},
                baseline_loss_minus_FDL={k:dict(gain=float(point[i]),
                    improved=int((paired[:,i]>0).sum()),
                    simultaneous95=[float(point[i]-radius), float(point[i]+radius)])
                    for i,k in enumerate(refs)})


CORE = ("Q", "Q_asym", "window", "counts")
MIX_REFS = (*CORE, "FDL", "core", "uniform", "no_share", "L",
            "mix_L", "mix_FD", "mix_FL", "mix_DL")


def online_pool(loss, valid, share=.05):
    """One row per history, one column per step, last axis over predictors.

    A predictor's loss is -log(p) for the choice actually observed. Score
    against the OLD simplex before redistributing weight. Unobserved choices
    do not advance either the evidence or the forgetting clock.
    """
    loss = np.asarray(loss, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if loss.ndim != 3 or loss.shape[:2] != valid.shape or not loss.shape[2]:
        raise ValueError("expected history, time, predictor dimensions")
    if not 0 <= share <= 1 or not np.isfinite(loss[valid]).all() or (loss[valid] < 0).any():
        raise ValueError("invalid redistribution rate or observed loss")
    n, steps, k = loss.shape
    mass = np.full((n, k), -np.log(k))
    out = np.zeros(valid.shape)
    for t in range(steps):
        ix = valid[:, t]
        joint = mass[ix] - loss[ix, t]
        normalizer = np.logaddexp.reduce(joint, axis=1)
        out[ix, t] = -normalizer
        if share == 1:
            continue
        posterior = joint - normalizer[:, None]
        if share:
            posterior = np.logaddexp(np.log1p(-share)+posterior, np.log(share/k))
        mass[ix] = posterior
    return out


def pool_scores(seq, fits, cutoff, *, matrix=None):
    """Aggregate per participant. Reset mixture weights at each context."""
    x, y = design(seq) if matrix is None else matrix
    keep = seq.position > cutoff
    valid = seq.position > 0
    total = np.bincount(seq.owner, weights=keep.sum(axis=1))
    if cutoff < 0 or not len(total) or (total == 0).any():
        raise ValueError("no eligible choices for a participant or bad cutoff")
    losses = {}
    for key in (*CORE, "L", "FDL", "FD", "FL", "DL"):
        cols, beta = fits[key]
        losses[key] = np.logaddexp(0, (1-2*y)*(x[..., cols] @ beta))

    def ensemble(extra=None, share=.05):
        keys = CORE if extra is None else (*CORE, extra)
        return online_pool(np.stack([losses[k] for k in keys], axis=-1), valid, share)

    losses["core"] = ensemble()
    losses["uniform"] = ensemble("FDL", 1.)
    losses["no_share"] = ensemble("FDL", 0.)
    for k in ("FDL", "L", "FD", "FL", "DL"):
        losses["mix_"+k] = ensemble(k)
    return {key: np.bincount(seq.owner, weights=(val*keep).sum(axis=1))/total
            for key, val in losses.items()}


def pool_report(samples, fits, draws, *, cutoff, seed):
    """Equally weight samples and then compare participants within sample."""
    samples = list(samples)
    scores = [pool_scores(s, fits, cutoff) for s in samples]
    paired = [np.column_stack([s[k]-s["mix_FDL"] for k in MIX_REFS]) for s in scores]
    gain, rad = _paired_radius(paired, draws, seed)
    return dict(people=sum(map(len, paired)), trials=sum(int((s.position > cutoff).sum())
                for s in samples), draws=draws, seed=seed,
                loss={k:float(np.mean([s[k].mean() for s in scores])) for k in scores[0]},
                baseline_minus_pool={k:dict(gain=float(gain[j]),
                    simultaneous95=[float(gain[j]-rad), float(gain[j]+rad)],
                    improved=int(sum((g[:, j]>1e-12).sum() for g in paired)),
                    per_sample=[float(g[:, j].mean()) for g in paired])
                    for j,k in enumerate(MIX_REFS)})


def pool_refit(development, tests, draws, *, cutoff, seed):
    """Repeat participant selection and all fits before rescoring untouched histories.

    A test participant may be drawn more than once. Reuse that person's score
    within the same draw, never the previous draw's fitted parameters.
    """
    if draws < 2 or not tests:
        raise ValueError("need test data and at least two refits")
    n = np.unique(development.owner).size
    matrix = design(development)
    cached = [(s, design(s)) for s in tests]
    rng = np.random.default_rng(seed)

    def contrast(fits, resample):
        archive = []
        for seq, features in cached:
            scores = pool_scores(seq, fits, cutoff, matrix=features)
            diff = np.column_stack([scores[k]-scores["mix_FDL"] for k in MIX_REFS])
            if resample:
                diff = diff[rng.integers(0, len(diff), size=len(diff))]
            archive.append(diff.mean(axis=0))
        return np.mean(archive, axis=0)

    base = contrast(train(development, matrix=matrix)[0], False)
    estimates = []
    for _ in range(draws):
        ids = rng.integers(0, n, size=n)
        seq, features, folds = _resample_development(development, matrix, ids)
        if len(np.unique(folds)) < 2:
            raise ValueError("insufficient distinct development folds")
        fit, _ = train(seq, matrix=features, folds=folds)
        estimates.append(contrast(fit, True))
    estimates = np.asarray(estimates)
    if not np.isfinite(estimates).all():
        raise ValueError("non-finite contrast")
    radius = float(np.quantile(np.max(abs(estimates-base), axis=1), .95))
    return dict(draws=draws, seed=seed, baseline_minus_pool={
        name:dict(gain=float(base[j]), positive=int((estimates[:, j]>1e-12).sum()),
                  simultaneous95=[float(base[j]-radius), float(base[j]+radius)])
        for j,name in enumerate(MIX_REFS)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", help="four partial-feedback MAT files")
    parser.add_argument("--continuous", type=Path, help="Wyart v1 ZIP, separate two-block study")
    parser.add_argument("--bootstrap", type=int, default=4999)
    parser.add_argument("--refit", type=int, default=0,
                        help="optional full participant bootstrap including selection")
    parser.add_argument("--personal", action="store_true", help="nested validation with calibration")
    parser.add_argument("--c4", type=Path, help="C2020d.mat transfer from L2017a only")
    parser.add_argument("--pool", action="store_true",
                        help="exploratory online weighting on three archives or --c4")
    args = parser.parse_args()
    if args.pool:
        if not args.directory or args.continuous is not None or args.personal:
            parser.error("--pool requires a MAT directory, with optional --c4, --refit and --bootstrap")
        def read(name):
            return rep.read_file(name, (args.directory / (name+".mat")).read_bytes())
        dev = read("L2017a")
        if args.c4 is not None:
            tests = [_read_c4(args.c4.read_bytes())]
            cutoff, seed = 50, 289
        else:
            tests = [read(k) for k in ("L2017b", "P2017a", "S2021p")]
            cutoff, seed = 12, 288
        result = pool_report(tests, train(dev)[0], args.bootstrap, cutoff=cutoff, seed=seed)
        if args.refit:
            result["refit"] = pool_refit(dev, tests, args.refit, cutoff=cutoff, seed=seed+2)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.c4 is not None:
        if args.continuous is not None or not args.directory or args.personal or args.refit:
            parser.error("provide only the development directory, --c4 MAT and optional --bootstrap")
        dev = rep.read_file("L2017a", (args.directory / "L2017a.mat").read_bytes())
        result = c4_transfer(dev, args.c4.read_bytes(), args.bootstrap)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.personal and args.continuous is None:
        parser.error("--personal requires --continuous")
    if (args.directory is None) == (args.continuous is None):
        parser.error("provide either a MAT directory or --continuous ZIP")
    if args.continuous is not None:
        if args.refit:
            parser.error("--refit uses the four-sample design")
        with args.continuous.open("rb") as stream:
            print(json.dumps(continuous(stream, args.bootstrap, personal=args.personal), indent=2, allow_nan=False))
        return
    data = {k: rep.read_file(k, (args.directory / (k + ".mat")).read_bytes()) for k in rep.FILES}
    report = study(data, args.bootstrap)
    report["on_demand"] = on_demand_transfer(data, args.bootstrap)
    if args.refit:
        report['refit'] = refit(data, args.refit)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
