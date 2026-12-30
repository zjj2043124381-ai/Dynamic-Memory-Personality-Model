"""Transfer test on the two-step task of Castro-Rodrigues et al. (2022).

The CLI takes the authors' ZIP, verifies selected file contents and emits
aggregates only. No extraction, networking, per-person reports or cached fits.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from scipy.special import expit
from scipy.stats import t as student

from . import reversal as r, revisit as v

CONTENT = "9946e287ee3183a7575ef238cfe7b71d380eca68666c415bca2dde1cbe58ff4b"
ENTRY = re.compile(r"data/healthy-volunteers_fixed-task_((?:no-)?debrief_(?:LS|NY))/(\d+)_session([1234])_log")
GROUPS = ("debrief_NY", "debrief_LS", "no-debrief_LS")
COUNTS = (27, 17, 23)
TOKENS = {"triggered Up": (0, 1), "triggered Down": (0, -1),
          "triggered Left": (1, 1), "triggered Right": (1, -1),
          "ons_msReward": (2, 1), "ons_msNoRwrd": (2, -1)}
SEED = 282129


def decode(raw, expected=300):
    events, blocks = [], 0
    for line in raw.decode("utf-8-sig").splitlines():
        if not line[:1].isdigit():
            continue
        _, sep, name = line.strip().partition(" :")
        if not sep:
            raise ValueError("unrecognized timestamp")
        blocks += name.startswith("trial-")
        if name in TOKENS:
            k, sign = TOKENS[name]
            if k != len(events) % 3:
                raise ValueError("out-of-order event")
            events.append(sign)
    if len(events) != expected*3 or blocks != expected:
        raise ValueError("unexpected trial count")
    return np.array(events, float).reshape(expected, 3)


def verified_members(z, entry, digest):
    h = hashlib.sha256()
    names = {}
    for path in sorted(z.namelist()):
        name = path.partition("/")[2]
        match = entry.fullmatch(name)
        if not match:
            continue
        key = match.groups()
        if key in names or z.getinfo(path).file_size > 1_000_000:
            raise ValueError("duplicate or excessive member")
        names[key] = path
        h.update(name.encode()+b"\0"+hashlib.sha256(z.read(path)).digest())
    if h.hexdigest() != digest:
        raise ValueError("expected the pinned healthy two-step event logs")
    return names


def load(raw, *, reverse=False):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = verified_members(z, ENTRY, CONTENT)
        train, old, new, arm = [], [], [], []
        for k, (group, count) in enumerate(zip(GROUPS, COUNTS)):
            people = sorted({p for g, p, _ in names if g == group}, key=int)
            if len(people) != count:
                raise ValueError("unexpected cohort")
            for person in people:
                third = decode(z.read(names[group, person, "3"]))
                if (k == 0 and not reverse) or (k != 0 and reverse):
                    train.append(third)
                else:
                    old.append(third)
                    new.append(decode(z.read(names[group, person, "4"])))
                    arm.append(k)
    return tuple(map(np.stack, (train, old, new, arm)))


def before(rows):
    """Past evidence only. Neither the transition map nor its reversals are supplied."""
    if rows.ndim != 2 or rows.shape[1] != 3 or not np.isin(rows, [-1, 1]).all():
        raise ValueError("invalid action, state or outcome")
    a, state, reward = rows.T
    coded = np.column_stack((a, reward, np.ones(len(a))))
    cues, memory = r.features(coded)
    # The up/down layout is fixed. Replace the redundant side column by a
    # constant and append the previous reward directed through the learned map.
    cues[:, 1] = 1.
    mapping = np.cumsum(a*state) / (np.arange(len(rows))+3.)
    directed = np.r_[0., (mapping*state*reward)[:-1]]
    return {m: np.column_stack((cues, directed, memory[m])) for m in v.MODELS}


def forecast(x, y, priors):
    """Solve the same penalized prefix problem for all profile owners together."""
    if len(x) != len(y) or not np.isin(y, [-1, 1]).all():
        raise ValueError("unanswered target")
    beta = priors.copy()
    result = np.empty((len(priors), len(x)))
    identity = np.eye(x.shape[1])
    for t, row in enumerate(x):
        if t:
            past = x[:t]
            target = (y[:t]+1.)/2
            # One person or profile must not decide when another stops fitting.
            active = np.ones(len(priors), dtype=bool)
            for _ in range(60):
                prob = expit(beta @ past.T)
                grad = (prob-target) @ past + 5.*(beta-priors)
                hess = (past.T * (prob*(1.-prob))[:, None, :]) @ past + 5.*identity
                step = np.linalg.solve(hess, grad[..., None])[..., 0]
                active &= np.max(np.abs(step), axis=1) >= 1e-10
                if not active.any():
                    break
                scale = np.maximum(1., np.max(np.abs(step @ past.T), axis=1)/2.)
                beta[active] -= step[active] / scale[active, None]
            else:
                raise ArithmeticError("prefix calibration failed")
        result[:, t] = np.clip(expit(beta @ row), 1e-6, 1.-1e-6)
    return result


def score(p, y):
    return np.where(y > 0, -np.log(p), -np.log1p(-p))


def recover(shared, personal, y):
    """Mean reversion in the probability of trusting a profile, under a loss cap."""
    reserve = -np.log(.75)
    balance = np.full(len(y), reserve)
    weight = np.full(len(y), .5)
    out = np.empty_like(shared)
    for t in range(y.shape[1]):
        p, q = shared[:, t], personal[:, t]
        cap = v.retention_weight(p, q, balance, .5)
        out[:, t] = p + np.minimum(weight, cap)*(q-p)
        a = y[:, t]
        balance += score(p, a) - score(out[:, t], a)
        if balance.min() < -1e-10:
            raise ArithmeticError("unsafe recovery")
        balance = np.maximum(balance, 0.)
        u = weight*np.where(a > 0, q, 1-q)
        z = (1-weight)*np.where(a > 0, p, 1-p)
        weight = (39./40.)*(u/(u+z)) + .5/40.
    return score(out, y)


def interval(vector):
    half = float(student.ppf(.9875, len(vector)-1)*vector.std(ddof=1)/np.sqrt(len(vector)))
    return [float(vector.mean()-half), float(vector.mean()+half)]


def pairing(matrix, groups, draws=9999):
    n = len(groups)
    same = groups[:, None] == groups
    other = same & ~np.eye(n, dtype=bool)
    if (matrix.shape != (n, n) or not other.any(1).all() or
            not np.array_equal(np.isfinite(matrix), same)):
        raise ValueError("need exactly the within-arm pairings")
    own = matrix.diagonal()
    gain = np.where(other, matrix, 0.).sum(1)/other.sum(1)-own
    rng = np.random.Generator(np.random.PCG64(SEED))
    strata = [np.flatnonzero(groups == k) for k in np.unique(groups)]
    hits = 0
    for _ in range(draws):
        order = np.arange(n)
        for ids in strata:
            order[ids] = rng.permutation(ids)
        hits += int(matrix[np.arange(n), order].sum() <= own.sum())
    return dict(mean=float(gain.mean()), interval=interval(gain), improved=int((gain > 0).sum()),
                hits=hits, p=(hits+1)/(draws+1))


def summary(base, losses, groups):
    gains = base-losses-v.COST
    by_person = gains.mean(1)
    return dict(net=float(by_person.mean()), interval=interval(by_person),
                improved=int((by_person > 0).sum()), fee_limit=float(by_person.mean()+v.COST),
                tail=float(np.sort(by_person)[:len(groups)//4].mean()),
                worst=float(by_person.min()), early=float(gains[:, :20].mean()),
                later=float(gains[:, 20:].mean()), worst_prefix=float(gains.cumsum(1).min()),
                arms=[float(by_person[groups == k].mean()) for k in np.unique(groups)])


def phased(shared, personal, y):
    """Same total risk allowance. Hold half back and release it uniformly."""
    if shared.shape != personal.shape or shared.shape != y.shape or y.ndim != 2 or y.shape[1] < 2:
        raise ValueError("need matching fixed-length paths")
    if not np.isin(y, [-1, 1]).all():
        raise ValueError("incomplete response")
    initial = np.log(4./3.)/2.
    balance = np.full(len(y), initial)
    release = initial/(y.shape[1]-1)
    out = np.empty_like(shared, dtype=float)
    for t in range(y.shape[1]):
        if t:
            balance += release
        p, q = shared[:, t], personal[:, t]
        w = v.retention_weight(p, q, balance, .5)
        out[:, t] = p+w*(q-p)
        balance += score(p, y[:, t])-score(out[:, t], y[:, t])
        if balance.min() < -1.e-10:
            raise ArithmeticError("phase overdraft")
        balance = np.maximum(balance, 0.)
    return score(out, y)


def paired_gain(loss0, loss1):
    """Average individual contrasts, including ties and harms."""
    d = (loss0-loss1).mean(1)
    return dict(mean=float(d.mean()), interval=interval(d), improved=int((d > 0).sum()))


def coverage(base, guarded, unrestricted):
    return dict(different=int((np.abs(guarded-base)>1.e-12).sum()),
                restricted=int((np.abs(guarded-unrestricted)>1.e-12).sum()))


def evaluate(train, old, new, groups, *, probe=False):
    if (old.shape != new.shape or old.shape[1:] != (300, 3) or
            train.shape[1:] != (300, 3) or len(old) != len(groups) or
            (set(groups) != {1, 2} and not (probe and set(groups) == {0}))):
        raise ValueError("invalid panel")
    panels = [[before(row) for row in section] for section in (train, old, new)]
    n = len(old)
    out = dict(people=n, forecasts=n*300, charge=v.COST)
    y = new[..., 0]
    tested = {}
    for model in v.MODELS:
        tx, ox, nx = (np.stack([item[model] for item in panel]) for panel in panels)
        shared = r.ridge(tx, train[..., 0], np.zeros(tx.shape[-1]), 3.)
        owners = np.stack([.5*(shared+r.ridge(x, a, shared, 10.))
                           for x, a in zip(ox, old[..., 0])])
        matrix = np.full((n, n), np.nan)
        base, full, half = (np.empty_like(y, dtype=float) for _ in range(3))
        for i in range(n):
            ids = np.flatnonzero(groups == groups[i])
            pred = forecast(nx[i], y[i], np.vstack((owners[ids], shared)))
            b = np.broadcast_to(pred[-1], pred[:-1].shape)
            z, _ = v.guarded_path(b, pred[:-1], np.broadcast_to(y[i], b.shape), .5)
            matrix[i, ids] = z.mean(1)
            self_id = int(np.flatnonzero(ids == i)[0])
            base[i], full[i], half[i] = pred[-1], pred[self_id], z[self_id]
        l0 = score(base, y)
        restored = recover(base, full, y)
        for guarded in (half, restored):
            if np.max((guarded-l0).cumsum(1)) > -np.log(.75)+1e-9:
                raise ArithmeticError("prefix exceeded")
        out[model] = dict(common=float(l0.mean()), matching=pairing(matrix, groups),
                          half=summary(l0, half, groups),
                          persistent=summary(l0, score(full, y), groups),
                          early_only=summary(l0, score(np.where(np.arange(300) < 20, full, base), y), groups),
                          recover=summary(l0, restored, groups))
        if probe:
            drip = phased(base, full, y)
            reserve = np.log(4./3.)*np.linspace(.5, 1., y.shape[1])
            if np.max((drip-l0).cumsum(1)-reserve) > 1.e-9:
                raise ArithmeticError("phased prefix exceeded")
            out[model].update(phased=summary(l0, drip, groups), vs_half=paired_gain(half, drip),
                              half_access=coverage(l0, half, score(full, y)),
                              phased_access=coverage(l0, drip, score(full, y)))
            tested[model] = half
    if probe:
        out["linked_vs"] = {m: paired_gain(tested[m], tested["linked"]) for m in ("Q", "window")}
    return out


SWITCH_CONTENT = "b3497cd804133f2a6fadc37bccf7ded165883cbe6b1efa6d24b7f890c9144d8e"
SWITCH_ENTRY = re.compile(r"data/healthy-volunteers_changing(-task_debrief|_no-debrief)_LS/(\d+)_session([1-4])_log")
SCREEN_PRICE = .0001


def load_changing(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        fixed = verified_members(z, ENTRY, CONTENT)
        ny = sorted({p for g, p, _ in fixed if g == GROUPS[0]}, key=int)
        train = np.stack([decode(z.read(fixed[GROUPS[0], p, "3"])) for p in ny])
        names = verified_members(z, SWITCH_ENTRY, SWITCH_CONTENT)
        panels, groups = [], []
        for k, (label, n) in enumerate((("-task_debrief", 16), ("_no-debrief", 26)), 1):
            ids = sorted({p for g, p, _ in names if g == label}, key=int)
            if len(ids) != n:
                raise ValueError("unexpected changing cohort")
            for p in ids:
                panels.append([decode(z.read(names[label, p, j])) for j in "234"])
                groups.append(k)
    return train, np.array(panels), np.array(groups)


def screen_report(previous, current, groups, draws=9999):
    """Selection uses the completed previous session only. Groups are for evaluation."""
    if (previous.ndim != 1 or previous.shape != current.shape or previous.shape != groups.shape
            or not np.isfinite([previous, current]).all() or len(previous) < 4):
        raise ValueError("incomplete comparison")
    d = previous > 0
    net = d*current-SCREEN_PRICE
    strata = [np.flatnonzero(groups == k) for k in np.unique(groups)]
    rate = np.empty_like(current, dtype=float)
    arms = []
    for ids in strata:
        rate[ids] = d[ids].mean()
        arms.append(dict(n=len(ids), opened=int(d[ids].sum()), net=float(net[ids].mean()),
                         always=float(current[ids].mean())))
    random = rate*current-SCREEN_PRICE
    rng = np.random.Generator(np.random.PCG64(SEED))
    hits = 0
    observed = float((d*current).sum())
    for _ in range(draws):
        shuffled = np.empty_like(d)
        for ids in strata:
            shuffled[ids] = rng.permutation(d[ids])
        hits += int((shuffled*current).sum() >= observed)

    def contrast(delta):
        half = student.ppf(1-.05/6., len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
        return [float(delta.mean()), float(delta.mean()-half), float(delta.mean()+half)]

    def stats(y):
        return dict(net=float(y.mean()), improved=int((y > 0).sum()),
                    tail=float(np.sort(y)[:len(y)//4].mean()), worst=float(y.min()))

    return dict(arms=arms, opened=int(d.sum()), false_open=int((d & (current <= 0)).sum()),
                missed=int((~d & (current > 0)).sum()), screen=stats(net), always=stats(current),
                fixed_fee=stats(net-(~d)*v.COST), random_mean=float(random.mean()),
                price_vs_always=float((d*current-current).mean()),
                vs_shared=contrast(net), vs_always=contrast(net-current),
                vs_random=contrast(net-random), hits=hits, p=(1+hits)/(draws+1))


def transfer_gain(x0, y0, x1, y1, common):
    prior = .5*(common + r.ridge(x0, y0, common, 10.))
    b, q = forecast(x1, y1, np.stack([common, prior]))
    loss, _ = v.guarded_path(b[None], q[None], y1[None], .5)
    return (score(b, y1)-loss[0]).mean()-v.COST


def screen(train, panel, groups):
    if train.shape != (27, 300, 3) or panel.shape != (42, 3, 300, 3) or groups.shape != (42,):
        raise ValueError("wrong cohorts")
    base = [before(row) for row in train]
    data = [[before(row) for row in sessions] for sessions in panel]
    results = dict(people=len(groups), predictions=panel.shape[0]*panel.shape[2],
                   charge=v.COST, screening=SCREEN_PRICE)
    for model in v.MODELS:
        tx = np.stack([values[model] for values in base])
        common = r.ridge(tx, train[..., 0], np.zeros(tx.shape[-1]), 3.)
        gains = np.empty((2, len(panel)))
        for j in range(2):
            for i, sessions in enumerate(data):
                y = panel[i, :, :, 0]
                gains[j, i] = transfer_gain(sessions[j][model], y[j], sessions[j+1][model], y[j+1], common)
        results[model] = screen_report(gains[0], gains[1], groups)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--screen", action="store_true", help="test selective transfer on the changing task")
    options.add_argument("--site", choices=("Lisbon", "NY"), help="add the budget timing test for this target site")
    args = p.parse_args()
    raw = Path(args.archive).read_bytes()
    if args.screen:
        out = screen(*load_changing(raw))
    else:
        out = evaluate(*load(raw, reverse=args.site == "NY"), probe=bool(args.site))
    print(json.dumps(out, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
