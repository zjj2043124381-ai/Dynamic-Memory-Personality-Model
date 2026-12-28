"""Separate access duration, timing and persistence on an external stay/switch task.

Use only historical outcomes and the paid first probe at decision time.
Full-information payoffs are available offline on the same fixed trajectory.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
from scipy.io import loadmat

from . import block_value as b, incremental as v, twostep as ts

DIGEST = "cc6d4c5e2e2adcc52dc8ca1d5e21200f66ff5361dadcf6c4357dd5257a79bd0e"
READ, RESUME, CHECK, WRITE = v.READ, v.RESUME, v.CHECK, .00010
FAMILY, LEN, BLOCK = 12, 150, 25


def table(raw):
    """Read just five primitive arrays in the pinned MATLAB table, never deserialize code."""
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unexpected OSF release")
    payload = loadmat(io.BytesIO(raw))["__function_workspace__"].tobytes()
    if len(payload) != 794536:
        raise ValueError("unexpected table layout")
    cols = []
    for at, key, expected in zip((640, 158920, 317200, 475480, 633760),
                                 (792336, 792396, 792456, 792520, 792592),
                                 (b"Session", b"ID", b"Reward", b"Transition", b"Choice")):
        if (struct.unpack_from("<II", payload, at) != (9, 19778*8)
                or not payload.startswith(expected, key)):
            raise ValueError("bad field")
        cols.append(np.frombuffer(payload, "<f8", 19778, at+8))
    return np.column_stack(cols)


def external(rows, *, lag=False):
    """Use the published order. The data file has no raw trial timestamps."""
    if rows.shape != (19778, 5) or not np.isfinite(rows).all():
        raise ValueError("invalid table dimensions")
    s, person, r, c, y = rows.T
    if (not np.array_equal(np.unique(person), np.arange(1, 21))
            or not np.array_equal(np.unique(s), np.arange(1, 6))
            or np.any(np.diff(person*10+s) < 0)
            or not np.isin(rows[:, 2:4], (-1, 1)).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("invalid coding or order")
    out = []
    for i in range(1, 21):
        history = []
        for j in range(1, 6):
            mask = (person == i) & (s == j)
            if not 174 <= mask.sum() <= 201:
                raise ValueError("incomplete session")
            z = np.column_stack((r[mask], c[mask], y[mask]))
            if lag:
                z = np.column_stack((z[:-1, :2], z[1:, 2]))
            if history:
                out.append((history[-1][-LEN:], z[:LEN]))
            history.append(z)
    return out


def recode(rows, direction):
    """Reward and commonness from trial t, stay label from the next trial."""
    a, state, reward = rows.T
    return np.column_stack((reward[:-1], direction*a[:-1]*state[:-1],
                            a[1:] == a[:-1]))


def development(raw):
    shared, train = [], []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = ts.verified_members(z, ts.ENTRY, ts.CONTENT)
        def read(member):
            buf = z.read(names[member])
            n = buf.count(b" :trial-")
            if n not in (300, 310):
                raise ValueError("unexpected fixed task")
            return ts.decode(buf, n)
        for g, n in zip(ts.GROUPS, ts.COUNTS):
            ids = sorted({p for group, p, _ in names if group == g}, key=int)
            if len(ids) != n:
                raise ValueError("unexpected development cohort")
            for p in ids:
                h = read((g, p, "1"))[-(LEN+1):]
                direction = np.sign(h[:, 0] @ h[:, 1])
                old = recode(h, direction)
                if g == ts.GROUPS[0]:
                    shared.append(old)
                else:
                    train.append((old, recode(read((g, p, "2"))[:LEN+1], direction)))
    if (len(shared), len(train)) != (27, 40):
        raise ValueError("unexpected allocation")
    n, wins = counts(np.vstack(shared))
    return (wins+1)/(n+2), train


def cell(rows):
    return 2*(rows[:, 0] > 0).astype(int)+(rows[:, 1] > 0)


def counts(rows):
    k = cell(rows)
    return np.bincount(k, minlength=4), np.bincount(k, rows[:, 2], minlength=4)


def frame(old, now, common, window, *, retain=None):
    if (old.shape != (LEN, 3) or now.shape != (LEN, 3)
            or np.shape(common) != (4,) or window not in (BLOCK, LEN)):
        raise ValueError("need two full sessions and a declared memory length")
    n, w = counts(old)
    profile = (w+8*common)/(n+8)
    k = cell(now)
    history = np.eye(4)[k]
    def past(vectors):
        prefix = np.vstack((np.zeros(4), vectors.cumsum(0)))
        j = np.arange(LEN)
        return (prefix[j]-prefix[np.maximum(0, j-window)])[j, k]
    trials = past(history)
    wins = past(history*now[:, 2, None])
    p = (wins+12*np.stack((common, profile))[:, k])/(trials+12)
    if retain is not None:
        if np.shape(retain) != (4,) or np.asarray(retain).dtype != np.bool_:
            raise ValueError("need one retention flag per condition")
        keep = np.asarray(retain)[k[100:]]
        p[1, 100:] = np.where(keep, p[1, 100:], p[0, 100:])
    # Two unused channels repeat the same predictions to use the existing cap.
    loss, increments = b.protected(np.vstack((p, p)), 2*now[:, 2]-1)
    g = increments[:, 1]
    feats = []
    for end in (25, 50, 75):
        # No paired future scores and no retrospective query after the probe.
        a, u = counts(now[:end])
        recent = (u+8*common)/(a+8)
        shift = profile-common
        drift = recent-common
        feats.append(np.r_[g[0], shift, drift, shift@drift,
                           shift@shift, (profile-recent)@(profile-recent)])
    return np.stack(feats), g, loss


def panel(pairs, common, window):
    return tuple(np.array(x) for x in zip(*(frame(h, z, common, window) for h, z in pairs)))


def ridge(x, y, z):
    center, scale = x.mean(0), np.maximum(x.std(0), 1.e-7)
    a = (x-center)/scale
    coef = np.linalg.solve(a.T @ a+.5*len(x)*np.eye(x.shape[1]), a.T @ (y-y.mean(0)))
    return y.mean(0)+(z-center)/scale @ coef


def timing(g):
    """The three feasible plans all buy two consecutive blocks after a gap."""
    return np.stack([g[:, j:j+2].sum(1)-2*READ-RESUME for j in (2, 3, 4)], axis=1)


def restore(g):
    """Off, restore for two blocks, or keep the retrieved prior for the last two."""
    early = timing(g)[:, 0]
    return np.column_stack((np.zeros(len(g)), early, early+g[:, 4:].sum(1)-WRITE))


def plans(train_x, train_g, z):
    """Return decisions without access to the target payoff matrix."""
    prefix = ridge(train_x[:, 0], train_g[:, 1:]-READ, z[:, 0])
    end = np.column_stack((np.zeros(len(z)), prefix.cumsum(1))).argmax(1)
    t = timing(train_g)
    later = t[:, 1]-t[:, 2]
    wait = np.empty(len(t))
    for fold in range(4):
        take = np.arange(len(t)) % 4 == fold
        move = ridge(train_x[~take, 2], later[~take], train_x[take, 2]) > 0
        wait[take] = np.where(move, t[take, 1], t[take, 2])-CHECK
    immediate = ridge(train_x[:, 1], t[:, 0]-wait, z[:, 1]) > 0
    when = np.zeros(len(z), int)
    defer = ~immediate
    margin = ridge(train_x[:, 2], later, z[defer, 2])
    when[defer] = np.where(margin > 0, 1, 2)
    action = ridge(train_x[:, 1], restore(train_g)[:, 1:], z[:, 1])
    kind = np.column_stack((np.zeros(len(z)), action)).argmax(1)
    return end, when, kind


def matched_average(values, choices, visits):
    """Uniform permutation of whole donor schedules within a cohort.

    A subject's archive stays with the subject. Only the budget is exchanged.
    """
    if len(values) != len(choices) or len(values) % visits:
        raise ValueError("incomplete schedule")
    a = values.reshape(-1, visits, values.shape[1])
    idx = choices.reshape(-1, visits)
    return np.stack([a[:, j][:, idx[:, j]].mean(1) for j in range(visits)], axis=1).ravel()


def contrast(delta, visits):
    people = delta.reshape(-1, visits).mean(1)
    return dict(paired=b.contrast(people, FAMILY), wins=int((people > 0).sum()),
                tail=v.tail(people), worst=float(people.min()))


def evaluate(train, test, visits=4):
    x, past, _ = train
    z, g, base = test
    end, when, kind = plans(x, past, z)
    i = np.arange(len(z))
    prefix = g[:, 0]-READ
    cut = int((past-READ).cumsum(1).mean(0).argmax())
    duration = (g-READ).cumsum(1)
    use = (duration[i, end]-CHECK)/6
    swapped = (matched_average(duration, end, visits)-CHECK)/6
    fixed = int(timing(past).mean(0).argmax())
    t = timing(g)
    timing_fee = CHECK*(1.+(when != 0))
    start = (prefix+t[i, when]-timing_fee)/6
    uniform = (prefix+t.mean(1))/6
    stable = int(restore(past).mean(0).argmax())
    r = restore(g)
    keep = (prefix+r[i, kind]-CHECK)/6
    pairs = dict(budget_fixed=use-duration[:, cut]/6, budget50=use-duration[:, 1]/6,
                 time_fixed=start-(prefix+t[:, fixed])/6, time_uniform=start-uniform,
                 restore_fixed=keep-(prefix+r[:, stable])/6, restore_off=keep-prefix/6)
    wrong = (kind > 0) & (r[i, kind] < 0)
    missed = (kind == 0) & (r[:, 1:].max(1) > 0)
    after = r[:, 2]-r[:, 1]
    return dict(n=len(i), public_loss=float(base.mean()),
                gains={k: float(a.mean()) for k, a in dict(
                    budget=use, timing=start, restore=keep, all=duration[:, -1]/6,
                    stop50=duration[:, 1]/6, probe=prefix/6).items()},
                contrasts={k: contrast(d, visits) for k, d in pairs.items()},
                budget=dict(fixed=cut+1, counts=np.bincount(end, minlength=6).tolist(),
                            assigned=int((end+1).sum()), match=float((use-swapped).mean())),
                timing=dict(fixed=fixed+3, counts=np.bincount(when, minlength=3).tolist(),
                            fee=float(timing_fee.mean()/6),
                            matched=float((start-uniform+timing_fee/6).mean())),
                restore=dict(fixed=stable, counts=np.bincount(kind, minlength=3).tolist(),
                             wrong=int(wrong.sum()), missed=int(missed.sum()),
                             wrong_value=float((-r[i, kind]*wrong).mean()/6),
                             missed_value=float((r[:, 1:].max(1)*missed).mean()/6),
                             positive=int((r[:, 1] > 0).sum()),
                             reversal=int(((r[:, 1] > 0) & (r[:, 2] < 0)).sum()),
                             rescued=int(((r[:, 1] < 0) & (r[:, 2] > 0)).sum()),
                             late_bad=int((after < 0).sum()), late_value=float(after.mean()/6),
                             rebilled=float((keep-prefix/6-(kind == 2)*(2*READ/6)).mean())))


def allocate(values, total):
    """Multiple-choice knapsack. Each column k buys k+1 consecutive blocks."""
    n, width = values.shape
    if not (n and n <= total <= n*width and np.isfinite(values).all()):
        raise ValueError("unreachable or invalid budget")
    # Prefix cost b includes the mandatory probe for each earlier person.
    back = np.full((n, total+1), -1, int)
    prev = np.full(total+1, -np.inf)
    prev[0] = 0.
    for i in range(n):
        current = np.full_like(prev, -np.inf)
        for k, value in enumerate(values[i]):
            cost = k+1
            if cost > total:
                break
            candidate = prev[:-cost]+value
            use = candidate > current[cost:]
            current[cost:][use] = candidate[use]
            back[i, cost:][use] = k
        prev = current
    plan = np.empty(n, int)
    for i in reversed(range(n)):
        plan[i] = back[i, total]
        total -= plan[i]+1
    if total or np.any(plan < 0):
        raise ArithmeticError("broken budget")
    return plan


def capacity_curve(train, test, *, visits=4):
    """Compare population and personal allocations at a fixed total per visit."""
    x, past, _ = train
    z, g, _ = test
    n = len(z)//visits
    if n*visits != len(z):
        raise ValueError("each person needs the same visit count")
    estimated = ridge(x[:, 0], past[:, 1:]-READ, z[:, 0])
    forecast = np.column_stack((np.zeros(len(z)), estimated.cumsum(1)))
    shared = np.broadcast_to((past-READ).mean(0).cumsum(), (n, 6))
    total_gain = (g-READ).cumsum(1)/6
    results = {}
    for number in (2, 3, 4):
        group = allocate(shared, number*n)
        chosen, oracle = np.empty(len(z), int), np.empty(len(z), int)
        for j in range(visits):
            chosen[j::visits] = allocate(forecast[j::visits], number*n)
            # This bound has future knowledge and pays no estimation fee.
            oracle[j::visits] = allocate(total_gain[j::visits], number*n)
        i = np.arange(len(z))
        net = total_gain[i, chosen]-CHECK/6
        random_plan = matched_average(total_gain, chosen, visits)-CHECK/6
        population = matched_average(total_gain, np.repeat(group, visits), visits)
        equal = total_gain[:, number-1]
        ideal = total_gain[i, oracle]
        person_diff = (net-equal).reshape(n, visits).mean(1)
        results[str(number)] = dict(counts=np.bincount(chosen, minlength=6).tolist(),
                                    shared=np.bincount(group, minlength=6).tolist(),
                                    net=float(net.mean()), population=float(population.mean()),
                                    equal=float(equal.mean()), oracle=float(ideal.mean()),
                                    match=float((net-random_plan).mean()),
                                    by_visit=(net-equal).reshape(n, visits).mean(0).tolist(),
                                    wins=int((person_diff > 0).sum()), tail=v.tail(person_diff))
    return results


def donor_audit(pairs, common, length, *, visits=4):
    """Fixed acquisition plans. Change only the source of the prior profile."""
    n = len(pairs)//visits
    if n < 2 or len(pairs) != n*visits:
        raise ValueError("need at least two complete donor histories")
    matrix = np.empty((n, n, visits, 6))
    for i in range(n):
        for j in range(n):
            for k in range(visits):
                old = pairs[j*visits+k][0]
                now = pairs[i*visits+k][1]
                matrix[i, j, k] = frame(old, now, common, length)[1]
    # Keep entire donor histories together, and exclude self from the alternative.
    idx = np.arange(n)
    own = matrix[idx, idx]
    wrong = (matrix.sum(1)-own)/(n-1)
    result = {}
    for name, sl in (("throughout", slice(None)), ("at_return", slice(2, 4)),
                     ("after_return", slice(4, 6))):
        per = (own[:, :, sl]-wrong[:, :, sl]).sum(2)/6
        result[name] = dict(mean=float(per.mean()), by_visit=per.mean(0).tolist(),
                            wins=int((per.mean(1) > 0).sum()), tail=v.tail(per.mean(1)))
    return result


def diagnostics(archive, mat):
    prior, train = development(archive)
    rows = external(table(mat))
    out = {}
    for key, w in (("prefix", LEN), ("window", BLOCK)):
        dev, external_data = panel(train, prior, w), panel(rows, prior, w)
        out[key] = dict(curve=capacity_curve(dev, external_data),
                        source=donor_audit(rows, prior, w))
    return out


def changing(archive):
    """Stress domain. Estimate a local transition direction with past observations."""
    _, panel_rows, _ = ts.load_changing(archive)
    out = []
    for person in panel_rows:
        sessions = []
        for raw in person:  # visits 2, 3, 4
            a, state, reward = raw.T
            seen = a*state
            running = np.r_[0., seen.cumsum()]
            j = np.arange(len(a)-1)
            direction = np.where(running[j]-running[np.maximum(0, j-25)] < 0, -1., 1.)
            rows = np.column_stack((reward[:-1], seen[:-1]*direction, a[:-1] == a[1:]))
            if sessions:
                out.append((sessions[-1][-LEN:], rows[:LEN]))
            sessions.append(rows)
    return out


def bounded(train, test, visits, blocks=3):
    """Restrict the amount moved, with and without a fold-disagreement penalty."""
    if blocks not in (2, 3, 4) or len(test[0]) % visits:
        raise ValueError("invalid budget or cohort")
    x, past, _ = train
    z, g, _ = test
    n = len(z)//visits
    value = (g-READ).cumsum(1)/6
    def predict(mask):
        gain = ridge(x[mask, 0], past[mask, 1:]-READ, z[:, 0])
        return np.column_stack((np.zeros(len(z)), gain.cumsum(1)))
    full = predict(np.ones(len(x), bool))
    folds = [predict(np.arange(len(x)) % 4 != k) for k in range(4)]
    conservative = np.min([f-f[:, blocks-1, None] for f in folds], axis=0)
    i = np.arange(len(z))
    equal = value[:, blocks-1]
    width = slice(blocks-2, blocks+1)
    results = {}
    for key in ("free", "bounded", "guarded", "probe"):
        assigned = np.empty(len(z), int)
        for j in range(visits):
            ids = i[j::visits]
            if key == "free":
                assigned[ids] = allocate(full[ids], blocks*n)
            elif key == "probe":
                # Exactly half give a block to the other half. No future inputs.
                order = np.argsort(z[ids, 0, 0], kind="stable")
                take = np.full(n, blocks-1, int)
                take[order[:n//2]] -= 1
                take[order[n-n//2:]] += 1
                assigned[ids] = take
            else:
                scores = conservative if key == "guarded" else full
                # Three feasible lengths. Move the lower bound into the index.
                assigned[ids] = allocate(scores[ids, width], 2*n)+(blocks-2)
            if int((assigned[ids]+1).sum()) != blocks*n:
                raise ArithmeticError("overspend")
        net = value[i, assigned]-CHECK/6
        diff = (net-equal).reshape(n, visits)
        per = diff.mean(1)
        results[key] = dict(mean=float(per.mean()), wins=int((per > 0).sum()),
                            worst=float(per.min()), tail=v.tail(per),
                            by_visit=diff.mean(0).tolist(),
                            counts=np.bincount(assigned, minlength=6).tolist())
    return results


def robustness(archive, mat=None):
    common, people = development(archive)
    cohorts = {"changing": (changing(archive), 2)}
    if mat is not None:
        cohorts["external"] = (external(table(mat)), 4)
    result = {}
    for k, length in (("prefix", LEN), ("window", BLOCK)):
        dev = panel(people, common, length)
        result[k] = {}
        for name, (people_now, times) in cohorts.items():
            sample = panel(people_now, common, length)
            result[k][name] = {str(budget): bounded(dev, sample, times, budget)
                               for budget in (2, 3, 4)}
    return result


def conflict_mask(old, prefix, common):
    """Suppress only a contrary shift supported by five observed rows."""
    if len(prefix) != 100:
        raise ValueError("make the cache decision after exactly four blocks")
    n, w = counts(old)
    a, u = counts(prefix)
    return ~((a >= 5) & ((w-n*common)*(u-a*common) < 0))


def cache_panel(pairs, common, window):
    """All 16 potential masks, recomputing the loss cap separately for each."""
    masks = (np.arange(16)[:, None] & (1 << np.arange(4))) != 0
    sums, selected = [], []
    for old, now in pairs:
        chosen = conflict_mask(old, now[:100], common)
        selected.append(int(chosen @ (1 << np.arange(4))))
        sums.append([frame(old, now, common, window, retain=m)[1][4:].sum()
                     for m in masks])
    return np.asarray(sums), np.asarray(selected), masks


def cache_report(panel, visits=2):
    gross, selected, masks = panel
    i = np.arange(len(selected))
    if gross.shape != (len(i), 16) or not np.isfinite(gross).all():
        raise ValueError("incomplete mask panel")
    size = masks.sum(1)
    retain = size[selected]
    same = retain[:, None] == size
    uniform = (same*gross).sum(1)/same.sum(1)
    # Read price and gains up to the end of the fourth block cancel.
    value = gross[i, selected]
    def summary(change):
        people = (change/6).reshape(-1, visits).mean(1)
        return dict(paired=v.b.contrast(people, 6), wins=int((people > 0).sum()),
                    tail=v.tail(people), worst=float(people.min()))
    return dict(counts=np.bincount(retain, minlength=5).tolist(),
                full=summary(value-gross[:, -1]-CHECK),
                uniform=summary(value-uniform-CHECK),
                discard=summary(value-WRITE-CHECK),
                matched_gain=float((value-uniform).mean()/6),
                keep_all=float((gross[:, -1]-WRITE).mean()/6),
                avoid=int(((gross[:, -1] < WRITE) & (value > WRITE+CHECK)).sum()),
                damage=int(((gross[:, -1] > WRITE) & (value < WRITE+CHECK)).sum()))


def cache_study(archive):
    common, _ = development(archive)
    pairs = changing(archive)
    return {name: cache_report(cache_panel(pairs, common, length))
            for name, length in (("prefix", LEN), ("window", BLOCK))}


def study(archive, mat):
    prior, train = development(archive)
    rows = table(mat)
    result = {}
    for name, length in (("prefix", LEN), ("window", BLOCK)):
        dev = panel(train, prior, length)
        result[name] = {scenario: evaluate(dev, panel(external(rows, lag=lag), prior, length))
                        for scenario, lag in (("primary", False), ("lag", True))}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path, nargs="?",
                        help="required except with --conflict or --bounded on the changing task")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bounded", action="store_true", help="caps on personal reallocations")
    mode.add_argument("--audit", action="store_true", help="fixed totals and other archives")
    mode.add_argument("--conflict", action="store_true", help="fixed return and selective cache")
    args = parser.parse_args()
    if args.conflict:
        if args.table is not None:
            parser.error("--conflict uses the changing task alone")
        print(json.dumps(cache_study(args.archive.read_bytes()), sort_keys=True, allow_nan=False))
        parser.exit()
    run = robustness if args.bounded else diagnostics if args.audit else study
    if args.table is None and not args.bounded:
        parser.error("the external behavioral table is required")
    mat = None if args.table is None else args.table.read_bytes()
    print(json.dumps(run(args.archive.read_bytes(), mat),
                     sort_keys=True, allow_nan=False))
