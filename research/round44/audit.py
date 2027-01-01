"""Post-score mechanism checks. No changes to the frozen scores or policies."""
from collections import deque
from math import fsum
from statistics import fmean
import sys

import numpy as np

from dmpm.cross_memory import clip, mix, priors, q_update, score
from research.round43.evaluate import EPS
from .cost import load, validate
from .follow import bins

STAGES = ("zero", "early", "middle", "late")


def issue_delay(history, fit):
    """Score already-issued expert forecasts when feedback arrives one tick late."""
    total = q = rolling = 0.
    n = 0
    sums, counts = [0.]*8, [0]*8
    w = deque()
    risks = [.25]*4
    pending = None
    errors = []
    for role, _, part, labels in history:
        prior = fit[part]
        values = total/(n+6), sums[part]/(counts[part]+6), q, rolling/(len(w)+2)
        offers = [clip(prior+v) for v in values]
        if role == 2:
            p = clip(prior+mix(values, "adaptive", risks))
            errors.append(fmean((p-y)**2 for y in labels))
        if pending:
            prev, ps, ys = pending
            for j, v in enumerate(ps):
                risks[j] += (fmean((v-y)**2 for y in ys)-risks[j])/8
            z = fmean(ys)-fit[prev]
            total += z
            n += 1
            sums[prev] += z
            counts[prev] += 1
            q = q_update(q, z)
            if len(w) == 8:
                rolling -= w.popleft()
            rolling += z
            w.append(z)
        pending = (part, offers, labels) if role == 1 else None
    return fmean(errors)


def decompose(h, fit, a, b):
    """All target batches remain in the denominator, including other stages."""
    x, y = [], []
    delta = score(h, a, fit, trace=x)-score(h, b, fit, trace=y)
    row = [0.]*4
    for (t, stage), (i, _, u), (j, _, v) in zip(bins(h), x, y, strict=True):
        if not t == i == j:
            raise ValueError("target mismatch")
        row[STAGES.index(stage)] += (u-v)/len(x)
    if abs(fsum(row)-delta) > EPS:
        raise ValueError("non-additive contributions")
    return row


def attribution(panel, fit, a, b):
    rows = [decompose(h, fit, a, b) for h in panel]
    if len(rows) % 20:
        raise ValueError("need whole five percent")
    # Stable order for ties.
    tail = sorted(rows, key=fsum, reverse=True)[:len(rows)//20]
    return dict(all=[fmean(z) for z in zip(*rows)], worst=[fmean(z) for z in zip(*tail)],
                worse=sum(fsum(z) > EPS for z in rows), better=sum(fsum(z) < -EPS for z in rows))


def explore(panel, fit):
    obs, delayed = [], []
    for h in panel:
        traces = [[], [], []]
        for p, tr in zip(("item", "once", "part_once"), traces):
            score(h, p, fit, trace=tr)
        for (t, stage), (_, mu, _), (_, g, _), (_, l, _) in zip(bins(h), *traces, strict=True):
            obs.append((STAGES.index(stage), g-mu, l-mu, fmean(h[t][3])-mu, 1/len(traces[0])))
        delayed.append((score(h, "adaptive", fit, delay=1), issue_delay(h, fit)))
    stage, g, l, y, w = np.array(obs).T
    for k in range(1, 4):
        mask = stage == k
        x = np.column_stack((g[mask], l[mask]))
        weights = np.sqrt(w[mask])
        print(STAGES[k], np.linalg.lstsq(x*weights[:, None], y[mask]*weights, rcond=None)[0])
    print("delayed release / issue", np.mean(delayed, axis=0),
          "changed", sum(abs(a-b) > EPS for a, b in delayed))


def two_worlds(history, fit):
    """Lower bound for simultaneous protection, using no actual target answers.

    Compare to clock in the all-incorrect world and half in the all-correct
    world. The candidate must make identical offers across the two worlds.
    """
    sealed = [[r, b, part, [0] if r == 2 else y] for r, b, part, y in history]
    c, h = [], []
    score(sealed, "clock", fit, trace=c)
    score(sealed, "half", fit, trace=h)
    return fmean(.25-(u*u+(1-v)**2)/2 for (_, u, _), (_, v, _) in zip(c, h, strict=True))


def prior_exposure(first, panel, fit):
    """Extra sensitivity. Freeze the R44 first-run context set across all accounts."""
    old = {b for h in first for role, b, _, _ in h if role == 1}
    targets = set()
    arms = ("trust", "clock", "half", "equal", "item")
    losses = {a: [] for a in arms}
    batches = answers = 0
    for h in panel:
        selected = set()
        for i, (role, b, _, y) in enumerate(h):
            if role == 2:
                targets.add(b)
                if b not in old:
                    selected.add(i)
                    answers += len(y)
        if selected:
            batches += len(selected)
            for arm in arms:
                tr = []
                score(h, arm, fit, trace=tr)
                losses[arm].append(fmean(err for t, _, err in tr if t in selected))
    means = {k: fmean(v) for k, v in losses.items()} if batches else {}
    affected = {k: sum(a-b > EPS for a, b in zip(v, losses["item"])) for k, v in losses.items()}
    return dict(prior=len(targets & old), novel=len(targets-old), accounts=len(losses["item"]),
                batches=batches, answers=answers, means=means, affected=affected)


def run(first, second):
    validate(first)
    validate(second, True)
    explore(load(first, "test"), priors(load(first, "fit")))
    panel = load(second, "test")
    fit = priors(load(second, "fit"))
    print("prior exposure", prior_exposure(load(first, "fit")+load(first, "test"), panel, fit))
    from dmpm.person_risk import cvar95
    bounds = [two_worlds(h, fit) for h in panel]
    print("two worlds lower bound", cvar95(bounds))
    for a, b in (("trust", "clock"), ("clock", "half"), ("half", "clock"), ("trust", "equal")):
        print(a, b, attribution(panel, fit, a, b))


if __name__ == "__main__":
    run(*sys.argv[1:])
