"""Separate feedback timing from stimulus order in two public delayed-reward sessions."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import NormalDist
from typing import NamedTuple

import numpy as np


DIGEST = "1011fd859b021641df65f143e7ef4c1dc7129e6c4eb5ca5304c529123f2f947f"
STYLES = ("conjoint", "disjoint")
PRIMARY = {
    "separate_channels": ("disjoint", "sum2", "split2"),
    "timing_separated": ("disjoint", "split1", "split2"),
    "timing_summed": ("disjoint", "sum1", "sum2"),
    "timing_joint": ("conjoint", "sum1", "sum2"),
}
RATE = .25
CUT = 224


class Feedback(NamedTuple):
    """One known source. Separate the action, the reveal and availability to the predictor."""
    action: int
    reveal: int
    available: int
    option: int
    value: float


def replay(records, cutoff, *, order, rate=.4):
    """Plain per-option updates with no cross-option coupling and no calendar decay."""
    if order not in ("action", "reveal") or not 0 < rate <= 1:
        raise ValueError("invalid clock or learning rate")
    ready = []
    for event in records:
        if not event.action <= event.reveal <= event.available:
            raise ValueError("inconsistent feedback clocks")
        if event.available < cutoff:
            ready.append(event)
    if len({e.action for e in ready}) != len(ready):
        raise ValueError("expected unique action times")
    states = {}
    for e in sorted(ready, key=lambda t: (getattr(t, order), t.action)):
        if not np.isfinite(e.value):
            raise ValueError("expected a finite visible outcome")
        old = states.get(e.option, 0.)
        states[e.option] = old + rate*(e.value-old)
    return states


class Trials(NamedTuple):
    # Two physically offered objects, sorted by the archive rather than by screen position.
    a: np.ndarray
    b: np.ndarray
    choice: np.ndarray  # -1 on timeout, otherwise the chosen object (0..7)
    immediate: np.ndarray
    delayed: np.ndarray  # as displayed on the current trial
    stage: np.ndarray
    walk: np.ndarray


def read_file(data):
    """Reject unverified versions before parsing. Keep no personal metadata."""
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("expected OSF rp56b, df.cleantransform.csv v1")
    return _parse(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def _parse(records):
    owners, sessions = {}, {}
    for r in records:
        if r["Detect.cheat"] != "0":
            continue
        i = owners.setdefault(r["FakeID"], len(owners))
        j = STYLES.index(r["RewardStyle"])
        chosen = r["Chosen"]
        row = (int(r["Trial"]), int(r["Current.Left.Choice"]), int(r["Current.Right.Choice"]),
               -1 if chosen in ("NA", "") else int(chosen),
               int(r["Current.Feedback.Immediate"]), int(r["Current.Feedback.Delay"]),
               int(r["Stage"]), int(r["RandomWalk.Condition"]))
        sessions.setdefault((i, j), []).append(row)
    if len(owners) != 142 or len(sessions) != 284:
        raise ValueError("incomplete session pairs")
    matrix = np.array([[sorted(sessions[i, j]) for j in range(2)] for i in range(len(owners))])
    if matrix.shape != (142, 2, 336, 8):
        raise ValueError("unexpected session length")
    trial, a, b, choice, immediate, delayed, stage, walk = np.moveaxis(matrix, -1, 0)
    if not np.all(trial == np.arange(1, 337)):
        raise ValueError("trial numbers do not form a complete calendar")
    if not (np.all(stage == stage[:, :, :1]) and np.all(walk == walk[:, :, :1])
            and np.all(np.sort(stage[:, :, 0], axis=1) == [1, 2])
            and np.all(np.isin(walk, (1, 2, 3)))):
        raise ValueError("stage or reward path changed within a session")
    if not (np.all((0 <= a) & (a < b) & (b < 8))
            and np.all((choice == a) | (choice == b) | (choice == -1))):
        raise ValueError("invalid choice set")
    if (np.any(delayed[:, :, :2]) or np.any(immediate[(choice < 0) | (choice >= 4)])
            or np.any(delayed[:, :, 2:][choice[:, :, :-2] < 4])):
        raise ValueError("invalid feedback time")
    return Trials(a, b, choice, immediate, delayed, stage[:, :, 0], walk[:, :, 0])


def clock_audit(choice):
    """A delay is fixed for each object. Count overtaking under those design rules."""
    delayed = choice >= 4
    instant = (choice >= 0) & (choice < 4)
    # Count delivered outcomes only. Delays on the final two trials are right censored.
    overtaken = delayed[..., :-2] & instant[..., 1:-1]
    simultaneous = delayed[..., :-2] & instant[..., 2:]
    by_object = 0
    for row in choice.reshape(-1, choice.shape[-1]):
        for arm in range(8):
            delivered = np.flatnonzero(row == arm) + 2*(arm >= 4)
            by_object += int(np.sum(np.diff(delivered) <= 0))
    return dict(out_of_order=int(overtaken.sum()), ties=int(simultaneous.sum()),
                same_object_violations=by_object)


def histories(trials, style, variant, rate=RATE, skip_timeout=False):
    """Predict first, then ingest only feedback from the current display.

    Two value slots per object, one for current credit and one for lagged credit.
    When the display is joint the split is never available to either slot.
    """
    if style not in STYLES or not 0 < rate <= 1:
        raise ValueError("invalid condition or learning rate")
    allowed = ("choice", "sum1", "sum2")
    if style == "disjoint":
        allowed += ("split1", "split2")
    if variant not in allowed:
        raise ValueError("this representation is not visible in the specified condition")
    j = STYLES.index(style)
    a, b, choice = (col[:, j] for col in trials[:3])
    n, steps = choice.shape
    form = np.zeros((n, steps, 2 if variant == "choice" else 4))
    trace = np.zeros((n, 8))
    previous = np.full(n, -1)
    person = np.arange(n)
    if variant != "choice":
        lag = int(variant[-1])
        q = np.zeros((2, n, 8))
        now, later = trials.immediate[:, j], trials.delayed[:, j]
        if variant.startswith("sum"):
            now = later = now+later
    for t in range(steps):
        left, right = a[:, t], b[:, t]
        form[:, t, 0] = (previous == left).astype(float) - (previous == right)
        form[:, t, 1] = trace[person, left] - trace[person, right]
        if variant != "choice":
            form[:, t, 2:] = (q[:, person, left] - q[:, person, right]).T
        previous = choice[:, t]
        valid = previous >= 0
        trace *= .8
        trace[valid, previous[valid]] += .2
        if variant == "choice":
            continue
        for slot, source, stream in ((0, t, now), (1, t-lag, later)):
            if source < 0:
                continue
            selected = choice[:, source]
            rows = selected >= 0
            if skip_timeout:
                rows &= valid
            index = selected[rows]
            old = q[slot, rows, index]
            q[slot, rows, index] = old + rate*(stream[rows, t]/4-old)
    return form


def _loss(x, coeff):
    # Rows carry the sign of the observed choice.
    return np.logaddexp(0., -(x @ coeff))


def _fit(x, w, initial=None):
    """Ridge logistic regression, penalizing all slopes. No object or position intercept."""
    ridge = .001
    b = np.zeros(x.shape[1]) if initial is None else initial.copy()
    eye = ridge*np.eye(len(b))
    weights = w/w.sum()

    def objective(u):
        return weights @ _loss(x, u) + .5*ridge*(u @ u)

    for _ in range(40):
        p = np.exp(-np.logaddexp(0., x @ b))
        g = ridge*b - x.T @ (weights*p)
        if np.max(np.abs(g)) < 1e-10:
            return b
        info = eye + x.T @ ((weights*p*(1-p))[:, None]*x)
        step = np.linalg.solve(info, g)
        ref = objective(b)
        for _ in range(35):
            if objective(b-step) <= ref-1e-4*(g @ step)+1e-15:
                b -= step
                break
            step *= .5
        else:
            raise ValueError("logistic line search failed")
    raise ValueError("logistic fit did not converge")


def _people(x, answer, chosen):
    present = chosen >= 0
    totals = np.sum(present, axis=1)
    if np.any(totals == 0):
        raise ValueError("no recorded choices for a person in a scoring window")
    sign = np.where(chosen == answer, 1., -1.)
    owner = np.nonzero(present)[0]
    return x[present]*sign[present, None], owner, 1./totals[owner]


def _folds(walk, j):
    for path in (1, 2, 3):
        train = np.flatnonzero(np.all(walk != path, axis=1))
        test = np.flatnonzero(walk[:, j] == path)
        if len(train) < 2 or not len(test):
            raise ValueError("each schedule needs training and held-out participants")
        yield path, train, test


def _crossfit(trials, styles, variant, rate, skip_timeout, refit, first=False):
    """Return held-out losses before and after deleting each person from both sessions."""
    cols = [STYLES.index(s) for s in styles]
    design = np.stack([histories(trials, s, variant, rate, skip_timeout) for s in styles], axis=1)
    a, y = trials.a[:, cols], trials.choice[:, cols]
    walk = trials.walk[:, cols]
    n = len(y)
    results = np.full((1+n if refit else 1, n, len(cols)), np.nan)
    active = trials.stage[:, cols] == 1 if first else np.ones(walk.shape, dtype=bool)
    scorable = active & (y[:, :, CUT:] >= 0).any(axis=2)
    for path in (1, 2, 3):
        # Exclude anyone who saw the held-out path, even in the unused session.
        donor = np.all(trials.walk != path, axis=1)
        i, j = np.nonzero(donor[:, None] & active)
        ti, tj = np.nonzero((walk == path) & scorable)
        if len(np.unique(i)) < 2 or not len(ti):
            raise ValueError("insufficient training or test coverage on a reward path")
        x, ids, w = _people(design[i, j, :CUT], a[i, j, :CUT], y[i, j, :CUT])
        h, labels, v = _people(design[ti, tj, CUT:], a[ti, tj, CUT:], y[ti, tj, CUT:])
        owners = i[ids]

        def score(b):
            return np.bincount(labels, weights=v*_loss(h, b), minlength=len(ti))

        coef = _fit(x, w)
        results[:, ti, tj] = score(coef)
        if refit:
            for person in np.unique(i):
                other = _fit(x, w*(owners != person), initial=coef)
                results[1+person, ti, tj] = score(other)
    if not np.array_equal(np.isfinite(results[0]), scorable):
        raise ValueError("incomplete held-out coverage")
    if refit:
        results[1+np.arange(n), np.arange(n)] = np.nan
    return results


def _score_one(trials, style, variant, rate, skip_timeout, refit):
    table = _crossfit(trials, [style], variant, rate, skip_timeout, refit)[..., 0]
    return table[0], np.nanmean(table[1:], axis=1) if refit else None


def _estimates(trials, rate=RATE, skip_timeout=False, refit=False):
    results = {}
    for style in STYLES:
        names = ["choice", "sum1", "sum2"]
        if style == "disjoint":
            names += ["split1", "split2"]
        results[style] = {k: _score_one(trials, style, k, rate, skip_timeout, refit)
                          for k in names}
    return results


def _interval(delta, deleted):
    n = len(deleted)
    se = np.sqrt((n-1)/n*np.sum((deleted-deleted.mean())**2))
    out = {}
    for name, size in (("ci95", 1), ("family95", len(PRIMARY))):
        z = NormalDist().inv_cdf(1-.025/size)
        out[name] = [float(delta-z*se), float(delta+z*se)]
    return dict(se=float(se), **out)


def _summarize(trials, estimates, refit):
    scores = {style: {k: float(np.nanmean(loss)) for k, (loss, _) in row.items()}
              for style, row in estimates.items()}
    gains = {}
    for name, (style, control, model) in PRIMARY.items():
        j = STYLES.index(style)
        c, omit_c = estimates[style][control]
        m, omit_m = estimates[style][model]
        paired = np.isfinite(c) & np.isfinite(m)
        d = (c-m)[paired]
        summary = dict(mean=float(d.mean()), improved=int(np.sum(d > 1e-12)), n=len(d))
        if refit:
            summary.update(_interval(d.mean(), omit_c-omit_m))
            summary["by_path"] = [float(d[trials.walk[paired, j] == k].mean()) for k in (1, 2, 3)]
            summary["first_session"] = float(d[trials.stage[paired, j] == 1].mean())
        gains[name] = summary
    return dict(loss=scores, gain=gains)


def _paired_timing(trials, rate, *, first=False):
    """Exploratory comparison with one shared readout and only the visible total."""
    gains = (_crossfit(trials, STYLES, "sum1", rate, False, True, first)
             - _crossfit(trials, STYLES, "sum2", rate, False, True, first))
    order = trials.stage[:, 1] == 1
    same = trials.walk[:, 0] == trials.walk[:, 1]

    def report(series):
        return dict(mean=float(series[0]), ci95=_interval(series[0], series[1:])["ci95"])

    if first:
        by_display = np.nanmean(gains, axis=1)
        return report(by_display[:, 1]-by_display[:, 0])
    valid = np.isfinite(gains[0]).all(axis=1)
    d = gains[:, :, 1]-gains[:, :, 0]

    def group(mask):
        keep = mask & valid
        if keep.sum() < 2:
            raise ValueError("need two or more pairs for delete-one intervals")
        return np.nanmean(d[:, keep], axis=1)

    disjoint, conjoint = group(order), group(~order)
    return dict(paired=report(group(valid)), disjoint_first=report(disjoint),
                conjoint_first=report(conjoint), equal_order=report((disjoint+conjoint)/2),
                same_path=report(group(same)), different_path=report(group(~same)),
                n=int(valid.sum()), first_disjoint=int((valid & order).sum()),
                shared_path_count=int((valid & same).sum()))


def study(trials):
    """Use the first 224 slots of donors and last 112 of each held-out session."""
    primary = _summarize(trials, _estimates(trials, refit=True), True)
    sensitivity = {label: _summarize(trials, _estimates(trials, r, skip), False)
                   for label, r, skip in (("slow", .08, False), ("fast", .6, False),
                                         ("skip_timeout_feedback", RATE, True))}
    complete = (trials.choice[:, :, CUT:] >= 0).any(axis=2).all(axis=1)
    if not np.all(complete):
        paired = Trials(*(col[complete] for col in trials))
        sensitivity["paired"] = _summarize(paired, _estimates(paired), False)
    n = len(trials.choice)
    timeout = trials.choice < 0
    counts = dict(people=n, lost=int(timeout.sum()), trials_per_session=trials.choice.shape[-1],
                  timeout_with_delayed_reward=int(np.sum(timeout & (trials.delayed != 0))),
                  exposures=clock_audit(trials.choice))
    for j, style in enumerate(STYLES):
        scored = (~timeout[:, j, CUT:]).any(axis=1)
        folds = [[len(a), int(scored[b].sum())] for _, a, b in _folds(trials.walk, j)]
        counts[style] = dict(test_people=int(scored.sum()), test_choices=int((~timeout[:, j, CUT:]).sum()),
                             train_test=folds, first=int(np.sum(trials.stage[scored, j] == 1)))
    interaction = {str(r): _paired_timing(trials, r) for r in (.08, RATE, .6)}
    interaction["first_only"] = _paired_timing(trials, RATE, first=True)
    return dict(counts=counts, primary=primary, sensitivity=sensitivity, interaction=interaction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="original OSF df.cleantransform.csv")
    args = parser.parse_args()
    try:
        result = study(read_file(args.file.read_bytes()))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
