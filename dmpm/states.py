"""Prospective prediction of five repeated self-ratings, not personality labels.

This reader targets the openESM 2.0.0 release of Gundogdu et al. (2017).
It accepts the unmodified, CC0 TSV. No identifiers or trajectories are reported.
"""

import csv
import hashlib
import io
from collections import defaultdict
from datetime import datetime
from math import fsum, sqrt
from statistics import fmean, stdev

SOURCE = "https://doi.org/10.5281/zenodo.23333993"
DIGEST = "dc6251c80f08e728791df8bf4de2e8fe70cd63f35c7ed514356a6b66cc612857"
TRAITS = ("extraversion", "agreeableness", "conscientiousness",
          "emotional_stability", "openness")
# Stable ordering gives the longest time priority when scores tie.
SCALES = (None, 14., 7., 3., 1., .25)
VISITS = (None, 42., 21., 9., 3., .75)
_START, _LOCK = 21, 28
_DAY = 86400


def load_public(file):
    """Read bytes once, check the release before parsing and keep only survey data."""
    data = file.read(182871)
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("expected the original openESM 2.0.0 0021_gundogdu_ts.tsv")
    table = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t")
    groups = defaultdict(list)
    for row in table:
        stamp = int(row["timestamp"])
        # Check actual UTC timestamps. The supplied day index restarts per person.
        date = datetime.fromisoformat(row["date"].replace("Z", "+00:00"))
        if date.tzinfo is None or stamp != date.timestamp():
            raise ValueError("inconsistent survey time")
        values = tuple(float(row[key]) for key in TRAITS)
        if not all(1 <= x <= 7 for x in values):
            raise ValueError("invalid state rating")
        groups[row["id"]].append((stamp, values))
    return [sorted(seq) for seq in groups.values()]


def _average(past, now, scale, *, visits=False):
    """Predict from strictly earlier (time in days, value) pairs, latest last."""
    if not past or now <= past[-1][0]:
        raise ValueError("need a nonempty strictly earlier history")
    if scale is None:
        return fmean(x for _, x in past)
    # Use relative ages to avoid underflow. A common idle gap cancels.
    ages = (range(len(past)-1, -1, -1) if visits
            else (past[-1][0] - t for t, _ in past))
    weights = [2. ** (-age / scale) for age in ages]
    return fsum(w * p[1] for w, p in zip(weights, past)) / fsum(weights)


def _window(seq, lo, hi, *, freeze=False):
    """Predict before observing the current value. Buckets use recorded UTC."""
    past = []
    for t, x in seq:
        if t >= hi:
            break
        if t >= lo:
            daily = [_average(past, t, scale) for scale in SCALES]
            counts = [_average(past, t, scale, visits=True) for scale in VISITS]
            # Approximate time of day, not the missing scheduled beep number.
            slot = round(t * _DAY) % _DAY // 14400
            similar = [v for d, v in past if round(d * _DAY) % _DAY // 14400 == slot]
            yield t, x, daily, counts, past[-1][1], fmean(similar) if similar else daily[0]
        if not freeze or t < lo:
            past.append((t, x))


def _tune(seq):
    """No test outcomes, test counts or future availability needed for tuning."""
    if sum(t < _START for t, _ in seq) < 3:
        return None
    validation = list(_window(seq, _START, _LOCK))
    if not validation:
        return None
    return tuple([fmean((row[family][k] - row[1])**2 for row in validation)
                  for k in range(len(SCALES))] for family in (2, 3))


def _pick(risk):
    return min(range(len(risk)), key=risk.__getitem__)


def _pilot(seq):
    """Tune a pilot clock one week earlier, then measure its next-week residuals."""
    if sum(t < 14 for t, _ in seq) < 3:
        return None
    early = list(_window(seq, 14, _START))
    if not early:
        return None
    choice = _pick([fmean((r[1] - r[2][k])**2 for r in early)
                    for k in range(len(SCALES))])
    return _products((x - p[0], p[choice] - p[0])
                     for _, x, p, *_ in _window(seq, _START, _LOCK))


def _products(pairs):
    pairs = list(pairs)
    if not pairs:
        return None
    return fmean(e*d for e, d in pairs), fmean(d*d for _, d in pairs)


def _weight(products):
    """Minimize group MSE over a convex mixture, or fall back to equal history."""
    useful = [p for p in products if p is not None]
    energy = fsum(v for _, v in useful)
    return min(1., max(0., fsum(c for c, _ in useful) / energy)) if energy else 0.


def _score(seq, selected, *, freeze=False):
    k, j, shared, weight = selected
    sums = defaultdict(list)
    by_date = defaultdict(list)
    absolute, residuals = [], []
    for t, x, daily, counts, last, slot in _window(seq, _LOCK, float("inf"), freeze=freeze):
        shift = daily[k] - daily[0]
        residuals.append((x - daily[0], shift))
        pred = dict(mean=daily[0], last=last, time_slot=slot, shared=daily[shared],
                    personal=daily[k], by_visit=counts[j],
                    quarter=daily[0] + .25 * shift, blend=daily[0] + weight * shift)
        for name, value in pred.items():
            sums[name].append((x - value)**2)
        absolute.append(abs(x - daily[0]) - abs(x - daily[k]))
        by_date[int(t)].append(sums["mean"][-1] - sums["personal"][-1])
    return ({name: fmean(s) for name, s in sums.items()}, by_date,
            fmean(absolute), len(absolute), _products(residuals))


def _summary(d):
    n = len(d)
    mean = fmean(d)
    half = 1.96 * stdev(d) / sqrt(n)
    return dict(mean=mean, ci95=[mean-half, mean+half],
                better=sum(x > 1e-12 for x in d), same=sum(abs(x) <= 1e-12 for x in d),
                worse=sum(x < -1e-12 for x in d))


def _locks(series):
    tuned = {i: v for i, seq in enumerate(series) if (v := _tune(seq)) is not None}
    if len(tuned) < 2:
        raise ValueError("need at least two calibration histories")
    pilot = {i: _pilot(series[i]) for i in tuned}
    locked = {}
    for i, (daily, counts) in tuned.items():
        others = [d for k, (d, _) in tuned.items() if k != i]
        shared = _pick([fmean(col) for col in zip(*others)])
        weight = _weight(v for o, v in pilot.items() if o != i)
        locked[i] = _pick(daily), _pick(counts), shared, weight
    return locked


def _evaluate(series):
    locked = _locks(series)
    scored = [i for i in locked if series[i][-1][0] >= _LOCK]
    if len(scored) < 2:
        raise ValueError("need at least two test histories")
    result = dict(calibrated=len(locked), people=len(scored))
    for pos, name in enumerate(("calendar", "visits", "shared")):
        result[name + "_counts"] = [sum(locked[i][pos] == k for i in scored)
                                    for k in range(len(SCALES))]
    weights = [locked[i][3] for i in scored]
    result["blend_weight"] = dict(low=min(weights), mean=fmean(weights), high=max(weights))
    for mode in ("rolling", "frozen"):
        rows, days, mae, counts, products = zip(*(
            _score(series[i], locked[i], freeze=mode == "frozen") for i in scored))
        mse = {name: fmean(r[name] for r in rows) for name in rows[0]}
        differences = {name: _summary([r[name] - r["personal"] for r in rows])
                       for name in mse if name != "personal"}
        dates = sorted({d for row in days for d in row})
        means = [fmean(fmean(row[d]) for row in days if d in row) for d in dates]
        # Only diagnostic. Never feed held-out products back into a forecast.
        cross, energy = (fmean(col) for col in zip(*products))
        result[mode] = dict(
            mean_minus_blend=_summary([r["mean"] - r["blend"] for r in rows]),
            mean_minus_quarter=_summary([r["mean"] - r["quarter"] for r in rows]),
            diagnostic=dict(alignment=cross, movement=energy,
                            hindsight_weight=_weight(products)),
            records=sum(counts), mse=mse, minus_personal=differences,
            mean_minus_personal_mae=_summary(mae),
            date_check=dict(days=len(means), positive=sum(x > 0 for x in means),
                            equal_date_gain=fmean(means), low=min(means), high=max(means)),
        )
    return result


def study(groups):
    """Groups contain ordered (UTC second, five ratings) records, no missing scores."""
    if not groups or any(not person for person in groups):
        raise ValueError("empty series")
    for person in groups:
        if any(t >= u for (t, _), (u, _) in zip(person, person[1:])):
            raise ValueError("strictly ordered timestamps required within person")
        if any(len(values) != len(TRAITS) or not all(1 <= v <= 7 for v in values)
               for _, values in person):
            raise ValueError("invalid ratings")
    start = min(person[0][0] for person in groups) // _DAY * _DAY
    relative = [[((t - start) / _DAY, values) for t, values in person] for person in groups]
    days = [int(t) for person in relative for t, _ in person]
    traits = {}
    for j, name in enumerate(TRAITS):
        series = [[(t, values[j]) for t, values in person] for person in relative]
        traits[name] = _evaluate(series)
    return dict(
        people=len(groups), records=len(days), observed_days=len(set(days)),
        window_counts=[sum(d < _START for d in days), sum(_START <= d < _LOCK for d in days),
                       sum(d >= _LOCK for d in days)],
        validation_day=_START, test_day=_LOCK, calendar_days=SCALES, visits=VISITS,
        primary="extraversion", traits=traits,
        notes="Day 0 starts at the earliest observed UTC midnight. Null scale means "
              "equal weights. Reported MSE averages people equally. Intervals are "
              "conditional normal approximations across people with shared calendar "
              "and overlapping fits. Missing visits are not reconstructed.",
    )


def public_study(file):
    return dict(source=SOURCE, sha256=DIGEST, **study(load_public(file)))
