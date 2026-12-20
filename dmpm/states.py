"""Predict repeated self-ratings strictly from information available at each survey.

Inputs include the openESM 2.0.0 Gundogdu et al. (2017) and Beck and Jackson
(2022) tables and the Rüegger et al. (2020) six-day survey. No raw records are reported.
"""

import csv
import hashlib
import io
from collections import defaultdict
from datetime import datetime
from math import cos, exp, fsum, nextafter, pi, sqrt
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


WEEK_SHA = "3f9defd05abbdfa336cf132c62c319a7f0274ea24d0cb303f35316244cee817a"
WEEK_URL = "https://osf.io/download/yhcmx/"
_WEEK_VISITS = tuple(4*s if s is not None else None for s in SCALES)


def _week_rows(data):
    """Keep only raw extraversion and study time. Drop dates and participant IDs."""
    groups = defaultdict(list)
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        t = datetime.strptime(row["datestamp"], "%Y-%m-%dT%H:%M:%SZ")
        groups[row["id"]].append((t, int(row["day"]), float(row["raw_value"])))
    for records in groups.values():
        records.sort()
        t0 = records[0][0]
        yield [(day, (t-t0).total_seconds(), value) for t, day, value in records]


def _week_predictions(seq, *, frozen=False):
    """Use study-day labels for boundaries and elapsed seconds for real ages."""
    past = []
    for day, elapsed, value in seq:
        t = elapsed/_DAY
        if day >= 4 and past:
            p = tuple(_average(past, t, s) for s in SCALES)
            v = tuple(_average(past, t, s, visits=True) for s in _WEEK_VISITS)
            yield day, value, p, v, past[-1][1]
        if not frozen or day <= 4:
            past.append((t, value))


def _week_select(seq):
    if sum(d <= 3 for d, _, _ in seq) < 3:
        return None
    subset = [r for r in seq if r[0] <= 4]
    valid = list(_week_predictions(subset))
    if not valid:
        return None
    return tuple([fmean((r[1]-r[col][i])**2 for r in valid) for i in range(len(SCALES))]
                 for col in (2, 3))


def _week_subject(seq, chosen, frozen):
    scale, steps, shared = chosen
    squared = defaultdict(list)
    products, absolute, labels = [], [], []
    for day, y, p, v, last in _week_predictions(seq, frozen=frozen):
        if day < 5:
            continue
        shift = p[scale]-p[0]
        forecast = dict(mean=p[0], personal=p[scale], shared=p[shared],
                        quarter=p[0]+shift/4, visits=v[steps], last=last)
        for name, prediction in forecast.items():
            squared[name].append((prediction-y)**2)
        products.append((y-p[0], shift))
        absolute.append(abs(y-p[0])-abs(y-p[scale]))
        labels.append(day)
    err = {k: fmean(v) for k, v in squared.items()}
    return err, _products(products), fmean(absolute), len(labels)


def _week_scores(series):
    tuned = {i: t for i, seq in enumerate(series) if (t := _week_select(seq)) is not None}
    usable = [i for i in tuned if series[i][-1][0] >= 5]
    if len(usable) < 2:
        raise ValueError("not enough eligible six-day records")
    choice = {}
    for i in usable:
        others = [score[0] for k, score in tuned.items() if k != i]
        common = _pick([fmean(a) for a in zip(*others)])
        choice[i] = _pick(tuned[i][0]), _pick(tuned[i][1]), common
    result = dict(people=len(usable), calibration=len(tuned), sample=len(series),
                  rows=sum(map(len, series)))
    for j, clock in enumerate(("calendar", "count", "shared")):
        result[clock+"_counts"] = [sum(t[j] == k for t in choice.values()) for k in range(len(SCALES))]
    for mode in ("rolling", "frozen"):
        errors, products, absolute, counts = zip(*(
            _week_subject(series[i], choice[i], mode == "frozen") for i in usable))
        mse = {k: fmean(e[k] for e in errors) for k in errors[0]}
        gain = {k: _summary([e["mean"]-e[k] for e in errors]) for k in mse if k != "mean"}
        cross, energy = (fmean(col) for col in zip(*products))
        result[mode] = dict(records=sum(counts), mse=mse, gain=gain,
                            absolute_gain=_summary(absolute), alignment=cross, movement=energy)
    return result


def week_study(groups):
    """Primary results depend only on early eligibility. The full-week screen is secondary."""
    for seq in groups:
        if not seq or any(not 1 <= day <= 6 or not 0 <= x <= 100 for day, _, x in seq):
            raise ValueError("invalid day or state")
        if any(a[0] > b[0] or not a[1] < b[1] for a, b in zip(seq, seq[1:])):
            raise ValueError("expected ordered days and strictly increasing timestamps")
    secondary = [seq for seq in groups if len(seq) >= 10]
    enough = sum(s[-1][0] >= 5 and _week_select(s) is not None for s in secondary) >= 2
    return dict(primary="extraversion", calendar_days=SCALES,
                visits=_WEEK_VISITS, validation_day=4, test_day=5,
                early_rule=_week_scores(groups),
                ten_or_more=_week_scores(secondary) if enough else None)



_ARMS = {"last": (0,), "recent": (0, 1), "decay": (0, 1, 2),
         "phase": (0, 1, 3), "both": (0, 1, 2, 3),
         "period20": (0, 1, 2, 4), "period28": (0, 1, 2, 5), "cosine": (0, 1, 2, 6)}


def _features(past, now):
    """Per-person level, last deviation, gated last and centered older events."""
    if len(past) < 3 or now <= past[-1][0]:
        raise ValueError("need three earlier observations")
    older = past[:-1]
    level = fmean(x for _, x in past)
    deviation = past[-1][1]-level
    center = fmean(x for _, x in older)

    def read(weight):
        terms = [(weight(now-t), x-center) for t, x in older]
        # Subtract any common weight. The centered values sum to zero.
        return fsum((w-terms[0][0])*v for w, v in terms)/(1+fsum(w for w, _ in terms))

    trace = read(lambda d: 2**(-4*d))
    phase = [read(lambda d: exp(2*(cos(2*pi*24*d/hours)-1))) for hours in (24, 20, 28)]
    # Diagnostic: only the first harmonic of time of day, excluding the last rating.
    reference = cos(2*pi*(now-older[0][0]))
    harmonic = fsum((x-center)*(cos(2*pi*(now-t))-reference) for t, x in older)/(1+len(older)/2)
    return level, (deviation, deviation*2**(-4*(now-past[-1][0])), trace, *phase, harmonic)


def _design(series):
    """Prepare statistics for each donor and sequential forecasts for each target."""
    import numpy as np

    donors, test = [], []
    for seq in series:
        past, early, late = [], [], []
        for t, y, held in seq:
            if len(past) >= 3:
                m, x = _features(past, t)
                if held:
                    late.append((*x, m, y))
                else:
                    early.append((*x, y-m))
            past.append((t, y))
        if early:
            a = np.array(early)
            donors.append(a[:, :-1].T@a/len(a))
        if late:
            test.append(np.array(late))
    if not donors or len(test) < 2:
        raise ValueError("need early observations and two eligible test participants")
    return np.stack(donors), test


def _rms_ridge(gram, rhs):
    """Batch or single fit. Discard numerically zero columns before rescaling."""
    import numpy as np

    j = np.arange(gram.shape[-1])
    scale = gram[..., j, j]
    # A constant phase gives an exactly zero centered signal. Do not amplify round-off.
    keep = scale > 1e-24
    matrix = np.where(keep[..., :, None] & keep[..., None, :], gram, 0.)
    matrix[..., j, j] += np.where(keep, .05*scale, 1.)
    return np.linalg.solve(matrix, np.where(keep, rhs, 0.)[..., None])[..., 0]


def _coefs(stats, columns):
    """Solve in raw units. Diagonal scaling equals train-only RMS standardization."""
    import numpy as np

    return _rms_ridge(stats[np.ix_(columns, columns)], stats[list(columns), -1])


_TRANSFER_PAIRS = (("recent", "both"), ("mean", "both"), ("mean", "recent"),
                   ("decay", "both"), ("phase", "both"), ("period20", "both"),
                   ("period28", "both"), ("cosine", "both"))


def _transfer(train, targets, bounds, seed, draws, *, arms=_ARMS, pairs=_TRANSFER_PAIRS):
    import numpy as np

    n = len(targets)
    rows = np.concatenate(targets)
    index = np.repeat(np.arange(n), list(map(len, targets)))
    sizes = np.bincount(index)
    x, level, y = rows[:, :-2], rows[:, -2], rows[:, -1]

    def grouped(p):
        return np.bincount(index, (y-p)**2)/sizes

    def predict(stats, name):
        columns = arms[name]
        b = _coefs(stats, columns)
        p = level+x[:, columns]@b
        return b, p, grouped(np.clip(p, *bounds))

    errors = {"mean": grouped(level)}
    params, clipped = {}, {}
    for name in arms:
        b, p, errors[name] = predict(train.mean(axis=0), name)
        params[name] = b.tolist()
        clipped[name] = int(((p < bounds[0]) | (p > bounds[1])).sum())
    gains = {base+"-"+arm: _summary((errors[base]-errors[arm]).tolist()) for base, arm in pairs}
    output = dict(donors=len(train), people=n, predictions=len(y),
                  mse={k: float(v.mean()) for k, v in errors.items()},
                  gains=gains, parameters=params, clipped=clipped)
    if draws:
        rng = np.random.default_rng(seed)
        values, fixed = [], []
        first, second = pairs[0]
        for _ in range(draws):
            stats = train[rng.integers(len(train), size=len(train))].mean(axis=0)
            people = rng.integers(n, size=n)
            fixed.append(float((errors[first]-errors[second])[people].mean()))
            d = predict(stats, first)[2]-predict(stats, second)[2]
            values.append(float(d[people].mean()))
        output["fixed_bootstrap"] = np.quantile(fixed, [.025, .975]).tolist()
        output["refit"] = dict(seed=seed, draws=draws, positive=sum(v > 0 for v in values),
                               interval=np.quantile(values, [.025, .975]).tolist())
    return output


def transfer(long, week, draws=1999):
    """Learn on one cohort before its cutoff, evaluate without refitting in the other."""
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 0 or draws == 1:
        raise ValueError("use zero or at least two refits")
    start = min(person[0][0] for person in long)//_DAY*_DAY
    original = [[((t-start)/_DAY, values[0]) for t, values in person] for person in long]
    earlier = [[(t, x, t >= _LOCK) for t, x in seq] for seq in original if _tune(seq) is not None]
    shorter = [[(sec/_DAY, x, day >= 5) for day, sec, x in seq]
               for seq in week if _week_select(seq) is not None]
    l_train, l_test = _design(earlier)
    w_train, w_test = _design(shorter)
    return dict(long_to_week=_transfer(l_train, w_test, (0., 100.), 39101, draws),
                week_to_long=_transfer(w_train, l_test, (1., 7.), 39102, draws))


# The labels are observed ranks within the study day. Missed prompts stay unknown.
_RANK = (0, 1, 2, 7, 8, 9)
_WITHIN = (*_RANK, 10)
_CALENDAR = dict(recent=(0, 1), decay=(0, 1, 2), phase=(0, 1, 2, 3),
                 rank=_RANK, within=_WITHIN, plus_clock=(*_WITHIN, 3),
                 clock20=(*_WITHIN, 4), clock28=(*_WITHIN, 5), harmonic=(*_WITHIN, 6))
_SCHEDULE_PAIRS = (("within", "plus_clock"), ("rank", "within"), ("decay", "rank"),
                   ("phase", "plus_clock"), ("recent", "plus_clock"),
                   ("clock20", "plus_clock"), ("clock28", "plus_clock"),
                   ("harmonic", "plus_clock"))


def _ranked(seq, slots, rule):
    """Use only the current timestamp, day and number of prior observations to assign a rank."""
    if slots < 2 or rule not in ("recorded", "gap", "cap"):
        raise ValueError("check planned frequency and day rule")
    previous = previous_day = None
    rank = 0
    for t, y, day, held in seq:
        if previous is not None and (t <= previous or day < previous_day):
            raise ValueError("ratings out of order")
        reset = (previous is None or
                 (round((t-previous)*_DAY) >= 8*3600 if rule == "gap" else day != previous_day))
        rank = 0 if reset else rank+1
        previous, previous_day = t, day
        if rule != "cap" or rank < slots:
            yield t, y, rank, held


def _slot_design(series, slots, rule, freeze, *, with_counts=False):
    """Score before seeing a response. Frozen mode still observes the survey times."""
    import numpy as np

    donors, test, owners, early_counts = [], [], [], []
    for seq in series:
        past, ranks, early, late = [], [], [], []
        for t, y, rank, held in _ranked(seq, slots, rule):
            if y is None:
                continue
            if len(past) >= 3:
                m, x = _features(past, t)
                u = 2*min(rank/(slots-1), 1.)-1
                center = fmean(value for _, value in past[:-1])
                same = [value-center for (_, value), i in zip(past[:-1], ranks[:-1]) if i == rank]
                row = (*x, 1., u, u*u, fsum(same)/(1+len(same)))
                if held:
                    late.append((*row, m, y))
                else:
                    early.append((*row, y-m))
            if not (held and freeze):
                past.append((t, y))
                ranks.append(rank)
        if early:
            a = np.asarray(early)
            early_counts.append(len(early))
            donors.append(a[:, :-1].T@a/len(a))
        if late:
            if not early:
                raise ValueError("each test history needs early reports")
            owners.append(len(donors)-1)
            test.append(np.asarray(late))
    if not donors or len(test) < 2:
        raise ValueError("schedule comparison needs donors and two test participants")
    data = np.stack(donors), test, np.asarray(owners)
    return (*data, np.asarray(early_counts)) if with_counts else data


def _other_stats(train, owners, columns, weights):
    """Each late participant excludes every copy of their own early records."""
    import numpy as np

    stats = train[:, columns, :][:, :, [*columns, -1]]
    # Exclude by construction, including when someone's weight would swamp the other rows.
    weighted = weights[:, None, None]*stats
    rest = np.zeros_like(weighted, dtype=float)
    rest[1:] = np.cumsum(weighted[:-1], axis=0)
    rest[:-1] += np.cumsum(weighted[:0:-1], axis=0)[::-1]
    rest = rest[owners]
    other = weights.sum()-weights[owners]
    rest /= np.maximum(1., other)[:, None, None]
    return rest


def _leave_fit(train, owners, columns, weights):
    rest = _other_stats(train, owners, columns, weights)
    return _rms_ridge(rest[:, :, :-1], rest[:, :, -1])


class ErrorBudget:
    """One stream in [0,1]. Reserve worst-case excess squared error before the answer."""
    def __init__(self, limit):
        if not 0 <= limit < float("inf"):
            raise ValueError("need a finite nonnegative budget")
        self.remaining = float(limit)
        self._counter = 0
        self._pending = {}

    def issue(self, baseline, proposal):
        """Return (ticket, forecast). Only the current free amount can be used."""
        if not (0 <= baseline <= 1 and 0 <= proposal <= 1):
            raise ValueError("expected predictions in [0,1]")
        b, p = float(baseline), float(proposal)
        a = b if p >= b else 1-b
        d = abs(p-b)
        if self.remaining == 0:
            p = b
        elif d*(2*a+d) > self.remaining:
            step = self.remaining/(a+sqrt(a*a+self.remaining))
            step = nextafter(min(step, d), 0.)
            p = nextafter(b+step if p > b else b-step, b)
        # Check the cost of the representable prediction without an unbounded rounding loop.
        cost = abs(p-b)*(2*a+abs(p-b))
        if cost > self.remaining:
            p, cost = b, 0.
        self.remaining -= cost
        self._counter += 1
        self._pending[self._counter] = p-b
        return self._counter, p

    def settle(self, ticket, answer):
        """Release the unused reserve once. A missing answer consumes the full reserve."""
        if answer is not None and not 0 <= answer <= 1:
            raise ValueError("expected an answer in [0,1] or None")
        shift = self._pending.pop(ticket)
        if answer is not None:
            self.remaining += 2*abs(shift)*(answer if shift > 0 else 1-answer)


def _limited(base, proposal, y, sizes, limit):
    import numpy as np

    forecasts = np.empty_like(base, dtype=float)
    i = 0
    for n in sizes:
        account = ErrorBudget(limit)
        for _ in range(n):
            ticket, forecasts[i] = account.issue(base[i], proposal[i])
            account.settle(ticket, y[i])
            i += 1
    return forecasts


def _limits(base, proposal, y, sizes, index):
    import numpy as np

    total = np.abs(proposal-base).sum()
    checks = dict(full=proposal, quarter=base+.25*(proposal-base))
    for limit in (0., .001, .01, .05):
        checks[str(limit)] = _limited(base, proposal, y, sizes, limit)
    results = {}
    first = np.r_[0, np.cumsum(sizes)[:-1]]
    for key, z in checks.items():
        excess = (z-y)**2-(base-y)**2
        peak = [float(np.max(np.cumsum(excess[i:i+n]), initial=0.)) for i, n in zip(first, sizes)]
        gain = -np.bincount(index, excess)/sizes
        report = _summary(gain.tolist())
        report.update(median=float(np.median(gain)), q10=float(np.quantile(gain, .10)),
                      worst_prefix=max(peak), over_cent=sum(v > .01+1e-12 for v in peak),
                      retained=float(np.abs(z-base).sum()/total) if total else None)
        results[key] = report
    return results


def _adjustment(memory, beta, prior, ids, strength):
    """Use the prefix sum of z*(label - level - X beta). One separate slope per column."""
    import numpy as np

    numer = memory[:, :, -1]-np.einsum("ijk,ik->ij", memory[:, :, :-1], beta)
    denom = memory[:, np.arange(len(ids)), ids]+strength*prior
    return np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1e-24)


def _peer_losses(train, test, owners, counts, fold, weights):
    """Cross-fit on other folds. Never exchange a level, an input or a test response."""
    import numpy as np

    cols = _CALENDAR["plus_clock"]
    stats = train[:, cols, :][:, :, [*cols, -1]]
    q = cols.index(3)
    loss = np.empty((len(weights), len(test), 6))
    for group in np.unique(fold):
        use = np.flatnonzero(fold[owners] == group)
        if not len(use):
            continue
        donors = np.flatnonzero(fold == group)
        others = fold != group
        w = weights[:, others]
        gram = (w/w.sum(axis=1, keepdims=True)) @ stats[others].reshape(w.shape[1], -1)
        gram = gram.reshape(len(w), len(cols), -1)
        beta = _rms_ridge(gram[:, :, :-1], gram[:, :, -1])
        early = stats[donors, q, :]*counts[donors, None]
        rhs = early[:, -1]-beta@early[:, :-1].T
        denom = 32*gram[:, q, q, None]+early[:, q]
        delta = np.divide(rhs, denom, out=np.zeros_like(rhs), where=denom > 1e-24)

        sizes = [len(test[i]) for i in use]
        rows = np.concatenate([test[i] for i in use])
        owner = np.searchsorted(donors, owners[use])
        row_id = np.repeat(np.arange(len(use)), sizes)
        y = rows[:, -1]
        base = rows[:, -2]+beta@rows[:, cols].T
        change = delta[:, owner[row_id]]*rows[:, 3]
        own = np.clip(base+change, 0., 1.)
        peers = weights[:, None, donors]*(np.arange(len(donors)) != owner[:, None])
        peers /= peers.sum(axis=2, keepdims=True)
        # Average the bounded predictions. Averaging their losses pays an extra variance term.
        p = np.clip(base[:, :, None]+rows[:, 3, None]*delta[:, None, :], 0., 1.)
        w = peers[:, row_id]
        pooled = np.einsum("brj,brj->br", w, p)
        variance = np.einsum("brj,brj->br", w, (p-pooled[:, :, None])**2)
        by_row = [(u-y)**2 for u in (own, np.clip(base, 0., 1.), pooled,
                                      np.clip(base-change, 0., 1.))]
        by_row.extend((np.einsum("brj,brj->br", w, (p-y[:, None])**2), variance))
        first = np.cumsum([0, *sizes[:-1]])
        block = np.add.reduceat(np.stack(by_row, axis=-1), first, axis=1)
        loss[:, use, :] = block/np.asarray(sizes)[:, None]
    return loss


def _exchange(train, test, owners, counts, seed, draws):
    """Freeze the personal correction at the early cutoff and check its owner."""
    import numpy as np

    n = len(train)
    k = min(n//2, 5)
    if k < 2:
        return dict(available=False)
    names = ("own", "shared", "pooled", "reversed", "random", "variance")

    def partition(state):
        return np.random.default_rng(state).permutation(n) % k

    def score(groups, w):
        return _peer_losses(train, test, owners, counts, groups, w)

    groups = partition(seed)
    unit = np.ones((1, n))
    rows = score(groups, unit)[0]
    out = dict(available=True, folds=k, seed=seed, donors=n, people=len(test),
               mse={name: float(x) for name, x in zip(names[:-1], rows[:, :-1].mean(axis=0))},
               peer_variance=float(rows[:, -1].mean()))
    check = []
    for extra in range(1, 21):
        alt = score(partition(seed+extra), unit)[0].mean(axis=0)
        check.append(alt-alt[0])
    rng = np.random.default_rng(seed+10000)
    trials = []
    for start in range(0, draws, 16):
        w = rng.exponential(size=(min(16, draws-start), n))
        loss = score(groups, w)
        people = w[:, owners]
        mean = np.einsum("ij,ijk->ik", people, loss)/people.sum(axis=1, keepdims=True)
        trials.append(mean-mean[:, :1])
    out["gains"] = {}
    for j, name in enumerate(names[1:-1], 1):
        z = rows[:, j]-rows[:, 0]
        alt = np.asarray(check)[:, j]
        result = dict(mean=float(z.mean()), median=float(np.median(z)),
                      improved=int((z > 1e-12).sum()), ties=int((abs(z) <= 1e-12).sum()),
                      splits=dict(min=float(alt.min()), max=float(alt.max()),
                                  positive=int((alt > 0).sum()), total=len(alt)))
        if trials:
            v = np.concatenate(trials)[:, j]
            result["refit"] = dict(seed=seed+10000, draws=len(v), positive=int((v > 0).sum()),
                                   interval=np.quantile(v, [.025, .975]).tolist())
        out["gains"][name] = result
    return out


def _adapt(train, test, owners, counts, seed, draws):
    """Only the target's strictly earlier observations can adjust their coefficients."""
    import numpy as np

    cols = _CALENDAR["plus_clock"]
    # 24-hour trace, intercept, last deviation and matched-rank trace, respectively.
    ids = [cols.index(j) for j in (3, 7, 0, 10)]
    names = ("phase", "intercept", "last", "rank")
    sizes = np.array(list(map(len, test)))
    index = np.repeat(np.arange(len(test)), sizes)
    rows = np.concatenate(test)
    level, y = rows[:, -2:].T
    x = rows[:, cols]
    z = x[:, ids]
    target = np.column_stack((x, y-level))
    updates = z[:, :, None]*target[:, None, :]
    history = np.empty_like(updates)
    initial = train[owners][:, [3, 7, 0, 10], :][:, :, [*cols, -1]]*counts[owners, None, None]
    start = 0
    for i, n in enumerate(sizes):
        history[start] = initial[i]
        history[start+1:start+n] = initial[i]+np.cumsum(updates[start:start+n-1], axis=0)
        start += n

    limits = {}

    def compute(w, diagnostics=False):
        stats = _other_stats(train, owners, cols, w)
        b = _rms_ridge(stats[:, :, :-1], stats[:, :, -1])
        scale = stats[:, ids, ids]
        beta, prior = b[index], scale[index]
        pred = level+np.sum(x*beta, axis=1)
        delta = _adjustment(history, beta, prior, ids, 32)

        def error(f):
            return np.bincount(index, (y-np.clip(f, 0., 1.))**2)/sizes

        scores = {"shared": error(pred)}
        for j, name in enumerate(names):
            scores[name] = error(pred+z[:, j]*delta[:, j])
        frozen = _adjustment(initial, b, scale, ids, 32)
        scores["frozen"] = error(pred+z[:, 0]*frozen[index, 0])
        base = np.clip(pred, 0., 1.)
        proposal = np.clip(pred+z[:, 0]*delta[:, 0], 0., 1.)
        if diagnostics:
            limits.update(_limits(base, proposal, y, sizes, index))
            for k in (8, 128):
                scores[str(k)] = error(pred+z[:, 0]*_adjustment(history, beta, prior, ids, k)[:, 0])
        scores["limited"] = error(_limited(base, proposal, y, sizes, .01))
        return scores

    losses = compute(np.ones(len(train)), True)
    base = ("shared", "intercept", "last", "rank", "frozen")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        w = np.bincount(rng.integers(len(train), size=len(train)), minlength=len(train))
        if w[owners].sum():
            result = compute(w)
            row = [np.average(result[k]-result["phase"], weights=w[owners]) for k in base]
            row.append(np.average(result["shared"]-result["limited"], weights=w[owners]))
            values.append(row)
    gains = {}
    for j, name in enumerate(base):
        effects = losses[name]-losses["phase"]
        ev = _summary(effects.tolist())
        ev.update(median=float(np.median(effects)), per_response=float(np.average(effects, weights=sizes)))
        if values:
            v = np.asarray(values)[:, j]
            ev["refit"] = dict(draws=len(v), seed=seed, positive=int((v > 0).sum()),
                               interval=np.quantile(v, [.025, .975]).tolist())
        gains[name] = ev
    if values:
        v = np.asarray(values)[:, -1]
        limits["0.01"]["refit"] = dict(draws=len(v), seed=seed, positive=int((v > 0).sum()),
                                         interval=np.quantile(v, [.025, .975]).tolist())
    return dict(mse={k: float(np.mean(u)) for k, u in losses.items()}, gains=gains, limits=limits,
                exchange=_exchange(train, test, owners, counts, seed+10000, draws))


def _within_study(train, test, owners, seed, draws):
    """Validate on later reports of held-out people in the same survey design."""
    import numpy as np

    n, p = len(train), len(test)
    index = np.repeat(np.arange(p), list(map(len, test)))
    counts = np.bincount(index)
    rows = np.concatenate(test)
    level, y = rows[:, -2:].T
    if (len(owners) != p or len(np.unique(owners)) != p or p < 2
            or np.any(owners < 0) or np.any(owners >= n)):
        raise ValueError("each test history needs a distinct early record")

    def risk(arm, w):
        if arm == "mean":
            pred = level
        else:
            columns = _CALENDAR[arm]
            coef = _leave_fit(train, owners, columns, w)
            pred = level+np.sum(rows[:, columns]*coef[index], axis=1)
        return np.bincount(index, (y-np.clip(pred, 0., 1.))**2)/counts

    unit = np.ones(n)
    losses = {k: risk(k, unit) for k in ("mean", *_CALENDAR)}
    results = dict(donors=n, people=p, predictions=len(index),
                   mse={k: float(v.mean()) for k, v in losses.items()})
    comparisons = [("within", "plus_clock"), ("decay", "phase"), ("mean", "plus_clock")]
    rng = np.random.default_rng(seed)
    refits = []
    for _ in range(draws):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        use = w[owners]
        if use.sum() == 0:
            continue
        errors = {k: risk(k, w) for k in ("mean", "within", "plus_clock", "decay", "phase")}
        refits.append([float(np.average(errors[a]-errors[b], weights=use)) for a, b in comparisons])
    results["gains"] = {}
    for j, (a, b) in enumerate(comparisons):
        delta = losses[a]-losses[b]
        evidence = _summary(delta.tolist())
        ranked = np.sort(delta)
        r = max(1, round(.05*p))
        evidence.update(per_response=float(np.average(delta, weights=counts)),
                        median=float(np.median(delta)), q10=float(np.quantile(delta, .10)),
                        drop_best=float(ranked[:-1].mean()), n_tail=r,
                        drop_upper=float(ranked[:-r].mean()),
                        trim=float(ranked[r:-r].mean()) if 2*r < p else None)
        if refits:
            v = np.array(refits)[:, j]
            evidence["refit"] = dict(seed=seed, draws=len(v), empty=draws-len(v),
                                     positive=int((v > 0).sum()),
                                     interval=np.quantile(v, [.025, .975]).tolist())
        results["gains"][a+"-"+b] = evidence
    return results


def schedule(long, week, draws=1999):
    """Check if the 24-hour trace contributes beyond the observed position in the day."""
    if type(draws) is not int or draws < 0 or draws == 1:
        raise ValueError("use zero or at least two refits")
    start = min(person[0][0] for person in long)//_DAY*_DAY
    observations = [[((t-start)/_DAY, (values[0]-1)/6) for t, values in person] for person in long]
    earlier = [[(t, y, int(t), t >= _LOCK) for t, y in seq] for seq in observations
               if sum(t < _START for t, _ in seq) >= 3 and any(_START <= t < _LOCK for t, _ in seq)]
    shorter = [[(t/_DAY, x/100, d, d >= 5) for d, t, x in seq]
               for seq in week if sum(d <= 3 for d, _, _ in seq) >= 3 and any(d == 4 for d, _, _ in seq)]
    result = dict(unit="squared fraction of scale range")
    for analysis in ("recorded", "frozen", "cap", "gap"):
        frozen = analysis == "frozen"
        rule = "recorded" if frozen else analysis
        long_stats, later, long_id, a = _slot_design(earlier, 3, rule, frozen, with_counts=True)
        week_stats, dense, week_id, b = _slot_design(shorter, 4, rule, frozen, with_counts=True)
        if analysis == "recorded":
            result["within_study"] = dict(
                long=_within_study(long_stats, later, long_id, 41063, draws),
                week=_within_study(week_stats, dense, week_id, 41064, draws))
            result["adaptive"] = dict(
                long=_adapt(long_stats, later, long_id, a, 41063, draws),
                week=_adapt(week_stats, dense, week_id, b, 41064, draws))
        results = {}
        for key, source, target, seed in (("long_to_week", long_stats, dense, 41061),
                                          ("week_to_long", week_stats, later, 41062)):
            output = _transfer(source, target, (0., 1.), seed, draws if analysis == "recorded" else 0,
                               arms=_CALENDAR, pairs=_SCHEDULE_PAIRS)
            if analysis != "recorded":
                output = {k: output[k] for k in ("donors", "people", "predictions", "mse")}
            results[key] = output
        result[analysis] = results
    return result


BECK_SOURCE = "https://doi.org/10.5281/zenodo.22764751"
BECK_SHA = "14cc03a8b6886d20b68ee2bff8bdc8aa6baaaccfda307c883a24f121c2f6ca3c"
BECK_ITEMS = ("talkative", "outgoing", "quiet", "shy")


def _beck_rows(data):
    """Group by recorded minute. Missing items still count towards the survey rank."""
    if hashlib.sha256(data).hexdigest() != BECK_SHA:
        raise ValueError("expected openESM 2.0.0 0060_beck_ts.tsv")
    records = defaultdict(lambda: defaultdict(list))
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t")
    for row in reader:
        d = datetime.fromisoformat(row["date"])
        h, m = int(row["hour"]), int(row["minute"])
        minute = d.replace(hour=h, minute=m)
        response = [None if row[name] == "NA" else int(row[name]) for name in BECK_ITEMS]
        if any(y is not None and not 1 <= y <= 5 for y in response):
            raise ValueError("invalid 1 to 5 score")
        records[row["id"]][minute].append(response)
    for person in records.values():
        start = min(person).replace(hour=0, minute=0)
        seq = []
        for time, group in sorted(person.items()):
            columns = [[v for v in r if v is not None] for r in zip(*group)]
            values = tuple(fmean(r) if r else None for r in columns)
            delta = time-start
            seq.append((delta.total_seconds()/_DAY, delta.days+1, values))
        yield seq


def _item_series(people, item, lock, end):
    index = BECK_ITEMS.index(item)
    for seq in people:
        rows = []
        for t, day, values in seq:
            if end is not None and day > end:
                break
            value = values[index]
            score = None
            if value is not None:
                score = (5-value)/4 if item in ("quiet", "shy") else (value-1)/4
            rows.append((t, score, day, day > lock))
        if sum(y is not None and not held for _, y, _, held in rows) >= 4:
            yield rows


def item_study(people, draws=1999):
    """Score the same question over time. Do not average across a changing item set."""
    if type(draws) is not int or draws < 0 or draws == 1:
        raise ValueError("use zero or at least two refits")
    result = dict(source=BECK_SOURCE, sha256=BECK_SHA, primary="talkative",
                  unit="squared fraction of scale range", people=len(people),
                  reports=sum(map(len, people)),
                  observed={key: sum(row[-1][i] is not None for seq in people for row in seq)
                            for i, key in enumerate(BECK_ITEMS)})
    for key, lock, stop, frozen in (("after28", 28, None, False), ("week2", 7, 14, False),
                                     ("days15_28", 14, 28, False), ("week2_frozen", 7, 14, True)):
        result[key] = {}
        for j, item in enumerate(BECK_ITEMS if key in ("after28", "week2") else BECK_ITEMS[:1]):
            series = _item_series(people, item, lock, stop)
            train, test, owners, n = _slot_design(series, 4, "recorded", frozen, with_counts=True)
            seed = 42200+lock*10+j
            output = _within_study(train, test, owners, seed, draws if j == 0 and not frozen else 0)
            if j == 0 and key == "week2":
                output["adaptive"] = _adapt(train, test, owners, n, seed, draws)
            result[key][item] = output
    return result


def _week_file(data):
    if hashlib.sha256(data).hexdigest() != WEEK_SHA:
        raise ValueError("expected the published REVISION2.state/set_E.csv")
    return list(_week_rows(data))


def public_study(file, second=None):
    """An individual release, or the ordered pair (six-week TSV, six-day CSV)."""
    if second is not None:
        long = load_public(file)
        week = _week_file(second.read(2211115))
        return dict(sources=[SOURCE, WEEK_URL], fingerprints=[DIGEST, WEEK_SHA],
                    schedule=schedule(long, week), **transfer(long, week))
    data = file.read(2473214)
    fingerprint = hashlib.sha256(data).hexdigest()
    if fingerprint == BECK_SHA:
        return item_study(list(_beck_rows(data)))
    if fingerprint == WEEK_SHA:
        return dict(source=WEEK_URL, sha256=WEEK_SHA, **week_study(_week_file(data)))
    return dict(source=SOURCE, sha256=DIGEST, **study(load_public(io.BytesIO(data))))
