"""R65 exploratory TIMSS base. Sequential, fitted on the R63 fit fold only.

Predict from an item-difficulty prior and shrunk residual evidence for the
person, subject and (subject, topic). Read first, then update exactly once.
The short count cache contains coefficient factors only, never outcomes.
A dictionary fallback handles large vocabularies. Beyond the cached range,
evaluate the same rational factors directly.
No user index, target count, same-step correctness or future item enters a
forecast. Workbook order is a replay assumption, not logged feedback time.
"""
from __future__ import annotations

from math import isfinite
from statistics import fmean
from typing import NamedTuple


# Fixed on Italian development only. Effective old/new mass = 5/8.
# Integer counts keep cached and uncached denominator indexing exact.
# This is development selection, not preregistration. Compared 54 distinct
# settings. For residual centers at the historical prior or the fit target
# rate shrunk toward it, history mass in {1, .5}, pseudo-counts in
# {(4,4,4), (8,4,2), (10,6,4)} and multipliers 1, prior variance or shrunk
# target variance (both times four). For the historical center only, also
# tried .75 and .625 mass with the same three counts and three multipliers.
# Choice considered joint mean, tail and fraction harmed vs R63 base.
BINS = 64
OLD, NEW = 5, 8
PSEUDO = (8*NEW, 4*NEW, 2*NEW)
RIDGE = .20
ANCHOR = .08
MODES = ("base", "subject", "person", "item")
ITALY = "3d5b8a25962773abe5c142bcc3572c372fb3b787d9421631e73b2bd0ef7e4205"


class Compiled(NamedTuple):
    catalog: tuple
    size: int
    beta: tuple
    cache: tuple
    dense: bool


def _keys(items):
    if not items:
        raise ValueError("empty catalog")
    subjects, topics = {}, {}
    result = []
    for entry in items:
        if len(entry) != 4 or any(type(k) is not int or k < 0 for k in entry):
            raise ValueError("expected four nonnegative metadata codes")
        subject, _, topic, _ = entry
        a = subjects.setdefault(subject, len(subjects))
        b = topics.setdefault((subject, topic), len(topics))
        result.append((a, b))
    return [(a, b + len(subjects)) for a, b in result], len(subjects)+len(topics)


def _label(y):
    if type(y) not in (int, float) or y not in (0, 1):
        raise ValueError("missing or nonbinary feedback")
    return y


def _item(i, size):
    if type(i) is not int or not 0 <= i < size:
        raise ValueError("item out of range")
    return i


def _features(row, catalog):
    """Sparse reference and training iterator, independent of the dense cache."""
    stats = {}
    n = 0
    d = 0.
    for target, events in ((False, row[3]), (True, row[4])):
        step = NEW if target else OLD
        for event in events:
            i = _item(event[0], len(catalog))
            a, b, mu, _, _ = catalog[i]
            sa = stats.setdefault(a, [0, 0.])
            sb = stats.setdefault(b, [0, 0.])
            if target:
                yield i, (n, sa[0], sb[0]), (d, sa[1], sb[1]), event
            diff = step*(_label(event[1]) - mu)
            n += step
            d += diff
            sa[0] += step
            sa[1] += diff
            sb[0] += step
            sb[1] += diff


def _solve(a, b, c, d, e, f, u, v, w):
    # Symmetric 3x3 positive definite system after removing item intercepts.
    d, e, f = d-b*b/a, e-b*c/a, f-c*c/a
    v, w = v-b*u/a, w-c*u/a
    z = (w-e*v/d)/(f-e*e/d)
    y = (v-e*z)/d
    return [(u-b*y-c*z)/a, y, z]


def fit(data, arm="base"):
    """Equal pupil weight. Per-item intercepts shrink to the fit-history prior.

    Exclude both development subfolds before looking at their histories or
    outcomes. Normalize each training pupil only after finishing that stream.
    """
    if arm not in ("base", None):
        raise ValueError("not a training arm")
    people = []
    for row in data["rows"]:
        if row[2] == "fit":
            people.append(row)
        elif row[2] not in ("first", "recover"):
            raise ValueError("development data required")
    if not people:
        raise ValueError("empty fit fold")
    keys, _ = _keys(data["items"])
    size = len(keys)
    observed, correct = [4]*size, [2]*size
    for row in people:
        if not isinstance(row[3], (list, tuple)):
            raise ValueError("fit history must support both fitting passes")
        for i, answer in row[3]:
            observed[_item(i, size)] += 1
            correct[i] += _label(answer)
    mean = [h/n for h, n in zip(correct, observed, strict=True)]
    catalog = [(s, t, p, 0., 4*p*(1-p)) for (s, t), p in zip(keys, mean, strict=True)]
    sums = [[ANCHOR, 0., 0., 0., 0.] for _ in keys]
    a = d = f = RIDGE
    b = c = e = u = v = w = 0.
    for row in people:
        records = []
        for i, counts, deltas, event in _features(row, catalog):
            # Scale by the item's fit-only prior variance to damp moves on
            # already easy or hard questions without a per-event sigmoid.
            scale = catalog[i][4]
            x = scale*deltas[0]/(counts[0]+PSEUDO[0])
            y = scale*deltas[1]/(counts[1]+PSEUDO[1])
            z = scale*deltas[2]/(counts[2]+PSEUDO[2])
            records.append((i, x, y, z, _label(event[1])-mean[i]))
        if not records:
            raise ValueError("unscored fit pupil")
        r = 1/len(records)
        for i, x, y, z, err in records:
            rx, ry, rz = r*x, r*y, r*z
            group = sums[i]
            group[0] += r
            group[1] += rx
            group[2] += ry
            group[3] += rz
            group[4] += r*err
            a += rx*x
            b += rx*y
            c += rx*z
            d += ry*y
            e += ry*z
            f += rz*z
            u += rx*err
            v += ry*err
            w += rz*err
    for n, x, y, z, err in sums:
        a -= x*x/n
        b -= x*y/n
        c -= x*z/n
        d -= y*y/n
        e -= y*z/n
        f -= z*z/n
        u -= x*err/n
        v -= y*err/n
        w -= z*err/n
    slopes = _solve(a, b, c, d, e, f, u, v, w)
    intercept = [p+(err-x*slopes[0]-y*slopes[1]-z*slopes[2])/n
                 for p, (n, x, y, z, err) in zip(mean, sums, strict=True)]
    return dict(mean=mean, frozen=False, fast=[intercept, slopes])


def compile_model(items, model, *, mode="base", backend="auto"):
    """Compile once per catalog. Changing schema or parameters requires rebuilding.

    The subject, person and item modes mask progressively more fitted slopes.
    They are diagnostic ablations, not individually refitted predictors.
    """
    if mode not in MODES or backend not in ("auto", "dense", "sparse"):
        raise ValueError("mode or backend")
    try:
        keys, size = _keys(items)
        means = model["mean"]
        offsets, slopes = model["fast"]
        if model["frozen"] is not False or len(slopes) != 3:
            raise ValueError("expected sequential model and three slopes")
        if any(type(x) not in (int, float) or not isfinite(x)
               for group in (means, offsets, slopes) for x in group):
            raise ValueError("nonfinite parameter")
        if any(not 0 <= x <= 1 for x in means):
            raise ValueError("invalid difficulty")
        rows = tuple((s, t, p, bias, 4*p*(1-p)) for (s, t), p, bias in
                     zip(keys, means, offsets, strict=True))
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("malformed R65 model") from error
    keep = 3-MODES.index(mode)
    beta = tuple(v if i < keep else 0. for i, v in enumerate(slopes))
    dense = backend == "dense" or (backend == "auto" and size <= BINS)
    cache = (tuple(tuple(v/(n+k) for n in range(BINS*NEW+1))
                   for v, k in zip(beta, PSEUDO, strict=True)) if dense else ())
    return Compiled(rows, size, beta, cache, dense)


def _sparse(row, compiled):
    catalog, _, (x, y, z), _, _ = compiled
    for i, (n, a, b), (d, v, w), _ in _features(row, catalog):
        p = catalog[i][3] + catalog[i][4]*(d*(x/(PSEUDO[0]+n)) +
                                            v*(y/(PSEUDO[1]+a)) + w*(z/(PSEUDO[2]+b)))
        yield min(.99, max(.01, p))


def _dense(row, compiled):
    catalog, size, (x, y, z), (global_w, subject_w, topic_w), _ = compiled
    total = len(catalog)
    counts = [0]*size
    sums = [0.]*size
    n = 0
    d = 0.
    for i, answer in row[3]:
        a, b, mu, _, _ = catalog[_item(i, total)]
        diff = OLD*(_label(answer) - mu)
        n += OLD
        d += diff
        counts[a] += OLD
        counts[b] += OLD
        sums[a] += diff
        sums[b] += diff
    for event in row[4]:
        a, b, mu, bias, scale = catalog[_item(event[0], total)]
        if n <= BINS*NEW:
            p = bias + scale*(d*global_w[n] + sums[a]*subject_w[counts[a]]
                 + sums[b]*topic_w[counts[b]])
        else:
            p = bias + scale*(d*(x/(PSEUDO[0]+n)) + sums[a]*(y/(PSEUDO[1]+counts[a]))
                 + sums[b]*(z/(PSEUDO[2]+counts[b])))
        yield .01 if p < .01 else .99 if p > .99 else p
        diff = NEW*(_label(event[1]) - mu)
        n += NEW
        d += diff
        counts[a] += NEW
        counts[b] += NEW
        sums[a] += diff
        sums[b] += diff


def forecasts(row, compiled):
    """A new state for each pupil. Resume only after receiving that answer."""
    return _dense(row, compiled) if compiled.dense else _sparse(row, compiled)


def losses(data, model, arm="base", *, backend="auto"):
    compiled = compile_model(data["items"], model, mode=arm, backend=backend)
    return [fmean((p-y)**2 for p, (_, y) in zip(forecasts(row, compiled),
                                                row[4], strict=True)) for row in data["rows"]]


def development(folder, *, timed=False):
    """Italian development only. Return no parameters, histories or person scores.

    Optional wall-clock diagnostic charges decoding, model preparation,
    online reads and updates, individual loss averaging and serialization.
    It omits process startup and fsync and cannot pass a process-cost gate.
    """
    from hashlib import sha256
    import json
    from pathlib import Path
    from statistics import median
    from time import perf_counter_ns

    from dmpm import transfer_memory as ref
    from dmpm.activation_cost import encode
    from research.round64 import compact
    from research.round64 import fast_controls as controls

    root = Path(folder)
    manifest = json.loads((root/"manifest").read_bytes())
    if manifest["stage"] != "dev" or manifest["sha256"] != ITALY:
        raise ValueError("Italian development input only")

    def load():
        raw = (root/"blocks").read_bytes()
        if sha256(raw).hexdigest() != ITALY:
            raise ValueError("packet drift")
        return json.loads(raw)

    def score(packet, trained, name):
        if name in ("dense", "sparse"):
            return losses(packet, trained, backend=name)
        if name == "base":
            comp = compact.compile_model(packet["items"], trained)
            forecast = compact.base_forecasts
        else:
            comp = controls.compile_model(packet["items"], trained, name)
            forecast = controls.forecasts
        return [fmean((p-y)**2 for p, (_, y) in zip(forecast(r, comp), r[4], strict=True))
                for r in packet["rows"]]

    data = load()
    trained = fit(data)
    teacher = ref.fit(data, "dynamic_q")
    names = ("dense", "sparse", "base", "window")
    inputs = {a: encode(trained if a in ("dense", "sparse") else ref.subset(teacher, a))
              for a in names}
    values = {a: score(data, teacher, a) for a in (*ref.STATIC, "dynamic_q")}
    for a in ("sparse", "dense"):
        values[a] = score(data, trained, a)
    for a in MODES[1:]:
        values[a] = losses(data, trained, a)
    if values["dense"] != values["sparse"]:
        raise ValueError("backend drift")
    rows = data["rows"]
    dense, sparse = (compile_model(data["items"], trained, backend=k) for k in names[:2])
    count = 0
    for row in rows:
        for a, b in zip(forecasts(row, dense), forecasts(row, sparse), strict=True):
            if a.hex() != b.hex():
                raise ValueError("forecast drift")
            count += 1

    def tail(values):
        order = sorted(values, reverse=True)
        n, remainder = divmod(len(values), 20)
        return (20*sum(order[:n])+remainder*order[n])/len(values)

    def panel(predicate):
        ix = [i for i, r in enumerate(rows) if r[2] != "fit" and predicate(r)]
        result = {}
        for key, series in values.items():
            brier = [series[i] for i in ix]
            gap = [values["dense"][i]-series[i] for i in ix]
            result[key] = dict(mean=fmean(brier), tail5=tail(brier),
                               dense_minus_arm=fmean(gap), paired_tail5=tail(gap),
                               harmed=sum(v > 0 for v in gap))
        return dict(n=len(ix), arms=result)

    report = dict(status="PARTIAL", release="BLOCKED", predictions_equal=count,
                  model_sha256=sha256(encode(trained)).hexdigest(),
                  fit_people=sum(r[2] == "fit" for r in rows),
                  development=panel(lambda r: True), short=panel(lambda r: len(r[3]) <= 4),
                  cold=panel(lambda r: not r[3]))
    if timed:
        wall = {}
        for phase in ("serve", "full"):
            samples = {k: [] for k in names}
            for trial in range(len(names)):
                for name in names[trial:]+names[:trial]:
                    start = perf_counter_ns()
                    packet = load()
                    if phase == "serve":
                        model = json.loads(inputs[name])
                    elif name in ("dense", "sparse"):
                        model = fit(packet)
                    else:
                        model = ref.fit(packet, name)
                    end_fit = perf_counter_ns()
                    body = encode(score(packet, model, name))
                    end = perf_counter_ns()
                    if body != encode(values[name]) or encode(model) != inputs[name]:
                        raise ValueError("timed execution drift")
                    samples[name].append([end_fit-start, end-end_fit, end-start])
                    del packet, model, body
            wall[phase] = {k: dict(load_prepare_score_total_ns=v,
                                   median_total_ns=median(r[2] for r in v),
                                   median_score_ns=median(r[1] for r in v))
                           for k, v in samples.items()}
        report["timing"] = wall
    return report
