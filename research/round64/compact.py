"""R64 development-only compact scorer for the R63 transfer_memory base.

Pass the raw, unoffset four-column catalog to compile_model once. The scorer
takes a full fitted model or its base subset and returns probabilities only.
Fit, calibration, admission, fees and other comparison arms are unchanged.
For new items compile a new model. Input codes and coefficients follow the
R63 JSON schema. Memory per person is O(number of distinct visited buckets),
not O(maximum category ID) and not O(1) for an unbounded vocabulary.
"""
from __future__ import annotations

from math import exp, fsum, isfinite
from typing import NamedTuple


class Compiled(NamedTuple):
    catalog: tuple
    slopes: tuple
    frozen: bool
    categories: int


def _finite(x):
    return type(x) in (int, float) and isfinite(x)


def compile_model(items, model):
    """Use disjoint dense key spaces for the four metadata fields.

    IDs need not be consecutive. Only equality within a field matters to
    base predictions. Keep means separate from fitted item intercepts.
    """
    try:
        mean, frozen = model["mean"], model["frozen"]
        intercepts, beta = model["base"]
        if type(frozen) is not bool or len(beta) != 9 or not all(map(_finite, beta)):
            raise ValueError("bad clock or coefficients")
        dense, catalog = {}, []
        for row, p, z in zip(items, mean, intercepts, strict=True):
            if (len(row) != 4 or not all(type(x) is int and x >= 0 for x in row)
                    or not _finite(p) or not 0 <= p <= 1 or not _finite(z)):
                raise ValueError("bad metadata or parameters")
            keys = tuple(dense.setdefault(token, len(dense)) for token in enumerate(row))
            catalog.append((keys, p, p-.5, z))
        if not catalog:
            raise ValueError("empty catalog")
        return Compiled(tuple(catalog), tuple(beta), frozen, len(dense))
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid catalog or fitted base") from exc


def _update(stats, keys, answer, mean):
    if type(answer) not in (int, float) or answer not in (0, 1):
        raise ValueError("invalid response")
    delta = answer-mean
    for key in keys:
        cell = stats.get(key)
        if cell is None:
            stats[key] = [1, 0. + delta]
        else:
            cell[0] += 1
            cell[1] += delta
    return delta


def base_forecasts(row, compiled):
    """Yield p before accessing this event's label, including on a cold start.

    No ID, split, future length or unrelated model head is consulted. Frozen
    streams do not even index target labels. A sequential label is validated
    only when the generator resumes after yielding that prediction.
    """
    catalog, beta, frozen, _ = compiled
    items = len(catalog)
    b0, b1, b2, b3, b4, b5, b6, b7, b8 = beta
    stats = {}
    old_n, old_d = 0, 0.
    for item, answer in row[3]:
        if type(item) is not int or not 0 <= item < items:
            raise ValueError("history item")
        keys, mean, _, _ = catalog[item]
        old_d += _update(stats, keys, answer, mean)
        old_n += 1
    fixed = old_d/(old_n+5)*b0
    cold = float(old_n == 0)*b8
    recent_n, recent_d = 0, 0.
    empty = (0, 0.)
    get = stats.get
    for event in row[4]:
        item = event[0]
        if type(item) is not int or not 0 <= item < items:
            raise ValueError("target item")
        keys, mean, difficulty, intercept = catalog[item]
        a, b, c, d = keys
        na, da = get(a, empty)
        nb, db = get(b, empty)
        nc, dc = get(c, empty)
        nd, dd = get(d, empty)
        g = (old_d+recent_d)/(old_n+recent_n+4)
        # Preserve the nine binary64 products, their order, fsum and both
        # clipping steps. Folding slopes into denominators changes rounding.
        z = intercept + fsum((fixed, recent_d/(recent_n+4)*b1,
                              da/(na+4)*b2, db/(nb+4)*b3, dc/(nc+4)*b4,
                              dd/(nd+6)*b5, g*difficulty*b6, g*abs(g)*b7, cold))
        yield min(.99, max(.01, 1/(1+exp(-min(25., max(-25., z))))))
        if not frozen:
            recent_d += _update(stats, keys, event[1], mean)
            recent_n += 1


def development_benchmark(folder):
    """Optional R63 Italian development packet only. Returns no person rows.

    In-memory microbenchmark, four paired runs after warmup. Both paths pay
    for catalog preparation and materialize only probabilities. Excludes fit,
    disk, serialization, calibration, decision wrappers and process startup.
    This is not a replacement for the locked two-phase process cost gate.
    """
    from statistics import median
    from time import perf_counter_ns, process_time_ns

    from dmpm import transfer_memory as ref
    from research.round50.source import read

    manifest, data = read(folder, "dev")
    if manifest["sha256"] != "3d5b8a25962773abe5c142bcc3572c372fb3b787d9421631e73b2bd0ef7e4205":
        raise ValueError("expected R63 Italian development input")
    rows, items = data["rows"], data["items"]

    def original(row, indexed, fitted):
        state = ref.State(indexed, fitted["mean"], row[3])
        for j, y in row[4]:
            yield ref.predict(fitted, state, j)
            if not fitted["frozen"]:
                state.add(j, y)

    def run(fitted, reduced):
        if reduced:
            compiled = compile_model(items, fitted)
            return tuple(p for row in rows for p in base_forecasts(row, compiled))
        indexed = ref.indexed(items)
        return tuple(p for row in rows for p in original(row, indexed, fitted))

    result = {}
    for frozen in (False, True):
        model = ref.fit(data, "base", frozen=frozen)
        expected = run(model, False)
        compact = run(model, True)
        if (len(expected) != manifest["counts"]["forecasts"]
                or any(a.hex() != b.hex() for a, b in zip(expected, compact, strict=True))):
            raise ValueError("forecast mismatch")
        samples = {"reference": [], "compact": []}
        for i in range(4):
            for reduced in (bool(i % 2), not i % 2):
                cpu, wall = process_time_ns(), perf_counter_ns()
                output = run(model, reduced)
                elapsed = perf_counter_ns()-wall
                used = process_time_ns()-cpu
                if output != expected:
                    raise ValueError("run drift")
                del output
                samples["compact" if reduced else "reference"].append([elapsed, used])
        result["frozen" if frozen else "sequential"] = {
            "identical_forecasts": len(expected),
            "median_wall_ns": {k: median(p[0] for p in v) for k, v in samples.items()},
            "median_cpu_ns": {k: median(p[1] for p in v) for k, v in samples.items()},
            "samples_wall_cpu_ns": samples,
        }
    return dict(status="PARTIAL", release="BLOCKED", people=len(rows),
                scope="R63 Italian development microbenchmark. No resource gate.",
                clocks=result)
