"""R67 exploratory, low-cost anonymous retrieval. PARTIAL / BLOCKED.

The R66 trusted projection and school/topic split do not change. A pupil's
2023 history is read once per arm. All 2024 answers remain hidden until
scoring. The candidate uses one fitted head, with a cheap coarse reference
constructed from its visible-key intercepts. No target feedback, person or
booklet IDs, sequence position, final test length or new-topic identity.

Italy was used for development. The direction of shrinkage was selected
after checking both development folds. The exploratory comparison included
the symmetric correction, downward-only with and without sparse closure,
a constant -.004 correction, sparse-only, all exact channels off, R66,
coarse and equal fine/coarse. No retuning by destination. The cap is on the
combined change per prediction, not a cumulative individual safety bound.
"""
from collections import defaultdict
from math import exp, fsum
from statistics import fmean
from typing import NamedTuple

from research.round66 import anonymous as m
from research.round66.ablate import _compare


ARMS = ("selective", "memory", "off", "mix", "logit", "sparse", "shift", "mix_cap", "pooled")
MIX = ("mix", "mix_cap")
CAPPED = ("selective", "mix_cap", "sparse", "shift")
SHORT, CAP = 4, .004
prepare = m.prepare
split = m.split


def _collapse(key):
    return (key[0], key[1], m.OOV, 0)


def _coarse_train(packet):
    """Project cognition to zero on already-permitted observations only."""
    rows = []
    for school, person, part, old, target in packet["rows"]:
        waves = [[[_collapse(m._key(key)), y] for key, y in wave] for wave in (old, target)]
        rows.append([school, person, part, *waves])
    return dict(packet, rows=rows)


def fit(data, arm=None):
    """One private R66 packet or raw R63 development set. No overseas fitting.

    A full-process worker refits both heads for either mixture. Only training
    all arms together for the lock shares models. Charge compilation at serve
    and refit time, including the candidate's domain offset construction.
    """
    if arm is not None and arm not in ARMS:
        raise ValueError("unknown R67 arm")
    packet = m._packet(data, True)
    cache = {}

    def get(key):
        if key not in cache:
            if key == "coarse":
                cache[key] = m.fit(_coarse_train(packet), "memory")
            else:
                cache[key] = m.fit(packet, key)
        return cache[key]

    def train(name):
        result = dict(arm=name, fine=get(_source(name)))
        if name in MIX:
            result["coarse"] = get("coarse")
        return result

    return {a: train(a) for a in ARMS} if arm is None else train(arm)


def _source(arm):
    return arm if arm in ("logit", "pooled") else "memory"


def subset(model, arm):
    if arm not in ARMS or model[arm]["arm"] != arm:
        raise ValueError("missing or invalid R67 arm")
    return model[arm]


class Compiled(NamedTuple):
    arm: str
    fine: m.Compiled
    coarse: m.Compiled | None
    lookup: dict


def compile_model(model, arm="selective"):
    """Every fitted alias has equal mass within its subject-domain cell."""
    if arm not in ARMS:
        raise ValueError("unknown R67 arm")
    if "arm" not in model:
        model = subset(model, arm)
    if model["arm"] != arm or ("coarse" in model) != (arm in MIX):
        raise ValueError("wrong predictor or auxiliary teacher")
    fine = m.compile_model(model["fine"], _source(arm))
    coarse = m.compile_model(model["coarse"]) if arm in MIX else None
    lookup = {}
    if arm == "selective":
        groups = defaultdict(list)
        for key, intercept in fine.offsets.items():
            groups[key[:2]].append(intercept)
        centers = {k: fmean(value) for k, value in groups.items()}
        lookup = {k: (v, .25*(centers[k[:2]]-v)) for k, v in fine.offsets.items()}
    return Compiled(arm, fine, coarse, lookup)


def _stats(counts, head, use_exact=True):
    """Match R66 summation order, coalescing repeated aliases before update."""
    stats = {}
    for key in sorted(counts):
        n, hits = counts[key]
        err = hits - n*head.prior.get(key, .5)
        cells = m._channels(key, head.arm)
        for name in cells if use_exact else cells[:-1]:
            if name == key:
                stats[key] = (n, err, n >= 2 and hits in (0, n))
            else:
                cell = stats.setdefault(name, [0, 0., False])
                cell[0] += n
                cell[1] += err
    return stats


def _history(history, compiled):
    n, counts = 0, {}
    for key, y in history:
        cell = counts.setdefault(m._key(key), [0, 0])
        cell[0] += 1
        cell[1] += m._binary(y)
        n += 1
    fine = _stats(counts, compiled.fine, compiled.arm != "off")
    coarse = None
    if compiled.coarse is not None and (compiled.arm == "mix" or n > SHORT):
        broad = {}
        for k, (total, hits) in counts.items():
            row = broad.setdefault(_collapse(k), [0, 0])
            row[0] += total
            row[1] += hits
        coarse = _stats(broad, compiled.coarse)
    return n, fine, coarse


def _reduce(state, key, head, *, off=False, lookup=None):
    """One state lookup per active channel. Preserve the R66 rounding path."""
    cells = m._channels(key, head.arm)
    terms = []
    for i, cell in enumerate(cells[:-1] if off else cells):
        n, err, agree = state.get(cell, (0, 0., False))
        terms.append((err/(n+m.SHRINK[i]))*head.beta[i])
    logit = head.arm == "logit"
    if lookup:
        intercept, delta = lookup.get(key, (.5, 0.))
    else:
        intercept, delta = head.offsets.get(key, 0. if logit else .5), 0.
    return intercept, terms, agree, delta


def _clip(p):
    return min(.99, max(.01, p))


def _prob(intercept, terms, logit=False):
    p = intercept + fsum(terms)
    if logit:
        p = 1/(1+exp(-min(25., max(-25., p))))
    return _clip(p)


def _predict(summary, key, compiled):
    n, fine, coarse = summary
    arm = compiled.arm
    intercept, terms, agree, delta = _reduce(fine, key, compiled.fine, off=arm == "off",
                                                lookup=compiled.lookup)
    anchor = _prob(intercept, terms, arm == "logit")
    if arm not in CAPPED and arm != "mix":
        return anchor
    if arm in CAPPED and n <= SHORT:
        return anchor
    if arm in MIX:
        other = _prob(*_reduce(coarse, _collapse(key), compiled.coarse)[:2])
        proposal = .5*(anchor+other)
        if arm == "mix":
            return proposal
    elif arm == "shift":
        proposal = anchor-CAP
    else:
        # Shut only the direct exact-key residual. The same old observations
        # still contribute to broader aggregates. Agreement is not evidence
        # that the observations are statistically independent.
        proposal = anchor if agree else _prob(intercept, terms[:-1])
        if arm == "selective":
            proposal += delta
    return _clip(min(anchor+CAP, max(anchor-CAP, proposal)))


def forecasts(row, compiled):
    """One projected history, then an iterator of keys without answer access."""
    summary = _history(row[3], compiled)
    for event in row[4]:
        yield _predict(summary, m._key(event[0]), compiled)


def losses(data, model, arm="selective"):
    """One private equal-weight Brier value per eligible pupil. R54 worker API."""
    packet = m._packet(data, False)
    compiled = compile_model(model, arm)
    return [fmean((p-m._binary(event[1]))**2
                  for p, event in zip(forecasts(row, compiled), row[4], strict=True))
            for row in packet["rows"]]


def report(data, model):
    """Aggregate post-score diagnostics. Only R50 process meters test costs.

    Split events by the focal person's exact-key history. A person can enter
    multiple strata, once per stratum. All comparisons are paired within
    each panel. The event-level cap does not cap cumulative loss at .008.
    """
    packet = m._packet(data, False)
    heads = {a: compile_model(model, a) for a in ARMS}
    panels = {key: [] for key in ("all", "short", "cold", "none", "single", "agree", "conflict")}
    counts = defaultdict(int)
    directional, max_move = {"up": 0, "down": 0, "unchanged": 0}, 0.
    for row in packet["rows"]:
        prior = defaultdict(list)
        for k, v in row[3]:
            prior[tuple(k)].append(v)
        series = {a: list(forecasts(row, head)) for a, head in heads.items()}
        own = defaultdict(list)
        n = len(row[3])
        for j, (key, y) in enumerate(row[4]):
            old = prior[tuple(key)]
            which = ("none" if not old else "single" if len(old) == 1
                     else "agree" if min(old) == max(old) else "conflict")
            observed = {a: (p[j]-m._binary(y))**2 for a, p in series.items()}
            names = ["all", which]
            if n <= SHORT:
                names.append("short")
            if n == 0:
                names.append("cold")
            for name in names:
                own[name].append(observed)
                counts[name] += 1
            for a in CAPPED:
                move = series[a][j]-series["memory"][j]
                if abs(move) > CAP+1e-15 or (n <= SHORT and move):
                    raise ValueError("exceeded the pointwise intervention boundary")
            move = series["selective"][j]-series["memory"][j]
            max_move = max(max_move, abs(move))
            directional["up" if move > 0 else "down" if move < 0 else "unchanged"] += 1
        for k, values in own.items():
            panels[k].append({a: fmean(v[a] for v in values) for a in ARMS})

    return dict(status="PARTIAL", release="BLOCKED", process_cost_tested=False,
                helped="selective lower by more than 1e-14",
                gain="comparator minus selective Brier",
                paired_tail5="worst 5% selective minus comparator",
                directions=directional, max_move=max_move, panels={
                    name: dict(people=len(rows), forecasts=counts[name],
                               contrasts={a: _compare([(v["selective"], v[a]) for v in rows])
                                          for a in ARMS[1:]})
                    for name, rows in panels.items()})


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
