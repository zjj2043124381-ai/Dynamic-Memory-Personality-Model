"""R102 registered Fife comparisons. No row-level reports or school identifiers."""
from collections import Counter
from math import isfinite
from statistics import fmean

from research.round49.risk import assess
from research.round50.source import read
from research.round54.evaluate import summaries
from research.round59.panels import _contrast
from research.round66 import evaluate, meter
from . import model as m, replay

REG = "f83f8c60e2634799c06898ba365df50cf3a24bfe"
FIT = "f5fbabe47138bbdec720e69248cb70e486dc560b0fa47d938ce6d1bcde72ab30"
THRESHOLD = 5.7430939226519335
SEEDS = {"secondary": 102001, "primary": 102002}
EPS = 1e-14


def train(path):
    lock = meter.train(path, engine=m, registration=REG)
    if meter.fingerprint(lock) != FIT:
        raise ValueError("model or input drift")
    return lock


def _check_order(rows, frame, heads, pred, raw):
    total = len(rows)
    for k, (probs, debits) in pred.items():
        flipped = [r[:5]+[1-r[-1]] for r in rows]
        shuffle = [r[:5]+[rows[i-1][-1]] for i, r in enumerate(rows)]
        if any(m.predict(u, heads[k], k) != pred[k] for u in (frame, flipped, shuffle)):
            raise ValueError("target affected a forecast")
        back = m.predict(rows[::-1], heads[k], k)
        if back != (probs[::-1], debits[::-1]):
            raise ValueError("file order affected predictions or selection")
        if (len(probs) != total or len(debits) != total
                or any(not isfinite(x) or not .005 <= x <= .995 for x in probs)
                or raw[k] != [(x-r[-1])**2 for x, r in zip(probs, rows, strict=True)]):
            raise ValueError("prediction to worker mismatch")
    return dict.fromkeys(("mask", "flip", "rotate", "reverse"), total*len(pred))


def _metrics(a, fee, p, q, y):
    risks = m.risks(p, q, a, fee)
    return (max(risks) > 1e-12, risks[y] > 1e-12, max(0., risks[y]), max(0., *risks))


def _footprint(indices, rows, pred, paid, arm):
    data, costs = pred[arm]
    p, q = pred["logit"][0], pred["joint"][0]
    excess, worst, sub = [], [], []
    unsafe, actual, up, down, allocated = 0, 0, 0, 0, 0
    for i in indices:
        x = data[i]
        fee = m.PRICE*costs[i]
        a, b, c, d = _metrics(x, fee, p[i], q[i], rows[i][-1])
        up += x > p[i]+EPS
        down += x < p[i]-EPS
        unsafe += a
        actual += b
        allocated += costs[i]
        excess.append(c)
        worst.append(d)
        sub.append(i)
    contrasts = {}
    for ref in ("logit", "joint"):
        gap = [paid[arm][i]-paid[ref][i] for i in sub]
        fails = sum(max((data[i]-y)**2-(pred[ref][0][i]-y)**2 for y in (0, 1))
                    +m.PRICE*costs[i] > m.CAP+1e-12 for i in sub)
        contrasts[ref] = dict(harmed=sum(g > EPS for g in gap), helped=sum(g < -EPS for g in gap),
                              possible_breach=fails, realized_breach=sum(g > m.CAP+1e-12 for g in gap),
                              gap=summaries(gap), positive=summaries([max(0., d) for d in gap]))
    return dict(people=len(sub), allocated=allocated, up=up, down=down, unsafe=unsafe,
                actual=actual, realized_positive=summaries(excess), potential_positive=summaries(worst),
                anchors=contrasts)


def _subsets(rows, common, pred, paid):
    groups = {"shared": [i for i, c in enumerate(common) if c],
              "unshared": [i for i, c in enumerate(common) if not c]}
    if min(map(len, groups.values())) < 10:
        return dict(suppressed=True)
    return {k: _footprint(ids, rows, pred, paid, "repair") for k, ids in groups.items()}


def uniform(scores, sizes, rows):
    """Finite-population mean over every valid same-quota random roster."""
    expect = []
    for row, a, b in zip(rows, scores["unlimited"], scores["logit"], strict=True):
        n = sizes[row[0]]
        expect.append(((n//2)*a+(n-n//2)*b)/n)
    return dict(mean=fmean(expect), repair_minus_expected=fmean(scores["repair"])-fmean(expect))


def diagnostic(rows, heads, raw):
    m._validate(rows, "test")
    frame = [r[:5] for r in rows]
    pred = {k: m.predict(rows, heads[k], k) for k in m.ARMS}
    visibility = _check_order(rows, frame, heads, pred, raw)
    common = [v[-1] for v in m.features(frame, heads["logit"]["mu"], heads["logit"]["sd"])]
    independent = replay.compare(frame, heads, pred, common)
    paid = {k: [x+m.PRICE*d for x, d in zip(v, pred[k][1], strict=True)] for k, v in raw.items()}
    sizes = Counter(r[0] for r in rows)
    for name in m.GATED:
        actual = Counter(r[0] for r, d in zip(rows, pred[name][1], strict=True) if d)
        if any(actual[s] != (n if name == "unlimited" else n//2) for s, n in sizes.items()):
            raise ValueError("unequal roster")
    p, q = pred["logit"][0], pred["joint"][0]
    jobs = [m.proposal(a, b, 0.) for a, b in zip(p, q, strict=True)]
    conflicts = sum(job[-1] for job in jobs)
    free_conflicts = sum(m.interval(max(a, b))[0] > m.interval(min(a, b))[1]
                         for a, b in zip(p, q, strict=True))
    if free_conflicts > conflicts:
        raise ValueError("fee improved feasibility")
    notes = {k: _footprint(range(len(rows)), rows, pred, paid, k) for k in (*m.GATED, "logit", "joint")}
    if any(notes[k]["anchors"]["logit"]["possible_breach"] for k in m.GATED):
        raise ValueError("first-anchor projection failed")
    repair = notes["repair"]
    coverage = (min(repair["up"], repair["down"]) > 0
                and (repair["up"]+repair["down"])*20 >= len(rows))
    return paid, dict(checks=visibility, independent=independent, allocation=notes,
                      conflicts=conflicts, fee_flips=conflicts-free_conflicts,
                      repairable=sum(job[1] for job in jobs), coverage=coverage,
                      safe=not repair["unsafe"] and not repair["actual"],
                      overlap=_subsets(rows, common, pred, paid), uniform=uniform(paid, sizes, rows))


def comparisons(rows, paid, raw, passes, audit):
    names = m.ARMS[1:]
    arms = {k: summaries(v) for k, v in paid.items()}
    original = {k: summaries(v) for k, v in raw.items()}
    axes = {}
    for i, (name, seed) in enumerate(SEEDS.items()):
        schools = [r[i] for r in rows]
        bounds = assess(paid, schools, ["AB"[s % 2] for s in schools],
                        [("repair", k) for k in names], draws=2000, seed=seed)
        table = {}
        for k in names:
            gap = _contrast(paid["repair"], paid[k], schools)
            b = bounds["repair-"+k]
            tests = evaluate.criteria(gap, b, arms["repair"]["maximum"], arms[k]["maximum"])
            table[k] = dict(contrast=gap, bounds=b, tests=tests, passed=all(tests.values()))
        axes[name] = table
    gates = {}
    for k in names:
        raw_ok = original["repair"]["mean"] < original[k]["mean"]
        prediction = raw_ok and all(axis[k]["passed"] for axis in axes.values())
        joint = (prediction and passes[k] and audit["safe"] and audit["coverage"]
                 and audit["uniform"]["repair_minus_expected"] < 0)
        gates[k] = dict(raw=raw_ok, prediction=prediction, process=passes[k], joint=joint)
    return dict(arms=arms, original=original, axes=axes, gates=gates,
                joint=all(row["joint"] for row in gates.values()))


def analyze(path, lock, bill, digest=None):
    if meter.fingerprint(lock) != FIT:
        raise ValueError("incorrect program lock")
    meta, rows = read(path, "test")
    dev = read(path.parent/"dev", "dev")[1]
    if any({r[i] for r in rows} & {r[i] for r in dev} for i in range(3)):
        raise ValueError("school or person appears across partitions")
    if meta["counts"] != dict(scored=1349, schools=8, feeders=86, groups={"test": 1349}):
        raise ValueError("bad school support")
    passes, raw = meter.verify(path, bill, lock, engine=m, registration=REG, archived_digest=digest)
    paid, audit = diagnostic(rows, lock["models"]["1"], raw)
    return dict(status="PARTIAL", release="BLOCKED", counts=meta["counts"], seeds=SEEDS,
                audit=audit, **comparisons(rows, paid, raw, passes, audit))
