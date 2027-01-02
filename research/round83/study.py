"""Locked R83 comparisons. Evaluate every held pupil, including singleton schools."""
from math import isfinite
from statistics import fmean

from research.round49.risk import assess
from research.round50.source import read
from research.round54.evaluate import summaries
from research.round59.panels import _contrast
from research.round66 import evaluate, meter
from . import model as m, replay

REG = "8da199e4e06ca11c93181b558019a56423795f46"
SEEDS = {"tutorial": 83001, "alevchem": 83002}
FIT = {
    "tutorial": "df6caf3867431c53e79ffde230cb588f8c80346f17641e77ed1c5e195d396cf9",
    "alevchem": "9a5420ea32570c837091ba980a73f4a1b49fec41a8007231f03428a378d15a65"
}
EPS = 1e-14


def fit(folder, panel):
    package = meter.train(folder, engine=m, registration=REG)
    if meter.fingerprint(package) != FIT[panel]:
        raise ValueError("training packet changed")
    return package


def _move(a, b):
    return int(a-b > EPS)-int(b-a > EPS)


def diagnostic(rows, table, scores):
    frame = [r[:4] for r in rows]
    v = {k:m.predict(rows, table[k], k) for k in m.ARMS}
    total = len(frame)
    for k in m.ARMS:
        if (m.predict(frame, table[k], k) != v[k] or
                m.predict([r[:4]+[1-r[4]] for r in rows], table[k], k) != v[k]):
            raise ValueError("test label visible")
        raw = [(a-r[4])**2 for a,r in zip(v[k], rows, strict=True)]
        if raw != scores[k] or any(not isfinite(x) or not 0 <= x <= 1 for x in v[k]):
            raise ValueError("inconsistent score")
    p, q = v["logit"], v["joint"]
    limits = [m.boundary(a,b) for a,b in zip(p,q,strict=True)]
    caps = [a for a,_,_ in limits]
    counts = sum(lo > hi for _,lo,hi in limits)
    confirm = replay.compare(frame, table, v, caps)
    if confirm["comparisons"] != total*len(m.ARMS):
        raise ValueError("failed coverage")
    decisions = {}
    for k in ("learned", "single", "dual", "midpoint", "joint"):
        up = [_move(a,b) for a,b in zip(v[k],p,strict=True)]
        raw = [_move(a,b) for a,b in zip(v["learned"],p,strict=True)]
        harms = [a-b for a,b in zip(scores[k],scores["logit"],strict=True)]
        regrets = [a-min(b,c) for a,b,c in zip(scores[k],scores["logit"],scores["joint"],strict=True)]
        fails, prospective = {}, {}
        for ref in ("logit","joint"):
            fails[ref] = sum(a-b > .008+1e-12 for a,b in zip(scores[k],scores[ref],strict=True))
            prospective[ref] = sum(max((a-y)**2-(b-y)**2 for y in (0,1)) > .008+1e-12
                                   for a,b in zip(v[k],v[ref],strict=True))
        decisions[k] = dict(up=up.count(1), down=up.count(-1), unchanged=up.count(0),
                            harmed=sum(x > EPS for x in harms), helped=sum(x < -EPS for x in harms),
                            neutral=sum(abs(x) <= EPS for x in harms),
                            forced=sum(a == 0 and b != 0 for a,b in zip(raw,up,strict=True)),
                            reversal=sum(a*b < 0 for a,b in zip(raw,up,strict=True)),
                            breaches=fails, prospective=prospective,
                            mean_excess_vs_better=fmean(regrets))
    if (decisions["dual"]["prospective"]["logit"] or
            decisions["single"]["prospective"]["logit"]):
        raise ValueError("first-anchor projection failure")
    return dict(people=total, masked_flipped=total*len(m.ARMS), replay=confirm,
                decisions=decisions, required=summaries(caps), infeasible=counts)


def analyze(panel, path, lock, bill, digest=None):
    if panel not in SEEDS or meter.fingerprint(lock) != FIT[panel]:
        raise ValueError("unregistered panel or parameters")
    meta, rows = read(path,"test")
    train = read(path.parent/"dev","dev")[1]
    if ({r[0] for r in rows} & {r[0] for r in train} or
            {r[1] for r in rows} & {r[1] for r in train}):
        raise ValueError("overlapping training set")
    passed, scores = meter.verify(path, bill, lock, engine=m, registration=REG,
                                  archived_digest=digest)
    audit = diagnostic(rows, lock["models"]["1"], scores)
    counts = audit["decisions"]["dual"]
    coverage = (min(counts["up"],counts["down"]) > 0
                and 20*(counts["up"]+counts["down"]) >= len(rows))
    safe = (not audit["infeasible"] and not any(counts["breaches"].values())
            and not any(counts["prospective"].values()))
    schools = [r[0] for r in rows]
    if len(rows) != meta["counts"]["scored"] or len(set(schools)) != meta["counts"]["schools"]:
        raise ValueError("incomplete school sample")
    arms = {a:summaries(x) for a,x in scores.items()}
    primary, *ref = m.ARMS
    bounds = assess(scores, schools, ["AB"[s % 2] for s in schools],
                    [(primary,k) for k in ref], draws=2000, seed=SEEDS[panel])
    gates = {}
    for k in ref:
        contrast = _contrast(scores[primary], scores[k], schools)
        boundary = bounds[primary+"-"+k]
        tests = evaluate.criteria(contrast, boundary, arms[primary]["maximum"], arms[k]["maximum"])
        prediction = all(tests.values())
        gates[k] = dict(contrast=contrast,bounds=boundary,tests=tests,
                        prediction=prediction,process=passed[k],
                        joint=prediction and passed[k] and coverage and safe)
    return dict(counts=meta["counts"], seed=SEEDS[panel], arms=arms, gates=gates, audit=audit,
                safe=safe, coverage=coverage, joint=all(v["joint"] for v in gates.values()))


def combine(panels):
    if set(panels) != set(SEEDS):
        raise ValueError("cannot omit a panel")
    return dict(status="PARTIAL", release="BLOCKED", panels=panels,
                joint=all(v["joint"] for v in panels.values()))
