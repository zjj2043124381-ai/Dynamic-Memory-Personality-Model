"""R65 early distillation, exploratory Italian development only.

One new design with no search. The predecessor inspected 54 student settings
and six early substitutions. Its favorable first-eight teacher replay motivated
the horizon here, so neither development fold is an independent confirmation.
Fit a soft residual to the R63 teacher on the fit schools' first eight steps.
The student, teacher and projection train on the same fit pupils, in sample.
At serving time only the hard switch and teacher arm need the teacher.

Success would require lower prefix teacher MSE, mean Brier, harm count and
paired tail than plain student overall and for short histories, with no cold
mean regression. Require paired tail <= .01 and fewer than half harmed vs
teacher. A faster service path alone cannot pass a two-phase cost gate.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import islice, tee
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns
from typing import NamedTuple

from dmpm import transfer_memory as ref
from dmpm.activation_cost import encode
from research.round64 import compact
from . import fast

ARMS = ("base", "student", "teacher", "hard")
STEPS = 8


class Compiled(NamedTuple):
    arm: str
    student: fast.Compiled | None
    teacher: compact.Compiled | None
    curve: tuple | None


def _projection(data, student, teacher):
    """Three ridge features and a regularized intercept per item.

    Regress teacher minus student, not the observed binary answer. x is
    displacement from the question intercept, u its centered difficulty.
    The x²u term permits an asymmetric correction at probability extremes.
    """
    import numpy as np

    s = fast.compile_model(data["items"], student)
    t = compact.compile_model(data["items"], teacher)
    rows = []
    for row in data["rows"]:
        early = []
        stream = zip(fast.forecasts(row, s), compact.base_forecasts(row, t), row[4], strict=True)
        for p, q, event in islice(stream, STEPS):
            j = event[0]
            anchor = s.catalog[j][3]
            x, u = p-anchor, 1-2*anchor
            early.append((j, x, x*u*u, x*x*u, q-p))
        weight = 1/len(early)
        rows.extend((*r, weight) for r in early)
    values = np.asarray(rows)
    index = values[:, 0].astype(int)
    matrix, target, weight = values[:, 1:4], values[:, 4], values[:, 5]

    def by_item(v):
        return np.bincount(index, weights=v*weight, minlength=len(s.catalog))

    mass = by_item(1.) + fast.ANCHOR
    means = np.column_stack([by_item(col) for col in matrix.T])
    residual = by_item(target)
    gram = matrix.T@(weight[:, None]*matrix) + fast.RIDGE*np.eye(3)
    gram -= means.T@(means/mass[:, None])
    rhs = matrix.T@(weight*target) - means.T@(residual/mass)
    slopes = np.linalg.solve(gram, rhs)
    return [((residual-means@slopes)/mass).tolist(), slopes.tolist()]


def fit(data, arm="base", *, timing=None):
    """Fit each arm independently. base is the distilled student."""
    if arm not in ARMS or any(r[2] not in ("fit", "first", "recover") for r in data["rows"]):
        raise ValueError("arm or development split")
    train = dict(rows=[r for r in data["rows"] if r[2] == "fit"], items=data["items"])
    if not train["rows"] or any(not isinstance(r[4], (list, tuple)) or not r[4]
                                for r in train["rows"]):
        raise ValueError("need replayable scored fit paths")
    t0 = perf_counter_ns()
    teacher = None if arm == "student" else ref.fit(train, "base")
    t1 = perf_counter_ns()
    student = None if arm == "teacher" else fast.fit(train)
    t2 = perf_counter_ns()
    model = dict(student if student is not None else teacher, arm=arm)
    if arm in ("base", "hard"):
        if student["mean"] != teacher["mean"]:
            raise ValueError("mismatched fit priors")
        if arm == "hard":
            model["base"] = teacher["base"]
        else:
            model["early"] = _projection(train, student, teacher)
    if timing is not None:
        timing.update(teacher_fit_ns=t1-t0 if teacher is not None else 0,
                      student_fit_ns=t2-t1 if student is not None else 0,
                      projection_ns=perf_counter_ns()-t2 if arm == "base" else 0)
    return model


def compile_model(items, model):
    arm = model["arm"]
    if arm not in ARMS or model["frozen"] is not False:
        raise ValueError("arm or clock")
    student = None if arm == "teacher" else fast.compile_model(items, model)
    teacher = compact.compile_model(items, model) if arm in ("teacher", "hard") else None
    curve = None
    if arm == "base":
        intercepts, (a, b, c) = model["early"]
        if any(type(x) not in (int, float) or not isfinite(x)
               for x in (*intercepts, a, b, c)):
            raise ValueError("invalid projection")
        curve = []
        for offset, (_, _, _, h, _) in zip(intercepts, student.catalog, strict=True):
            u = 1-2*h
            curve.append((offset, h, a+b*u*u, c*u))
        curve = tuple(curve)
    return Compiled(arm, student, teacher, curve)


def _prefix(row, compiled):
    # Hard switch advances both states during the prefix. The distilled arm
    # needs only a second view of the current item index. Lists are shared.
    past, future = row[3], row[4]
    hard = compiled.arm == "hard"
    if hard and type(past) not in (tuple, list):
        past, old = tee(past)
    else:
        old = past
    if type(future) in (tuple, list):
        other = iter(future)
    else:
        future, other = tee(future)
    student = fast.forecasts((None, None, None, past, future), compiled.student)
    if hard:
        other = compact.base_forecasts((None, None, None, old, other), compiled.teacher)
    for _ in range(STEPS):
        p = next(student, None)
        if p is None:
            return
        if hard:
            yield next(other)
        else:
            offset, h, linear, quadratic = compiled.curve[next(other)[0]]
            x = p-h
            q = p + offset + x*(linear + quadratic*x)
            yield min(.99, max(.01, q))
    del other
    yield from student


def forecasts(row, compiled):
    if compiled.arm == "student":
        return fast.forecasts(row, compiled.student)
    if compiled.arm == "teacher":
        return compact.base_forecasts(row, compiled.teacher)
    return _prefix(row, compiled)


def losses(data, model, arm=None):
    if arm is not None and arm != model["arm"]:
        raise ValueError("arm mismatch")
    compiled = compile_model(data["items"], model)
    return [fmean((p-event[1])**2 for p, event in zip(forecasts(row, compiled),
                                                       row[4], strict=True))
            for row in data["rows"]]


def _tail(values):
    ordered = sorted(values, reverse=True)
    n, rest = divmod(len(values), 20)
    return (20*sum(ordered[:n])+rest*ordered[n])/len(values)


def _alignment(student, teacher, projected, events):
    """Post hoc square-loss identity over every event with equal pupil weight.

    Positive net is a saving. The teacher term measures imitation alignment,
    the realized term measures alignment with the observed outcome. Unlike
    prefix MSE this uses the full sequence as the denominator.
    """
    size, square, imitation, realized = 0, 0., 0., 0.
    for s, t, p, event in zip(student, teacher, projected, events, strict=True):
        size += 1
        delta = p-s
        square += delta*delta
        imitation += 2*delta*(t-s)
        realized += 2*delta*(event[1]-s)
    return (square/size, imitation/size, realized/size,
            (imitation-square)/size, (realized-square)/size)


def _panel(rows, compiled):
    alignment = []
    metrics = {a: [] for a in ARMS}
    for row in rows:
        values = {a: list(forecasts(row, m)) for a, m in compiled.items()}
        teacher, student = values["teacher"], values["student"]
        if (values["hard"] != teacher[:STEPS]+student[STEPS:]
                or values["base"][STEPS:] != student[STEPS:]):
            raise ValueError("cutoff drift")
        alignment.append(_alignment(student, teacher, values["base"], row[4]))
        for name, ps in values.items():
            brier = fmean((p-event[1])**2 for p, event in zip(ps, row[4], strict=True))
            mse = fmean((p-q)**2 for p, q in zip(ps[:STEPS], teacher[:STEPS], strict=True))
            metrics[name].append((brier, mse))

    def group(ix):
        result = {}
        for name, scores in metrics.items():
            brier = [scores[i][0] for i in ix]
            gap = [scores[i][0]-metrics["teacher"][i][0] for i in ix]
            result[name] = dict(brier=fmean(brier), tail5=_tail(brier),
                                teacher_mse=fmean(scores[i][1] for i in ix),
                                paired_tail5=_tail(gap), harmed=sum(g > 0 for g in gap))
        d, s = result["base"], result["student"]
        win = (all(d[k] < s[k] for k in ("teacher_mse", "brier", "harmed", "paired_tail5"))
               and d["paired_tail5"] <= .01 and 2*d["harmed"] < len(ix))
        samples = [alignment[i] for i in ix]
        cost, imprint, realized, saved, gain = zip(*samples, strict=True)
        diagnostic = dict(square=fmean(cost), toward_teacher=fmean(imprint),
                          toward_outcome=fmean(realized), imitation_gain=fmean(saved),
                          brier_gain=fmean(gain), closer=sum(x > 0 for x in saved),
                          closer_but_worse=sum(x > 0 and y < 0 for x, y in zip(saved, gain)),
                          worse=sum(y < 0 for y in gain))
        return dict(n=len(ix), arms=result, clears=win, alignment=diagnostic)

    return dict(all=group(range(len(rows))),
                short=group([i for i, r in enumerate(rows) if len(r[3]) <= 4]),
                cold=group([i for i, r in enumerate(rows) if not r[3]]))


def development(folder, *, timed=False):
    """Italy only. Optional paired diagnostics exclude startup, RSS and fsync."""
    root = Path(folder)
    manifest = json.loads((root/"manifest").read_bytes())
    if manifest["stage"] != "dev" or manifest["sha256"] != fast.ITALY:
        raise ValueError("Italian development packet only")

    def load():
        raw = (root/"blocks").read_bytes()
        if sha256(raw).hexdigest() != fast.ITALY:
            raise ValueError("source drift")
        return json.loads(raw)

    data = load()
    params = {a: encode(fit(data, a)) for a in ARMS}
    compiled = {a: compile_model(data["items"], json.loads(body)) for a, body in params.items()}
    rows = [r for r in data["rows"] if r[2] != "fit"]
    analysis = _panel(rows, compiled)
    cold = analysis["cold"]["arms"]
    clears = (analysis["all"]["clears"] and analysis["short"]["clears"]
              and cold["base"]["brier"] <= cold["student"]["brier"])
    result = dict(status="PARTIAL", release="BLOCKED", projection_candidates=1,
                  horizon=STEPS, panels=analysis, development_gate=clears,
                  hashes={a: sha256(v).hexdigest() for a, v in params.items()})
    if timed:
        wall, fingerprints = {}, {}
        for phase in ("serve", "full"):
            runs = {a: [] for a in ARMS}
            for trial in range(4):
                for name in ARMS[trial:]+ARMS[:trial]:
                    counts = {}
                    t0 = perf_counter_ns()
                    packet = load()
                    trained = (fit(packet, name, timing=counts) if phase == "full" else
                               json.loads(params[name]))
                    t1 = perf_counter_ns()
                    body = encode(losses(packet, trained, name))
                    end = perf_counter_ns()
                    signature = sha256(body).hexdigest()
                    if (encode(trained) != params[name] or
                            fingerprints.setdefault(name, signature) != signature):
                        raise ValueError("timed fit or score drift")
                    counts.update(service_ns=end-t1, total_ns=end-t0)
                    runs[name].append(counts)
                    del body, packet, trained
            wall[phase] = {a: dict(runs=v, medians={k: median(r[k] for r in v) for k in v[0]})
                           for a, v in runs.items()}
        result["timing"] = wall
    return result
