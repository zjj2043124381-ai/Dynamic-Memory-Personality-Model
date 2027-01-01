"""Frozen R41 evaluation. Publish aggregate diagnostics only."""
from __future__ import annotations

import json
from math import log, sqrt
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
import psutil

from dmpm.activation_cost import encode
from dmpm.early_value import NEW, GATE, POLICIES, LIMIT, WARM, forecast
from dmpm.matched_exit import Clock
from dmpm.person_risk import paired_risk, cvar95
from research.round39.evaluate import scenarios
from research.round39.source import SHA
from .source import prepare, compress, decode
from .cost import PANELS, score, measure
from .development import fit40

PROTOCOL = "9167a4ce328b7efc76ba264f7df3c868855a12b3"


def confirmation(history):
    """First R40 entry. No exposure to future observations during replay."""
    clock = Clock("exit")
    prefix = [0.]
    pos = num = 0
    for t, (a, b, c, d) in enumerate(history):
        if t >= 30:
            recent = history[t-8:t]
            w = 1+sum(x+z for x, _, z, _ in recent)
            n = 2+sum(y+k for _, y, _, k in recent)
            x = [0., (pos+1)*10000//(num+2)/10000, 0., w*10000//n/10000,
                 0., 0., (prefix[-1]-prefix[-5])/4]
            if clock.step(t, prefix, x):
                return t
        pos += a+c
        num += b+d
        prefix.append(prefix[-1]+(a+c)/(b+d))
    return None


def warning_counts(trace, onset):
    """Rows = silent/alarm. Columns = no confirmation, confirmation, censored."""
    result = [[0]*3 for _ in range(2)]
    for t, row in enumerate(trace, WARM):
        if t < 30:
            continue
        if onset is not None and t >= onset:
            break
        flag = int(abs(row[5]) >= .04)
        known_hit = onset is not None and onset <= t+4
        col = 1 if known_hit else (0 if t+4 < len(trace)+WARM else 2)
        result[flag][col] += 1
    return result


def harm_delta(safe, dense, base):
    a, b = safe-base > 1.e-14, dense-base > 1.e-14
    d = float(a.mean()-b.mean())
    e = sqrt(2*log(4/.05)/len(a))
    return dict(new=int((a & ~b).sum()), spared=int((b & ~a).sum()),
                difference=d, joint=[max(-1., d-e), min(1., d+e)])


def compare(scores, seed):
    if set(scores) != set(POLICIES):
        raise ValueError("policy set")
    x = np.column_stack([scores[p] for p in POLICIES])
    if x.shape != (6000, len(POLICIES)) or not np.isfinite(x).all():
        raise ValueError("incomplete holdout")
    risk = paired_risk(x, POLICIES, seed=seed, draws=2000, alpha=.025)
    def passes(p):
        z = risk["contrasts"][p]
        bounds = [z[k]["bootstrap_simultaneous"] for k in
                  ("mean_harm", "delta_cvar95", "cvar95_harm")]
        return (all(v is not None for v in bounds) and bounds[0][1] < 0
                and bounds[1][1] <= .001 and bounds[2][1] <= .01)
    return risk, {k: passes(k) for k in GATE}


def diagnostics(raw, scores):
    bins = {p: [[0, 0., 0.] for _ in range(10)] for p in NEW}
    decisions = {p: [[0, 0., 0., 0] for _ in range(3)] for p in ("safe", "value")}
    batches = events = confirmations = accounts = 0
    counts = np.zeros((2, 3), dtype=int)
    active = {p: [] for p in decisions}
    peak = movement = 0.
    for i, h in enumerate(decode(raw)):
        accounts += 1
        batches += len(h)-WARM
        events += sum(b+d for _, b, _, d in h[WARM:])
        at = confirmation(h)
        confirmations += at is not None
        for p in NEW:
            trace = []
            score_p = forecast(h, p, trace)
            if abs(score_p-scores[p][i]) > 1.e-13:
                raise ValueError("mismatched account replay")
            moves = 0
            if p == "safe":
                counts += warning_counts(trace, at)
                if abs(trace[-1][4]-(len(h)-WARM)*(score_p-scores["anchor"][i])) > 1.e-12:
                    raise ValueError("wrong debt")
            for pred, y, base, gain, debt, _ in trace:
                bucket = bins[p][int(10*pred)]
                bucket[0] += 1
                bucket[1] += pred
                bucket[2] += y
                if p == "safe":
                    peak = max(peak, debt)
                    movement += abs(pred-base)
                if p in decisions and pred != base:
                    moves += 1
                    real = (base-pred)*(base+pred-2*y)
                    z = decisions[p][int(gain >= .001)+int(gain >= .005)]
                    z[0] += 1
                    z[1] += gain
                    z[2] += real
                    z[3] += real <= 0
            if p in decisions:
                active[p].append(moves > 0)
    if accounts != 6000 or peak > LIMIT+1.e-12:
        raise ValueError("support or cap")
    calibration = {}
    for p, groups in bins.items():
        calibration[p] = dict(bias=sum(x-y for n, x, y in groups)/batches,
                              ece=sum(abs(x-y) for n, x, y in groups)/batches,
                              bins=groups)
    base = scores["anchor"]
    choices = {}
    for p, rows in decisions.items():
        n, pred, actual, losses = map(sum, zip(*rows))
        if n == 0:
            raise ValueError("no decisions")
        choices[p] = dict(people=sum(active[p]), moves=n, predicted=pred/n,
                          realized=actual/n, nonpositive=losses, gain_bins=rows)
    common = np.logical_and(active["safe"], active["value"])
    harm = {}
    for subset, mask in (("all", np.ones(accounts, bool)), ("common", common)):
        harm[subset] = {"n": int(mask.sum())}
        for p in NEW:
            diff = (scores[p]-base)[mask]
            harm[subset][p] = dict(harmed=int((diff > 1.e-14).sum()),
                                   helped=int((diff < -1.e-14).sum()),
                                   delta=float(diff.mean()), tail=float(cvar95(diff)))
    return dict(batches=batches, events=events, alarms=counts.tolist(), onset_people=confirmations,
                calibration=calibration, decisions=choices, versus_anchor=harm,
                peak_cumulative=peak, mean_total_movement=movement/accounts)


def simulate():
    out = {}
    for key, paths in scenarios(seed=41003):
        by_policy = {p: [] for p in NEW}
        warning = []
        for history in paths:
            h = [compress(batch) for batch in history]
            trace = []
            for p in NEW:
                by_policy[p].append(forecast(h, p, trace if p == "safe" else None))
            warning.append([int(abs(z[5]) >= .04) for z in trace])
        a = np.asarray(warning)
        out[key] = dict(alarms_t50_53=int(a[:, 40:44].sum()),
                        alarms_t70_73=int(a[:, 60:64].sum()), arms={})
        for p, values in by_policy.items():
            delta = np.asarray(values)-by_policy["anchor"]
            out[key]["arms"][p] = dict(mean=float(np.mean(values)), delta=float(delta.mean()),
                                        harmed=int((delta > 1.e-14).sum()), tail=float(cvar95(delta)))
    return out


def report(folder, ledger):
    result = dict(status="PARTIAL", release="BLOCKED", lifecycle="BLOCKED", sha256=SHA,
                  protocol=PROTOCOL, simulation=simulate(), system=platform.system(),
                  python=platform.python_version(), numpy=np.__version__, psutil=psutil.__version__)
    if set(ledger) != set(POLICIES) or any(set(v) != set(PANELS) for v in ledger.values()):
        raise ValueError("wrong coverage")
    for i, k in enumerate(PANELS):
        x = {p: np.asarray(row[k], dtype=float) for p, row in ledger.items()}
        risk, gates = compare(x, 41001+i)
        harm = harm_delta(x["safe"], x["dense"], x["anchor"])
        diag = diagnostics((Path(folder)/k).read_bytes(), x)
        result[k] = dict(risk=risk, gates=gates, harm=harm, diagnostics=diag,
                         scientific_pass=all(gates.values()) and harm["joint"][1] < 0)
    return result


def main(archive, output, *options):
    if options not in ((), ("--replay",)):
        raise ValueError("archive output [--replay]")
    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        prepare(archive, folder)
        coef = fit40(folder)
        (Path(folder)/"coef").write_bytes(encode(coef))
        if options:
            raw = {p: (Path(folder)/p).read_bytes() for p in PANELS}
            ledger = {p: score(raw, p, coef) for p in POLICIES}
        else:
            ledger, budget = measure(folder)
            (out/"budget.json").write_bytes(encode(budget)+b"\n")
        (out/"results.json").write_bytes(encode(report(folder, ledger))+b"\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
