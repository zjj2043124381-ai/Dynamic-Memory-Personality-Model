"""Post-score R40 diagnostics. No new holdout, pricing or confirmatory test."""
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from dmpm.activation_cost import encode
from dmpm.matched_exit import DEN, POLICIES, PLANS, UNIT, WARM, clip, design
from .cost import run
from .evaluate import descriptive, validate
from .source import build


def null_paths():
    """Exact negative control with no predictability, base=.5, positive sign."""
    result = {}
    for name, pair in PLANS.items():
        loss = []
        for bits in product((0, 1), repeat=5):
            path = pair[sum(bits[:2]) <= 1]
            loss.append(sum((1-2*y)*Fraction(u, 500)+Fraction(u*u, 250000)
                            for y, u in zip(bits, path)))
        m = sum(loss)/32
        v = sum((z-m)**2 for z in loss)/32
        result[name] = dict(harmed=sum(z > 0 for z in loss), mean=float(m), variance=float(v))
    return result


def allocation(selected, a, b, base, count):
    """Conditional expectation under uniform reassignment of exactly count a plans."""
    n = len(base)
    if type(count) is not int or not 0 <= count <= n or n < 2:
        raise ValueError("unsupported allocation")
    if not np.count_nonzero(selected != b) <= count <= np.count_nonzero(selected == a):
        raise ValueError("selection violates quota")
    weight = count/n
    bad_a, bad_b, bad = [z-base > 1.e-14 for z in (a, b, selected)]
    if not np.all((selected == a) | (selected == b)):
        raise ValueError("selection outside pair")
    return dict(n=n, first_count=count, harmed=int(bad.sum()),
                both_bad=int((bad_a & bad_b).sum()), discordant=int((bad_a ^ bad_b).sum()),
                spared_on_discordant=int(((bad_a ^ bad_b) & ~bad).sum()),
                expected_harmed=float(weight*bad_a.sum()+(1-weight)*bad_b.sum()),
                loss_minus_random=float((selected-(weight*a+(1-weight)*b)).mean()),
                randomization_sd=float(np.std(a-b, ddof=1)*np.sqrt(weight*(1-weight)/n)))


def split_loss(h, coef, onset, sign, back):
    """Compare calibration and adaptive before, during and after the five steps.

    Switching here changes the baseline. No assertion that its movement is free.
    """
    sums = np.zeros(13)
    plan = PLANS["exit"][back]
    for t, x, _, batch in design(h):
        age = t-onset
        step = sign*plan[age]*UNIT/DEN if 0 <= age < 5 else 0.
        for cue, y in batch:
            row = x[cue]
            a = row[5]
            c = clip(a+sum(v*w for v, w in zip(row, coef)))/DEN
            z = clip(a)/DEN if age >= 0 else c
            q = 1/len(batch)
            sums[int(age >= 0)+int(age >= 5)] += q*((a-y)**2-(c-y)**2)
            if age < 0:
                sums[9+int(age >= -8)+int(age >= -4)] += q*((a-y)**2-(c-y)**2)
            if 0 <= age < 2:
                sums[12] += q*step*(2*(c-y)+step)
            sums[3:9] += q*np.array([(z-y)**2-(c-y)**2, (z+step-y)**2-(z-y)**2,
                                    (c+step-y)**2-(c-y)**2, 2*step*(z-c),
                                    abs(z-c), abs(z+step-c)])
    sums[:7] /= len(h)-WARM
    sums[9:12] /= len(h)-WARM
    if abs(sums[9:12].sum()-sums[0]) > 1.e-13:
        raise ArithmeticError("alert window")
    if abs(sums[4]-sums[5]-sums[6]) > 1.e-13:
        raise ArithmeticError("baseline by movement interaction")
    return sums


def diagnose(ledger, split, data):
    out, started, full = validate(ledger, split, data)
    rows = out["exit"][full]
    base = out["calibrated"][full, 0]
    adaptive = out["adaptive"][full, 0]
    counts = int((rows[:, 4] > 0).sum())
    ceiling = .032/rows[:, 1]
    parts = np.array([split_loss(data[i], ledger["exit"]["coef"], int(r[2]),
                                int(r[3]), bool(r[4] > 0))
                      for i, r in zip(np.flatnonzero(full), rows)])
    if (not np.allclose(parts[:, :3].sum(axis=1), adaptive-base, atol=1.e-13, rtol=0)
            or not np.allclose(parts[:, 5], rows[:, 0]-base, atol=1.e-13, rtol=0)
            or np.any(abs(parts[:, 5]) > ceiling+1.e-13)):
        raise ValueError("failed decomposition")
    schedules = {p: out[p][full, 0] for p in PLANS}
    # The model chooses the short plan, or defers the final step at a fixed dose.
    result = {p: allocation(schedules[p], schedules["short"], schedules[other], base, counts)
              for p, other in (("exit", "long"), ("timing", "gap"))}
    # Post hoc. Both actions issue the same third prediction. The first two
    # revealed excess losses alone decide whether the last pulse is delayed.
    keep = parts[:, 12] <= 0
    chosen = np.where(keep, schedules["short"], schedules["gap"])
    result["loss_trigger"] = dict(
        allocation=allocation(chosen, schedules["short"], schedules["gap"], base, int(keep.sum())),
        vs_calibration=descriptive(chosen, base))
    result["ceiling"] = dict(max_mean_gain=float(ceiling.mean()),
                            min_mean_gap=float((base-adaptive-ceiling).mean()),
                            beyond_repair=int((base-adaptive > ceiling+1.e-14).sum()))
    result["adaptive_minus_calibration"] = dict(zip(
        ("before", "during", "after"), parts[:, :3].mean(axis=0).tolist()))
    result["before_decomposition"] = dict(zip(
        ("earlier", "alert_first4", "alert_last4"), parts[:, 9:12].mean(axis=0).tolist()))
    result["alert_favored_adaptive"] = int((parts[:, 10:12].sum(axis=1) < -1.e-14).sum())
    switched = base+parts[:, 3]
    result["change_base"] = dict(
        switch_vs_calibration=descriptive(switched, base),
        pulse_vs_switch=descriptive(switched+parts[:, 4], switched),
        switch_L1=float(parts[:, 7].mean()), switch_plus_pulse_L1=float(parts[:, 8].mean()),
        interaction=float(parts[:, 6].mean()))
    result["weighted_exit_minus_adaptive"] = {
        name: float((out["exit"][mask, 0]-out["adaptive"][mask, 0]).sum()/len(started))
        for name, mask in (("active", started), ("inactive", ~started))}
    return result


def publish(data, ledger, target):
    results = {k: diagnose(ledger, k, data[k]) for k in ("test", "replication")}
    results.update(status="PARTIAL", release="BLOCKED", post_hoc=True, null32=null_paths())
    Path(target).write_bytes(encode(results)+b"\n")


def main(archive, target):
    with tempfile.TemporaryDirectory() as td:
        source = Path(td)/"input"
        build(archive, source)
        data = json.loads(source.read_bytes())["data"]
        publish(data, {p: run(data, p) for p in POLICIES}, target)


if __name__ == "__main__":
    main(*sys.argv[1:])
