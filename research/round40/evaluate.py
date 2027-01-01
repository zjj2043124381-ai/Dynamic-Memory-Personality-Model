"""Frozen exit contrasts and bounded decision diagnostics. No personal exports."""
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
from dmpm.matched_exit import (CONTROLS, PLANS, POLICIES, WARM, UNIT, DEN,
                                account, design, clip)
from dmpm.person_risk import paired_risk, cvar95
from research.round39.evaluate import scenarios
from research.round39.source import SHA
from .cost import run, timed
from .source import build

PROTOCOL = "3f153ea6c40e3e4d928322222a507fd994671133"
SCHEDULES = tuple(PLANS)
PANELS = (("exit", "short", "long", "inverse", "calibrated"),
          ("timing", "short", "gap"), ("exit", *CONTROLS))


def validate(ledger, split, data):
    if set(ledger) != set(POLICIES):
        raise ValueError("missing policy")
    co = ledger["calibrated"]["coef"]
    if len(co) != 11 or any(ledger[p]["coef"] != co for p in PLANS):
        raise ValueError("fit mismatch")
    n = np.array([len(h)-WARM for h in data])
    out = {}
    for p in POLICIES:
        a = np.asarray(ledger[p][split], dtype=float)
        if (a.shape != (len(n), 12) or not np.isfinite(a).all()
                or np.any((a[:, 0] < 0) | (a[:, 0] > 1)) or not np.array_equal(a[:, 1], n)):
            raise ValueError("incomplete or invalid panel")
        out[p] = a
    for p in CONTROLS:
        a = out[p]
        if (np.any(a[:, 7] != n) or np.any(a[:, 2] != -1)
                or np.any(a[:, [3, 4, 5, 6, 8, 9, 10, 11]] != 0)):
            raise ValueError("control accounting")
    for p in PLANS:
        if not np.array_equal(out[p][:, 1:10], np.rint(out[p][:, 1:10])):
            raise ValueError("fractional ledger")
    ref = out["exit"]
    start = ref[:, 2]
    started = start >= 0
    length = np.where(started, np.minimum(5, n+WARM-start), 0)
    if (not np.all((start == -1) | (start >= 30)) or np.any(length[started] < 1)
            or np.any(abs(ref[:, 3]) != started)
            or np.any(abs(ref[:, 4]) != (length >= 3))):
        raise ValueError("invalid start")
    full = length == 5
    for p in SCHEDULES:
        a = out[p]
        if (not np.array_equal(a[:, [2, 3, 4, 7, 8, 9]], ref[:, [2, 3, 4, 7, 8, 9]])
                or np.any(a[:, 7] != n+(length >= 3)) or np.any(a[:, 9])):
            raise ValueError("entry, flag or tariff mismatch")
        for row, k in zip(a, length):
            ticks = PLANS[p][int(row[4] > 0)][:int(k)]
            if row[5] != sum(map(abs, ticks)) or row[6] != sum(v*v for v in ticks):
                raise ValueError("unmatched movement")
        if not np.all(a[full, 5:7] == [8, 20]):
            raise ValueError("complete movement constraint")
        if not np.allclose(a[:, 11]*n, a[:, 6]*(UNIT/DEN)**2, atol=1e-13, rtol=0):
            raise ValueError("quadratic cost")
        if not np.allclose(a[:, 0]-out["calibrated"][:, 0],
                           a[:, 10]+a[:, 11], atol=1e-13, rtol=0):
            raise ValueError("loss decomposition")
    for p, yes, no in (("exit", "short", "long"), ("inverse", "long", "short"),
                       ("timing", "short", "gap")):
        expected = np.where(ref[:, 4:5] > 0, out[yes], out[no])
        if not np.array_equal(out[p], expected):
            raise ValueError("entered the wrong schedule")
    return out, started, full


def paired_check(data, out, full, coef):
    """Rebuild each complete contrast from baseline residuals, without the gate."""
    worst = 0.
    for i in np.flatnonzero(full):
        n, onset, sign = out["exit"][i, 1:4]
        residuals = []
        for t, x, _, batch in design(data[i]):
            if onset+2 <= t <= onset+4:
                base = [clip(row[5]+sum(a*b for a, b in zip(row, coef))) for row in x]
                residuals.append(sum(base[c]/DEN-y for c, y in batch)/len(batch))
            if t == onset+4:
                break
        a, b, c = residuals
        for p, expected in (("long", .008*sign*(a+b-2*c)/n),
                            ("gap", .012*sign*(b-c)/n)):
            actual = out["short"][i, 0]-out[p][i, 0]
            worst = max(worst, abs(actual-expected))
    if worst > 1e-12:
        raise ValueError("residual audit failed")
    return float(worst)


def descriptive(x, ref):
    if not len(ref):
        return None
    delta = x-ref
    return dict(mean=float(x.mean()), delta=float(delta.mean()),
                helped=int((delta < -1e-14).sum()), harmed=int((delta > 1e-14).sum()),
                worst=float(delta.max()), tail=float(cvar95(delta)))


def harms(a, b, base):
    new, old = a-base > 1e-14, b-base > 1e-14
    eps = sqrt(2*log(2*4/.05)/len(base))
    delta = float(new.mean()-old.mean())
    return dict(new=int((new & ~old).sum()), spared=int((~new & old).sum()),
                delta=delta, joint=[max(-1., delta-eps), min(1., delta+eps)])


def hindsight(out, mask):
    # Diagnostic only. Selection depends on realized outcomes.
    low = np.minimum(out["short"][mask, 0], out["long"][mask, 0])
    ref = out["calibrated"][mask, 0]
    lower = float(low.mean())
    actual = out["exit"][mask, 0]
    if np.any(actual < low-1e-14):
        raise ValueError("infeasible two-way result")
    return dict(optimistic_mean=lower, unavoidable_harm=int((low-ref > 1e-14).sum()),
                selection_gap=float((actual-low).mean()),
                vs_controls={p: float((low-out[p][mask, 0]).mean()) for p in CONTROLS})


def analyze(ledger, split, data, seed):
    out, started, full = validate(ledger, split, data)
    error = paired_check(data, out, full, ledger["calibrated"]["coef"])
    base = out["calibrated"][:, 0]
    if full.sum() < 2:
        raise ValueError("no paired support")
    masks = {"all": np.ones(len(full), bool), "started": started,
             "complete": full, "truncated": started & ~full}
    summaries = {}
    for name, mask in masks.items():
        summaries[name] = dict(accounts=int(mask.sum()), vs_base={
            p: descriptive(out[p][mask, 0], base[mask]) for p in POLICIES})
    comparisons = {}
    for i, policies in enumerate(PANELS):
        mask = masks["all"] if i == 2 else full
        x = np.column_stack([out[p][mask, 0] for p in policies])
        comparisons[("exit", "timing", "baseline")[i]] = paired_risk(
            x, policies, seed=seed+i, draws=2000, alpha=.05/6)
    loss_pass = all(interval is not None and interval[1] < 0
                    for panel in comparisons.values() for contrast in panel["contrasts"].values()
                    for key in ("mean_harm", "delta_cvar95", "cvar95_harm")
                    for interval in (contrast[key]["bootstrap_simultaneous"],))
    incidence = {p: harms(out["exit"][full, 0], out[p][full, 0], base[full])
                 for p in ("short", "long")}
    incidence_pass = all(r["joint"][1] < 0 for r in incidence.values())
    charge = {p: int(out[p][:, 7].sum()) for p in POLICIES}
    price = dict(units=charge, complete_unit_total=int(out["exit"][full, 7].sum()),
                 exact_schedule_parity=True, since_entry_L1=.016, since_entry_L2_squared=.000080,
                 residual_max_abs_error=error,
                 complete_returns=int((out["exit"][full, 4] > 0).sum()))
    return dict(support=dict(scored_batches=int(out["exit"][:, 1].sum()),
                             scored_events=sum(len(b) for h in data for b in h[WARM:])),
                panels=comparisons, summaries=summaries, incidence=incidence,
                exploratory_hindsight={k: hindsight(out, masks[k]) for k in ("all", "complete")},
                loss_pass=loss_pass, incidence_pass=incidence_pass, tariff=price)


def simulation(coef):
    result = {}
    for t in (51, 69):
        by_regime, keys = {}, {}
        for regime, data in scenarios(seed=40007):
            matrix = {p: np.asarray([account(h, p, coef, force=t) for h in data])
                      for p in (*SCHEDULES, "calibrated")}
            row = matrix["exit"]
            keys[regime] = row[:, [3, 4]]
            active = row[:, 2] >= 0
            for p in PLANS:
                if (not np.all(matrix[p][active, 5:7] == [8, 20])
                        or not np.array_equal(matrix[p][:, 2:5], row[:, 2:5])):
                    raise ValueError("simulation mismatch")
            by_regime[regime] = dict(positive=int((row[:, 3] > 0).sum()),
                negative=int((row[:, 3] < 0).sum()), direction_ties=int(row[:, 9].sum()),
                short=int((row[:, 4] > 0).sum()), long=int((row[:, 4] < 0).sum()),
                vs_base={p: descriptive(matrix[p][:, 0], matrix["calibrated"][:, 0])
                         for p in PLANS})
        if t == 51 and not all(np.array_equal(keys["persistent"], keys[k])
                               for k in ("noise", "return70")):
            raise ValueError("future leakage")
        by_regime["paired_return_vs_persistent"] = int(
            (keys["return70"][:, 1] != keys["persistent"][:, 1]).sum())
        result[str(t)] = by_regime
    return result


def report(payload, ledger):
    result = dict(protocol=PROTOCOL, sha256=SHA, status="PARTIAL", release="BLOCKED",
                  causal_effect="BLOCKED", runtime=dict(python=platform.python_version(),
                  numpy=np.__version__, psutil=psutil.__version__, system=platform.system()))
    for i, split in enumerate(("test", "replication")):
        result[split] = analyze(ledger, split, payload["data"][split], 40001+i*3)
    result["simulation"] = simulation(ledger["calibrated"]["coef"])
    return result


def main(archive, output, *extra):
    if extra not in ((), ("--replay",)):
        raise ValueError("usage: archive output [--replay]")
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp)/"prepared"
        build(archive, source)
        payload = json.loads(source.read_bytes())
        if extra:
            ledger = {p: run(payload["data"], p) for p in POLICIES}
        else:
            ledger, budget = timed(source)
            (path/"budget.json").write_bytes(encode(budget)+b"\n")
        (path/"results.json").write_bytes(encode(report(payload, ledger))+b"\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
