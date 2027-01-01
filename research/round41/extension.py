"""R41b, new historical accounts and a distinct frozen comparison."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from dmpm.activation_cost import encode
from dmpm.early_value import forecast, WARM
from dmpm.gain_cells import ACTIONS, ARMS, REQUIRED, predict, train
from dmpm.person_risk import paired_risk, cvar95
from research.round39.evaluate import scenarios
from .cost import extra_score, measure, parameters
from .development import fit40
from .evaluate import harm_delta
from .source import decode, compress, prepare

PROTOCOL = "9f3e5b0d354a01e4ed456820b4351966750140da"


def effects(values):
    base = np.array(values["anchor"])
    result = {}
    for p, v in values.items():
        d = np.array(v)-base
        result[p] = dict(delta=float(d.mean()), harmed=int((d > 1.e-14).sum()),
                         helped=int((d < -1.e-14).sum()), tail=float(cvar95(d)))
    return result


def cells(histories, weights, expected=None):
    totals = [[0., 0., 0] for _ in range(8)]
    count = events = batches = 0
    for i, h in enumerate(histories):
        n = len(h)-WARM
        count += 1
        events += sum(b+e for _, b, _, e in h[WARM:])
        batches += n
        trace = []
        score = predict(h, "cells", weights, trace)
        if expected is not None and abs(score-expected[i]) > 1.e-13:
            raise ValueError("extension verification")
        gain = 0.
        for cell, p, x, y, utility in trace:
            totals[cell][0] += 1/n
            totals[cell][1] += utility/n
            totals[cell][2] += 1
            gain += utility/n
        if abs(score+gain-forecast(h, "anchor")) > 1.e-12:
            raise ValueError("increment identity")
    if expected is not None and count != len(expected):
        raise ValueError("incomplete extension")
    by_cell = [dict(weight=w, predicted=pred, fit_mass=train_mass, mass=mass,
                    batches=k, realized=actual/mass if mass else None)
               for (w, pred, train_mass), (mass, actual, k) in zip(weights[:8], totals, strict=True)]
    return dict(accounts=count, batches=batches, events=events, groups=by_cell)


def stress(weights):
    result = {}
    for name, paths in scenarios(seed=41102):
        histories = [[compress(batch) for batch in h] for h in paths]
        values = {p: [predict(h, p, weights) if p in ACTIONS else forecast(h, p)
                      for h in histories] for p in (*ACTIONS, "safe", "dense", "anchor")}
        result[name] = dict(effects=effects(values), diagnostics=cells(histories, weights))
    return result


def report(folder, ledger):
    if set(ledger) != set(ARMS):
        raise ValueError("arm set")
    x = np.column_stack([ledger[p] for p in ARMS])
    if x.shape != (1592, len(ARMS)):
        raise ValueError("sample size")
    risk = paired_risk(x, ARMS, seed=41101, draws=2000, alpha=.05)
    weights = json.loads(parameters(folder, "cells"))
    diagnostics = cells(decode((Path(folder)/"extension").read_bytes()), weights, x[:, 0])
    harm = {p: harm_delta(x[:, 0], np.array(ledger[p]), np.array(ledger["anchor"]))
            for p in ("safe", "cue")}
    gates = {}
    for p in REQUIRED:
        s = risk["contrasts"][p]
        a, b, c = (s[k]["bootstrap_simultaneous"] for k in
                   ("mean_harm", "delta_cvar95", "cvar95_harm"))
        gates[p] = (None not in (a, b, c) and a[1] < 0 and b[1] <= .001 and c[1] <= .01)
    return dict(protocol=PROTOCOL, status="PARTIAL", release="BLOCKED", lifecycle="BLOCKED",
                risk=risk, versus_anchor=effects(ledger), incidence=harm, diagnostics=diagnostics,
                pooled_weight=weights[8][0], gates=gates, simulation=stress(weights),
                scientific_pass=all(gates.values()) and all(h["joint"][1] < 0 for h in harm.values()))


def fused_check(folder):
    ledger, budget = measure(folder, extended=True, fast=True)
    raw = {"extension": (Path(folder)/"extension").read_bytes()}
    for p in ARMS:
        expected = extra_score(raw, p, json.loads(parameters(folder, p) or b"[]"))
        if expected != ledger[p]:
            raise ValueError("deployment changed predictions")
    return dict(budget, all_scores_identical=True)


def main(archive, output, *options):
    if options not in ((), ("--replay",), ("--fused",)):
        raise ValueError("archive output [--replay|--fused]")
    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        prepare(archive, folder, extended=True)
        (folder/"coef").write_bytes(encode(fit40(folder)))
        weights = train(decode((folder/"fit").read_bytes()))
        (folder/"weights").write_bytes(encode(weights))
        if options == ("--fused",):
            budget = fused_check(folder)
            (out/"fused_budget.json").write_bytes(encode(budget)+b"\n")
            return
        if options:
            raw = {"extension": (folder/"extension").read_bytes()}
            ledger = {p: extra_score(raw, p, json.loads(parameters(folder, p) or b"[]"))
                      for p in ARMS}
        else:
            ledger, budget = measure(folder, extended=True)
            (out/"extension_budget.json").write_bytes(encode(budget)+b"\n")
        (out/"extension.json").write_bytes(encode(report(folder, ledger))+b"\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
