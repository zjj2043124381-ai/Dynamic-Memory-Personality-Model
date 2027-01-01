"""Frozen R42 account comparisons, action traces and controlled replays."""
from collections import Counter
from math import log, sqrt
from pathlib import Path
import json
import tempfile

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.person_risk import paired_risk
from dmpm.repair import (ARMS, GATE, WARM, score, teacher, brier, frames, clip)
from research.round39.evaluate import scenarios
from research.round39.source import SHA
from research.round41.source import compress, decode
from .cost import PANELS, models, predictions, check_inputs, summarize
from .source import prepare, SPLITS

PROTOCOL = "60943359579ac13b10a804bc3aeb26d1232c32e1"
HARM = ("safe", "unprotected", "teacher")
EPS = 1.e-14


def incidence(x, y, anchor, alpha=.05):
    """Paired harmed indicator differences have range [-1,1]."""
    a = x-anchor > EPS
    b = y-anchor > EPS
    d = float((a.astype(int)-b).mean())
    e = sqrt(2*log(2*len(HARM)/alpha)/len(a))
    return dict(new=int((a & ~b).sum()), spared=int((b & ~a).sum()),
                difference=d, joint=[max(-1., d-e), min(1., d+e)])


def compare(scores, seed):
    if set(scores) != set(ARMS):
        raise ValueError("incomplete arm set")
    x = np.column_stack([scores[k] for k in ARMS])
    risk = paired_risk(x, ARMS, draws=2000, seed=seed, alpha=.025)
    anchor = x[:, ARMS.index("anchor")]
    for p, values in zip(ARMS, x.T):
        risk["policies"][p]["harmed_vs_anchor"] = int((values-anchor > EPS).sum())
    effects = {p: incidence(x[:, 0], x[:, ARMS.index(p)], anchor) for p in HARM}
    risk["incidence"] = effects
    risk["incidence_pass"] = all(v["joint"][1] < 0 for v in effects.values())
    risk["risk_pass"] = {}
    for p in GATE:
        row = risk["contrasts"][p]
        a, b, c = [row[k]["bootstrap_simultaneous"]
                   for k in ("mean_harm", "delta_cvar95", "cvar95_harm")]
        risk["risk_pass"][p] = bool(a and b and c and a[1] < 0 and b[1] <= .001 and c[1] <= .01)
    return risk


def rollout(h, p, params, skip=None):
    trace = []
    score(h, p, params[p], trace=trace, skip=skip)
    return trace


def writing(h, trace, params):
    """Only the first scored surprise can start the four-step matched comparison."""
    for j, row in enumerate(trace):
        a, b, c, e = h[WARM+j]
        if abs((a+c)/(b+e)-row[6]) >= .5:
            if j+4 >= len(trace):
                return "censored"
            shadow = rollout(h, "student", params, WARM+j)
            return [shadow[k][2]-trace[k][2] for k in range(j+1, j+5)]
    return "no_surprise"


def block_summary(rows):
    if not rows:
        return dict(n=0)
    data = np.asarray(rows)
    first, rest = data[:, 0], data[:, 1:].sum(axis=1)
    overall = first+rest
    return dict(n=len(rows), first=float(first.mean()), later_sum=float(rest.mean()),
                sum4=float(overall.mean()), mean4=float(overall.mean()/4),
                nonpositive=int((overall <= EPS).sum()),
                first_misses_gain=int(((first <= EPS) & (overall > EPS)).sum()),
                first_gain_reverses=int(((first > EPS) & (overall < -EPS)).sum()),
                first_loss_reverses=int(((first < -EPS) & (overall > EPS)).sum()))


def diagnostics(panel, params):
    segments = {"early": [], "later": []}
    counts = Counter()
    omissions, blocks, errors = [], [], []
    routes = {p: Counter() for p in ("repair", "myopic")}
    decisions = {p: Counter() for p in routes}
    for h in panel:
        tr = {p: rollout(h, p, params) for p in ("repair", "myopic", "protected", "student",
                                                   "unprotected", "hard")}
        n = len(h)-WARM
        counts["batches"] += n
        counts["ratings"] += sum(b+e for _, b, _, e in h[WARM:])
        counts["short_only"] += int(n <= 20)
        counts["incomplete_blocks"] += int(n % 4 != 0)
        for p in routes:
            for _, _, _, k, i, w, _ in tr[p][::4]:
                routes[p]["none" if not w else ("Q" if not i else "window8")] += 1
                decisions[p][str(k)] += 1
        for j in range(0, n-3, 4):
            blocks.append([tr["protected"][k][2]-tr["repair"][k][2] for k in range(j, j+4)])
        gain = writing(h, tr["student"], params)
        if isinstance(gain, str):
            counts[gain] += 1
        else:
            omissions.append(gain)
        target = teacher(h, params["teacher"])
        imitation = []
        for p in ("student", "hard"):
            residual = 0.
            for (a, b, c, e), (x, y, *_), (u, v) in zip(h[WARM:], tr[p], target, strict=True):
                residual += (b*(x-u)**2+e*(y-v)**2)/(b+e)
            imitation.append(residual/n)
        errors.append(imitation)
        losses = {p: [row[2] for row in trace] for p, trace in tr.items()}
        losses["teacher"] = [brier(b, *v) for b, v in zip(h[WARM:], target, strict=True)]
        losses["anchor"] = []
        for t, s, f, *_ in frames(h):
            v = clip(.055+.91*s+.68*(f-s))
            losses["anchor"].append(brier(h[t], v, v))
        for key, sl in (("early", slice(20)), ("later", slice(20, None))):
            if not losses["repair"][sl]:
                continue
            segments[key].append({p: sum(x[sl])/len(x[sl]) for p, x in losses.items()})
    summary = {}
    for key, rows in segments.items():
        if not rows:
            summary[key] = {"n": 0}
            continue
        x = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        summary[key] = dict(n=len(rows),
                            gain={p: float((v-x["repair"]).mean()) for p, v in x.items()},
                            harmed_vs_anchor={p: int((v-x["anchor"] > EPS).sum()) for p, v in x.items()})
    return dict(counts=counts, blocks=block_summary(blocks), normal_vs_skip=block_summary(omissions),
                segments=summary, choices=routes, cells=decisions,
                imitation_mse=dict(zip(("student", "hard"), np.mean(errors, axis=0).tolist())))


def stress(params):
    # Matched histories at t=50, t=53 (noise ends) and t=70 (return).
    rows = {}
    for name, panel in scenarios(n=512, seed=42003):
        data = []
        for events in panel:
            h = [compress(b) for b in events]
            trace = rollout(h, "repair", params)
            ref = rollout(h, "protected", params)
            data.append([(r[c], r[2], v[2]-r[2]) for (c, _), r, v in
                         zip((b[0] for b in events[WARM:]), trace, ref, strict=True)])
        rows[name] = np.asarray(data)
    out = {}
    for name, ref, t in (("persistent", "stable", 50), ("noise", "persistent", 53),
                         ("return70", "persistent", 70)):
        idx = t-WARM
        if not np.array_equal(rows[name][:, :idx+1, 0], rows[ref][:, :idx+1, 0]):
            raise ValueError("pre-outcome divergence")
        out[name] = dict(reference=ref, onset=t, offsets={})
        for delta in (0, 1, 2, 4):
            a, b = rows[name][:, idx+delta], rows[ref][:, idx+delta]
            out[name]["offsets"][str(delta)] = dict(
                changed=int((abs(a[:, 0]-b[:, 0]) > EPS).sum()),
                mean_abs_shift=float(abs(a[:, 0]-b[:, 0]).mean()),
                brier=float(a[:, 1].mean()), gain_over_protected=float(a[:, 2].mean()))
    return dict(seed=42003, pairs=512, divergence=out, regimes={
        p: dict(brier=float(a[:, :, 1].mean()), gain_over_protected=float(a[:, :, 2].mean()),
                worse=int((a[:, :, 2].mean(axis=1) < -EPS).sum())) for p, a in rows.items()})


def verify_cost(budget):
    for phase in ("serve", "full"):
        rows = budget[phase]["arms"]
        runs = {p: [{k: v for k, v in x.items() if k not in ("complete", "violations", "units")}
                    for x in row["runs"]] for p, row in rows.items()}
        if summarize(runs, ARMS, GATE) != budget[phase]:
            raise ValueError("budget summaries mismatch")


def evaluate(folder, path):
    budget = json.loads(Path(path).read_bytes())
    verify_cost(budget)
    params = models(folder)
    if (check_inputs(folder) != budget["source"] or
            {p: digest(encode(m)) for p, m in params.items()} != budget["models"]):
        raise ValueError("input or fit hashes")
    raw = {k: (Path(folder)/k).read_bytes() for k in PANELS}
    scores = {p: predictions(raw, p, m) for p, m in params.items()}
    if {p: digest(encode(s)) for p, s in scores.items()} != budget["scores"]:
        raise ValueError("score hashes")
    results = dict(protocol=PROTOCOL, archive_sha256=SHA, status="PARTIAL", release="BLOCKED",
                   parameters={p: params[p] for p in ("repair", "myopic", "hard", "teacher")})
    for i, k in enumerate(PANELS):
        data = {p: scores[p][k] for p in ARMS}
        _, start, end = SPLITS[k]
        if any(len(v) != end-start for v in data.values()):
            raise ValueError("lost account")
        results[k] = compare(data, 42001+i)
        results[k]["diagnostics"] = diagnostics(decode(raw[k]), params)
    results["synthetic"] = stress(params)
    results["all_numeric_checks"] = (results["late"]["incidence_pass"]
                                     and all(results["late"]["risk_pass"].values())
                                     and all(budget[k]["strict_cost"] for k in ("serve", "full")))
    return results


def main(source, budget, result, replay=False):
    if replay:
        with tempfile.TemporaryDirectory() as td:
            prepare(source, td)
            body = encode(evaluate(td, budget))+b"\n"
        if Path(result).read_bytes() != body:
            raise ValueError("aggregate replay mismatch")
    else:
        body = encode(evaluate(source, budget))+b"\n"
        with Path(result).open("xb") as f:
            f.write(body)
    print("verified" if replay else "created", digest(body))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("budget")
    parser.add_argument("result")
    parser.add_argument("--replay", action="store_true")
    main(**vars(parser.parse_args()))
