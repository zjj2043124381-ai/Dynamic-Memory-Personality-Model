"""Paired account inference on all scores and observed skill exits."""
from math import comb
from collections import Counter
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.person_risk import paired_risk
from dmpm.guarded_exit import ARMS, GATE, priors, score
from . import correction
from research.round42.evaluate import EPS, incidence
from research.round43.evaluate import budget_check, measure_rows
from .cost import accounts, load, validate
from .source import prepare

PROTOCOL = "10f756bfe65aed03a99785d0e55d1715d26abd1b"
IMPACT = ("equal", "person", "fixed90")
MEASURES = ("mean_harm", "delta_cvar95", "cvar95_harm")


def compare(rows, sides, seed):
    if len(rows) != len(sides):
        raise ValueError("misaligned sides")
    if len(rows) < 100 or set(sides) != {"A", "B"}:
        return dict(status="BLOCKED", people=len(rows), summary=measure_rows(rows, ARMS))
    x = np.asarray(rows)
    risk = paired_risk(x, ARMS, seed=seed, draws=2000, alpha=.0125)
    base = x[:, ARMS.index("item")]
    for p, col in zip(ARMS, x.T):
        risk["policies"][p]["affected"] = int((col-base > EPS).sum())
    risk["incidence"] = {p: incidence(x[:, 0], x[:, ARMS.index(p)], base, alpha=.0125)
                         for p in IMPACT}
    for entry in risk["incidence"].values():
        n = entry["new"]+entry["spared"]
        k = min(entry["new"], entry["spared"])
        entry["mcnemar_two_sided"] = min(1., sum(comb(n, j) for j in range(k+1))/(2**max(0, n-1)))
    if risk["incidence"]["equal"]["new"]:
        raise ValueError("mixture bound crossed")
    risk["harm_pass"] = all(v["joint"][1] < 0 for v in risk["incidence"].values())
    groups = {s: measure_rows([v for v, k in zip(rows, sides) if k == s], ARMS) for s in "AB"}
    risk["sides"] = groups
    risk["direction_pass"] = {}
    risk["joint_pass"] = {}
    for p in GATE:
        same = all(v["mean"]["guard"] < v["mean"][p] for v in groups.values())
        risk["direction_pass"][p] = same
        a, b, c = [risk["contrasts"][p][j]["bootstrap_simultaneous"] for j in MEASURES]
        risk["joint_pass"][p] = bool(same and a and b and c and a[1] < 0
                                     and b[1] <= .001 and c[1] <= .01)
    return risk


def verify_meter(budget, folder, fit, scores):
    budget_check(budget, ARMS, GATE)
    expected = {arm: digest(payload) for arm, payload in scores.items()}
    if budget["scores"] != expected or budget["models"] != dict.fromkeys(ARMS, digest(encode(fit))):
        raise ValueError("model or outcome mismatch")
    root = Path(folder)
    for phase in ("serve", "full"):
        size = (root/"test").stat().st_size
        size += len(encode(fit)) if phase == "serve" else (root/"fit").stat().st_size
        for arm, v in budget[phase]["arms"].items():
            for r in v["runs"]:
                if (any(type(r[k]) is not int for k in ("trial", "position", "load_or_fit_cpu_ns"))
                        or not 0 <= r["load_or_fit_cpu_ns"] <= r["cpu_ns"]
                        or size != r["payload_bytes"] or len(scores[arm]) != r["persisted_bytes"]):
                    raise ValueError("counter mismatch")


def audit_history(h, traces, counts):
    """First new exit per skill, keeping all its targets in the first exit minute."""
    seen, exited, selected = set(), set(), []
    weight = traces["guard"][0][0][3]
    counts["high" if weight == .9 else "low"] += 1
    for j, targets in enumerate(t for t, _ in h if t):
        first, rows = set(), []
        for k, (topic, y) in enumerate(targets):
            p, n, m, w = traces["guard"][j][k]
            i = traces["item"][j][k][0]
            a = traces["equal"][j][k][0]
            near = traces["hold"][j][k][0]
            if w != weight or n < 3 or (m < 2 and near != p):
                raise ValueError("invalid guard")
            for value in (p, near):
                if not min(i, a)-EPS <= value <= max(i, a)+EPS:
                    raise ValueError("amplification")
                for label in (0, 1):
                    if (value-label)**2 > (1-w)*(i-label)**2+w*(a-label)**2+EPS:
                        raise ValueError("loss envelope")
            if m < 2:
                seen.add(topic)
                counts["sparse_steps"] += 1
            elif topic in seen and topic not in exited:
                first.add(topic)
                rows.append([(traces[x][j][k][0]-y)**2 for x in ARMS])
                counts["exit_steps"] += 1
                counts["exit_changed"] += abs(p-near) > EPS
        if rows:
            selected.append([fmean(v) for v in zip(*rows)])
            exited.update(first)
    counts["exposed"] += bool(seen)
    counts["exit_pairs"] += len(exited)
    counts["exit_minutes"] += len(selected)
    return [fmean(v) for v in zip(*selected)] if selected else None


def evaluate(folder, budget):
    meta = validate(folder)
    if meta != budget["manifest"]:
        raise ValueError("source changed")
    fit = priors(load(folder, "fit"))
    full, exits, sides, pools, interventions = [], [], [], [], []
    counts = Counter()
    for i, h in enumerate(accounts(folder)):
        side = "A" if i < meta["flow"]["A"] else "B"
        tr = {k: [] for k in ARMS}
        full.append([score(h, k, fit, trace=tr[k]) for k in ARMS])
        sides.append(side)
        subset = audit_history(h, tr, counts)
        if subset:
            exits.append(subset)
            pools.append(side)
        interventions.append(correction.trial(h, fit, tr["guard"]))
    scores = {p: encode(list(col)) for p, col in zip(ARMS, zip(*full))}
    verify_meter(budget, folder, fit, scores)
    a, b = compare(full, sides, 47001), compare(exits, pools, 47002)
    passed = all(v.get("harm_pass", False) and all(v["joint_pass"].values()) for v in (a, b))
    return dict(status="PARTIAL", release="BLOCKED", protocol=PROTOCOL,
                support=counts, full=a, first_exit=b, repair=correction.report(interventions),
                all_numeric_checks=passed and budget["serve"]["strict_cost"] and budget["full"]["strict_cost"])


def run(archive, budget, result, replay=False):
    with TemporaryDirectory() as root:
        prepare(archive, root)
        body = encode(evaluate(root, json.loads(Path(budget).read_bytes())))+b"\n"
    if replay:
        if Path(result).read_bytes() != body:
            raise ValueError("mismatch")
    else:
        with Path(result).open("xb") as f:
            f.write(body)
    print("replayed" if replay else "created", digest(body))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for key in ("archive", "budget", "result"):
        parser.add_argument(key)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
