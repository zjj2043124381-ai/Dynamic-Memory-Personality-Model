"""Paired account inference on the full cohort and source counts 5 through 14."""
from math import comb
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.person_risk import paired_risk
from dmpm.sparse_exit import ARMS, GATE, priors, score
from dmpm.quiz_trust import disagree
from . import correction
from research.round42.evaluate import EPS, incidence
from research.round43.evaluate import budget_check, measure_rows
from .cost import load, validate
from .source import prepare

PROTOCOL = "715891e4c935ca2c2c1db0a80d9d011ed731547a"
IMPACT = ("clock", "equal", "half")
MEASURES = ("mean_harm", "delta_cvar95", "cvar95_harm")


def compare(rows, sides, seed):
    if len(rows) != len(sides) or len(rows) < 100 or set(sides) != {"A", "B"}:
        raise ValueError("unsupported comparison")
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
        entry["mcnemar_two_sided"] = min(1., 2*sum(comb(n, j) for j in range(k+1))/2**n)
    risk["harm_pass"] = all(v["joint"][1] < 0 for v in risk["incidence"].values())
    groups = {s: measure_rows([v for v, k in zip(rows, sides) if k == s], ARMS) for s in "AB"}
    risk["sides"] = groups
    risk["direction_pass"] = {}
    risk["joint_pass"] = {}
    for p in GATE:
        same = all(v["mean"]["sparse"] < v["mean"][p] for v in groups.values())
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


def evaluate(folder, budget):
    meta = validate(folder)
    if meta != budget["manifest"]:
        raise ValueError("source changed")
    fit_rows = load(folder, "fit")
    fit = priors(fit_rows)
    all_rows, all_sides, middle, sides, repairs = [], [], [], [], []
    splits, counts = defaultdict(list), Counter()
    max_extra = 0.
    for i, h in enumerate(load(folder, "test")):
        side = "A" if i < meta["flow"]["A"] else "B"
        traces = {p: [] for p in ARMS}
        values = [score(h, p, fit, trace=traces[p]) for p in ARMS]
        all_rows.append(values)
        all_sides.append(side)
        pair = correction.contrast(h, fit, traces["sparse"])
        if pair:
            repairs.append(pair)
            counts["repair_"+side] += 1
        buckets, seen = defaultdict(list), set()
        target_minutes = [y for y, _ in h if y]
        if any(len(v) != len(target_minutes) for v in traces.values()):
            raise ValueError("unaligned minutes")
        for j, targets in enumerate(target_minutes):
            group = defaultdict(list)
            for k, (part, y) in enumerate(targets):
                p, n, m, g, local = traces["sparse"][j][k]
                c = traces["clock"][j][k][0]
                active = 5 <= n < 15 and m < 2
                if p != (traces["bounded"][j][k][0] if active else c):
                    raise ValueError("unexpected routing")
                max_extra = max(max_extra, p*p-c*c, (1-p)**2-(1-c)**2)
                labels = []
                if 5 <= n < 15:
                    labels.append("middle")
                    if active:
                        seen.add(part)
                        labels.extend(("active", "m1" if m else "m0",
                                       "disagree" if disagree(g, local) else "other"))
                        counts["projected"] += int(abs(p-traces["sparse_free"][j][k][0]) > EPS)
                        counts["changed"] += int(abs(p-c) > EPS)
                    else:
                        labels.append("dense")
                        if part in seen:
                            labels.append("exit_local")
                elif n >= 15 and part in seen:
                    labels.append("exit_late")
                if labels:
                    row = [(traces[a][j][k][0]-y)**2 for a in ARMS]
                    for label in labels:
                        group[label].append(row)
            for label, rows in group.items():
                counts[label+"_minutes"] += 1
                counts[label+"_targets"] += len(rows)
                buckets[label].append([fmean(a) for a in zip(*rows)])
        for label, minutes in buckets.items():
            person = [fmean(a) for a in zip(*minutes)]
            if label == "middle":
                middle.append(person)
                sides.append(side)
            else:
                splits[label].append(person)
            counts[label+"_"+side] += 1
    if max_extra > .005+EPS or len(splits["active"]) < 30:
        raise ValueError("unsupported sample or excessive harm")
    scores = {p: encode(list(col)) for p, col in zip(ARMS, zip(*all_rows))}
    verify_meter(budget, folder, fit, scores)
    full, mid = compare(all_rows, all_sides, 46001), compare(middle, sides, 46002)
    passed = all(v["harm_pass"] and all(v["joint_pass"].values()) for v in (full, mid))
    return dict(status="PARTIAL", release="BLOCKED", protocol=PROTOCOL, fit=fit,
                fit_counts=[sum(k == i for k, _ in fit_rows) for i in range(len(fit))],
                all_numeric_checks=passed and budget["serve"]["strict_cost"] and budget["full"]["strict_cost"],
                full=full, middle=mid, stages={k: measure_rows(v, ARMS) for k, v in splits.items()},
                support=counts, max_possible_clock_excess=max_extra,
                correction_stress=correction.summarize(repairs))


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
