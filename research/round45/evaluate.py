"""Paired account inference on the full cohort and source counts 5 through 14."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.person_risk import paired_risk
from dmpm.quiz_trust import ARMS, GATE, Revisions, disagree, priors, score
from research.round42.evaluate import EPS, incidence
from research.round43.evaluate import budget_check, measure_rows
from .cost import load, validate
from .source import prepare

PROTOCOL = "ffd924eaedf3a07ac54f9e125c2e474fb5bc7c8b"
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
    risk["harm_pass"] = all(v["joint"][1] < 0 for v in risk["incidence"].values())
    groups = {s: measure_rows([v for v, k in zip(rows, sides) if k == s], ARMS) for s in "AB"}
    risk["sides"] = groups
    risk["direction_pass"] = {}
    risk["joint_pass"] = {}
    for p in GATE:
        same = all(v["mean"]["bounded"] < v["mean"][p] for v in groups.values())
        risk["direction_pass"][p] = same
        a, b, c = [risk["contrasts"][p][j]["bootstrap_simultaneous"] for j in MEASURES]
        risk["joint_pass"][p] = bool(same and a and b and c and a[1] < 0
                                     and b[1] <= .001 and c[1] <= .01)
    return risk


def intervention():
    """The true version is specified by this fixture, not by success or recency."""
    r = Revisions([.5])
    for i in range(4):
        r.apply(i, 1, i, 0, 1)
    r.apply(4, 1, 4, 0, 0)
    def prob():
        return .5+r.global_votes.offset()
    first = prob()
    for _ in range(7):
        r.apply(4, 1, 4, 0, 0)
    copies = prob()
    r.apply(5, 1, 4, 0, 1)
    practice = prob()
    r.apply(4, 2, 4, 0, 1)
    corrected = prob()
    r.apply(4, 1, 4, 0, 0)
    values = dict(original=first, eight_copies=copies, practice=practice,
                  corrected=corrected, stale=prob())
    return dict(probability=values, expected_brier={
        str(rate): {p: rate*(1-x)**2+(1-rate)*x*x for p, x in values.items()}
        for rate in (.55, .80)})


def evaluate(folder, budget):
    budget_check(budget, ARMS, GATE)
    meta = validate(folder)
    if meta != budget["manifest"]:
        raise ValueError("source changed")
    fit_rows = load(folder, "fit")
    fit = priors(fit_rows)
    if budget["models"] != dict.fromkeys(ARMS, digest(encode(fit))):
        raise ValueError("prior mismatch")
    all_rows, all_sides, middle, sides = [], [], [], []
    splits = defaultdict(list)
    stats = Counter()
    max_extra = 0.
    for i, h in enumerate(load(folder, "test")):
        side = "A" if i < meta["flow"]["A"] else "B"
        traces = {p: [] for p in ARMS}
        values = [score(h, p, fit, trace=traces[p]) for p in ARMS]
        all_rows.append(values)
        all_sides.append(side)
        buckets, selected = defaultdict(list), []
        target_minutes = [y for y, _ in h if y]
        if any(len(v) != len(target_minutes) for v in traces.values()):
            raise ValueError("unaligned minutes")
        for j, targets in enumerate(target_minutes):
            n = traces["bounded"][j][0][1]
            if not 5 <= n < 15:
                if traces["bounded"][j] != traces["clock"][j]:
                    raise ValueError("changed outside middle")
                continue
            stats["minutes"] += 1
            group = defaultdict(list)
            for k, (part, y) in enumerate(targets):
                stats["responses"] += 1
                p, _, m, g, local = traces["bounded"][j][k]
                c = traces["clock"][j][k][0]
                free = traces["free"][j][k][0]
                stats["projected"] += int(abs(p-free) > EPS)
                stats["changed"] += int(abs(p-c) > EPS)
                max_extra = max(max_extra, p*p-c*c, (1-p)**2-(1-c)**2)
                row = [(traces[a][j][k][0]-y)**2 for a in ARMS]
                for label in ("all", "m0" if not m else "m1" if m == 1 else "m2plus",
                              "conflict" if disagree(g, local) else "other", "topic_"+str(part)):
                    group[label].append(row)
            for label, rows in group.items():
                mean = [fmean(a) for a in zip(*rows)]
                if label == "all":
                    selected.append(mean)
                else:
                    buckets[label].append(mean)
        if selected:
            middle.append([fmean(v) for v in zip(*selected)])
            sides.append(side)
        for label, minutes in buckets.items():
            splits[label].append([fmean(v) for v in zip(*minutes)])
    if max_extra > .005+EPS:
        raise ValueError("single-anchor violation")
    if budget["scores"] != {p: digest(encode(list(col))) for p, col in zip(ARMS, zip(*all_rows))}:
        raise ValueError("ledger score mismatch")
    full = compare(all_rows, all_sides, 45001)
    mid = compare(middle, sides, 45002)
    passed = all(v["harm_pass"] and all(v["joint_pass"].values()) for v in (full, mid))
    return dict(status="PARTIAL", release="BLOCKED", protocol=PROTOCOL, fit=fit,
                fit_counts=[sum(k == i for k, _ in fit_rows) for i in range(3)],
                all_numeric_checks=passed and budget["serve"]["strict_cost"] and budget["full"]["strict_cost"],
                full=full, middle=mid, stages={k: measure_rows(v, ARMS) for k, v in splits.items()},
                middle_support=stats, max_possible_clock_excess=max_extra, synthetic=intervention())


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
