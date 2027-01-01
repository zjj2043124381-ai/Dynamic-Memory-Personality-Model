"""Aggregate-only R43 scoring and precommitted counterfactual diagnostics."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.evidence_memory import (ARMS, GATE, VALUE, WARM, Evidence, inputs, issue,
                                  error, residual, score)
from dmpm.person_risk import paired_risk
from research.round42.evaluate import EPS, incidence, block_summary
from .cost import models, load, validate, summarize
from .source import prepare

PROTOCOL = "e98dec732b8fb98f51033916991960abdf0fd2d2"
IMPACT = ("raw", "uniform", "fixed")
CLONES = ("source", "raw", "ess")
RISK = ("mean_harm", "delta_cvar95", "cvar95_harm")


def budget_check(budget, arms=ARMS, gate=GATE):
    for phase in ("serve", "full"):
        rows = budget[phase]["arms"]
        original = {p: [{k: v for k, v in r.items() if k not in ("units", "complete", "violations")}
                        for r in row["runs"]] for p, row in rows.items()}
        if summarize(original, arms, gate) != budget[phase]:
            raise ValueError("bad charge or summary")


def compare(rows, arms=ARMS, gate=GATE, impact=IMPACT, seed=43001):
    if set(rows) != set(arms):
        raise ValueError("missing arm")
    matrix = np.column_stack([rows[p] for p in arms])
    out = paired_risk(matrix, arms, seed=seed, draws=2000, alpha=.025)
    base = matrix[:, arms.index("item")]
    for p, values in zip(arms, matrix.T):
        out["policies"][p]["affected"] = int((values-base > EPS).sum())
    out["incidence"] = {p: incidence(matrix[:, 0], matrix[:, arms.index(p)], base,
                                      alpha=.025) for p in impact}
    out["harm_pass"] = all(r["joint"][1] < 0 for r in out["incidence"].values())
    out["joint_pass"] = {}
    for p in gate:
        a, b, c = [out["contrasts"][p][j]["bootstrap_simultaneous"] for j in RISK]
        out["joint_pass"][p] = bool(a and b and c and a[1] < 0 and b[1] <= .001 and c[1] <= .01)
    return out


def measure_rows(rows, arms=ARMS):
    if not rows:
        return {"n": 0}
    x = np.array(rows)
    item = x[:, arms.index("item")]
    return dict(n=len(rows), mean=dict(zip(arms, x.mean(axis=0).tolist())),
                affected=dict(zip(arms, (x-item[:, None] > EPS).sum(axis=0).tolist())))


def histories(h, fit):
    """Released residuals used in offline audits, never a forecast input."""
    for batch in h:
        b = inputs(batch, fit)
        yield batch[0], b, batch[2], residual(b, batch[2])


def future_losses(seq, start, copies, sign, arms=CLONES):
    """Edit one write only. Future residuals and four scored positions are fixed."""
    if start < WARM or start+4 >= len(seq) or copies not in (0, 1, 8) or sign not in (-1, 1):
        raise ValueError("unsupported intervention")
    m = Evidence()
    out = {p: [] for p in arms}
    for t, (bundle, base, items, z) in enumerate(seq[:start+5]):
        if t > start:
            for p in arms:
                out[p].append(error(issue(base, m.offset(p)), items))
        if t == start:
            for _ in range(copies):
                m.add(bundle, sign*z)
        else:
            m.add(bundle, z)
    return out


def omit(seq, trace):
    for j, r in enumerate(trace):
        t = j+WARM
        if abs(seq[t][-1]-r[2]) >= .50:
            if t+4 >= len(seq):
                return "censored"
            shadow = future_losses(seq, t, 0, 1, ("source",))["source"]
            return [x-trace[j+i][1] for i, x in enumerate(shadow, 1)]
    return "no_surprise"


def copy_test(seq, dest):
    if len(seq) < WARM+5:
        return
    clean = future_losses(seq, WARM, 1, 1)
    for key, n, sign in (("repeat", 8, 1), ("wrong", 1, -1), ("wrong_repeat", 8, -1)):
        alt = future_losses(seq, WARM, n, sign)
        for p in CLONES:
            dest[p, key].append(fmean(alt[p])-fmean(clean[p]))


def copy_report(dest):
    out = {}
    for p in CLONES:
        rows = {key: np.array(dest[p, key]) for key in ("repeat", "wrong", "wrong_repeat")}
        rows["extra_wrong"] = rows["wrong_repeat"]-rows["wrong"]
        out[p] = {k: dict(n=len(v), mean_increment=float(v.mean()), worse=int((v > EPS).sum()),
                          better=int((v < -EPS).sum()), max_increment=float(v.max()))
                  for k, v in rows.items() if len(v)}
    return out


def slices(h, tr):
    """Per learner, average only matching responses within each eligible group."""
    bundle_seen, question_seen = set(), set()
    segments = defaultdict(list)
    for t, (b, _, items) in enumerate(h):
        if t >= WARM:
            j = t-WARM
            losses = [tr[p][j][1] for p in ARMS]
            segments["short" if len(h)-WARM <= 20 else "long"].append(losses)
            if j < 20:
                segments["early"].append(losses)
            segments["repeat_bundle" if b in bundle_seen else "first_bundle"].append(losses)
            for repeated, name in ((False, "first_question"), (True, "repeat_question")):
                idx = [i for i, (q, _) in enumerate(items) if (q in question_seen) == repeated]
                if idx:
                    segments[name].append([fmean((tr[p][j][0][i]-items[i][1])**2 for i in idx)
                                           for p in ARMS])
        bundle_seen.add(b)
        question_seen.update(q for q, _ in items)
    return segments


def diagnostics(panel, params, scores):
    groups, copies = defaultdict(list), defaultdict(list)
    counts = Counter()
    weights = {p: Counter() for p in VALUE}
    gains = defaultdict(list)
    omission = []
    concentrations = []
    for i, h in enumerate(panel):
        tr = {p: [] for p in ARMS}
        delayed = []
        for p in ARMS:
            if score(h, p, params[p], trace=tr[p]) != scores[p][i]:
                raise ValueError("trace mismatch")
            delayed.append(score(h, p, params[p], delay=1))
        groups["delayed"].append(delayed)
        seq = list(histories(h, params["source"]))
        copy_test(seq, copies)
        value = omit(seq, tr["source"])
        if isinstance(value, str):
            counts[value] += 1
        else:
            omission.append(value)
        for name, rows in slices(h, tr).items():
            counts[name+"_batches"] += len(rows)
            groups[name].append([fmean(z) for z in zip(*rows)])
        for p in VALUE:
            weights[p].update(str(row[4]) for row in tr[p][::4])
        for j in range(0, len(h)-WARM-3, 4):
            for p in ("source", "first"):
                gains[p].append([tr[p][k][1]-tr["future"][k][1] for k in range(j, j+4)])
        m = Evidence()
        for bundle, _, _, z in seq:
            m.add(bundle, z)
        concentrations.append([m.n, len(m.by_bundle), m.effective()])
        if len(m.by_bundle) == m.n:
            counts["without_recurrence"] += 1
            if abs(scores["source"][i]-scores["raw"][i]) > EPS:
                raise ValueError("no-repeat invariant")
        else:
            groups["with_recurrence"].append([scores[p][i] for p in ARMS])
    avg = np.mean(concentrations, axis=0)
    return dict(groups={k: measure_rows(v) for k, v in groups.items()}, counts=counts,
                avg_sessions_unique_effective=avg.tolist(), copies=copy_report(copies),
                decisions=weights, write_gain=block_summary(omission),
                future_gain={p: block_summary(g) for p, g in gains.items()})


def evaluate(folder, path):
    budget = json.loads(Path(path).read_bytes())
    budget_check(budget)
    if validate(folder) != budget["manifest"]:
        raise ValueError("source changed")
    params = models(folder)
    if {p: digest(encode(m)) for p, m in params.items()} != budget["models"]:
        raise ValueError("fit changed")
    panel = load(folder, "test")
    rows = {p: [score(h, p, params[p]) for h in panel] for p in ARMS}
    if {p: digest(encode(s)) for p, s in rows.items()} != budget["scores"]:
        raise ValueError("mismatched scores")
    risk = compare(rows)
    return dict(protocol=PROTOCOL, status="PARTIAL", release="BLOCKED",
                all_numeric_checks=bool(risk["harm_pass"] and all(risk["joint_pass"].values())
                                        and budget["serve"]["strict_cost"] and budget["full"]["strict_cost"]),
                tables={p: params[p]["table"] for p in VALUE}, risk=risk,
                diagnostics=diagnostics(panel, params, rows))


def run(source, budget, result, content=None):
    if content:
        with TemporaryDirectory() as root:
            prepare(source, content, root)
            data = encode(evaluate(root, budget))+b"\n"
        if Path(result).read_bytes() != data:
            raise ValueError("aggregate mismatch")
    else:
        data = encode(evaluate(source, budget))+b"\n"
        with Path(result).open("xb") as f:
            f.write(data)
    print("replayed" if content else "created", digest(data))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("budget")
    parser.add_argument("result")
    parser.add_argument("--content", help="replay with source KT1 zip and this contents zip")
    run(**vars(parser.parse_args()))
