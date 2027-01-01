"""Frozen predictions, paired risks and non-deployable stress probes for R44."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.cross_memory import ARMS, GATE, priors, score
from research.round43.evaluate import EPS, budget_check, compare, measure_rows
from .cost import validate, load
from .source import HALF, prepare

PROTOCOL = "154ca3ad14395bbf21d32474ae7adcd3abbcb6fe"
IMPACT = ("raw", "equal", "uniform")
COPY = ("bridge", "unscreened", "once", "raw", "equal")


def segments(h):
    """Groups are classified only from context released before the target."""
    seen, counts = set(), Counter()
    n = 0
    for t, (role, b, part, _) in enumerate(h):
        if role == 1:
            n += 1
            if b not in seen:
                counts[part] += 1
                seen.add(b)
        elif role == 2:
            yield (t, "zero" if not n else "short" if n < 5 else "long",
                   "part_seen" if counts[part] else "part_unseen",
                   "recurrent" if n > len(seen) else "unique")


def stress(h, fit, traces, dest):
    start = next((j for j, row in enumerate(h) if row[0] == 1), len(h))
    eligible = [i for i, row in enumerate(traces["bridge"]) if row[0] > start][:4]
    if not eligible:
        return
    for arm in COPY:
        clean = [traces[arm][i][2] for i in eligible]
        changes = {}
        for key, intervention in (("wrong", (-1, 1)), ("repeat_wrong", (-1, 8)),
                                  ("repeat_clean", (1, 8))):
            tr = []
            score(h, arm, fit, trace=tr, edit=intervention)
            values = [tr[i][2] for i in eligible]
            changes[key] = fmean(values)-fmean(clean)
        changes["amplification"] = changes["repeat_wrong"]-changes["wrong"]
        for key, d in changes.items():
            dest[arm, key].append(d)


def diagnostics(panel, fit, novel):
    slices, copies = defaultdict(list), defaultdict(list)
    support = Counter()
    losses = {p: [] for p in ARMS}
    for i, h in enumerate(panel):
        tr = {p: [] for p in ARMS}
        for p in ARMS:
            losses[p].append(score(h, p, fit, trace=tr[p]))
        slices["A" if i < HALF else "B"].append([losses[p][-1] for p in ARMS])
        slices["delay"].append([score(h, p, fit, delay=1) for p in ARMS])
        stress(h, fit, tr, copies)
        person = defaultdict(list)
        for j, (t, context, part, repeated) in enumerate(segments(h)):
            if any(tr[p][j][0] != t for p in ARMS):
                raise ValueError("target misalignment")
            row = [tr[p][j][2] for p in ARMS]
            if j == 0:
                person["first"].append(row)
            for key in (context, part, repeated):
                person[key].append(row)
            if repeated == "unique" and tr["bridge"][j][1] != tr["unscreened"][j][1]:
                raise ValueError("source-only difference before recurrence")
            if novel is not None and (labels := novel[i][t]):
                person["new_vs_r43"].append([fmean((tr[p][j][1]-y)**2 for y in labels)
                                             for p in ARMS])
                support["new_responses"] += len(labels)
        for key, group in person.items():
            support[key] += len(group)
            slices[key].append([fmean(v) for v in zip(*group)])
    reports = {key: measure_rows(values, ARMS) for key, values in slices.items()}
    probes = {p: {} for p in COPY}
    for (p, key), v in copies.items():
        probes[p][key] = dict(n=len(v), mean=fmean(v), worse=sum(x > EPS for x in v),
                              better=sum(x < -EPS for x in v), worst=max(v))
    return losses, dict(slices=reports, batch_counts=support, probes=probes)


def evaluate(folder, budget, novel):
    budget_check(budget, ARMS, GATE)
    if validate(folder) != budget["manifest"]:
        raise ValueError("changed cohort")
    fit = priors(load(folder, "fit"))
    if budget["models"] != dict.fromkeys(ARMS, digest(encode(fit))):
        raise ValueError("changed priors")
    rows, diag = diagnostics(load(folder, "test"), fit, novel)
    if budget["scores"] != {k: digest(encode(v)) for k, v in rows.items()}:
        raise ValueError("changed predictions")
    risk = compare(rows, ARMS, GATE, IMPACT, seed=44001)
    sign = {p: all(diag["slices"][s]["mean"]["bridge"] < diag["slices"][s]["mean"][p]
                   for s in ("A", "B")) for p in GATE}
    passed = all(sign.values()) and all(risk["joint_pass"].values()) and risk["harm_pass"]
    return dict(protocol=PROTOCOL, status="PARTIAL", release="BLOCKED", priors=fit,
                all_numeric_checks=passed and budget["serve"]["strict_cost"] and budget["full"]["strict_cost"],
                risk=risk, direction_pass=sign, diagnostics=diag)


def run(kt, content, budget, result, replay=False):
    with TemporaryDirectory() as root:
        novel = {}
        prepare(kt, content, root, novel=novel)
        data = encode(evaluate(root, json.loads(Path(budget).read_bytes()), novel))+b"\n"
    if replay:
        if Path(result).read_bytes() != data:
            raise ValueError("aggregate mismatch")
    else:
        with Path(result).open("xb") as f:
            f.write(data)
    print("replayed" if replay else "created", digest(data))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for key in ("kt", "content", "budget", "result"):
        parser.add_argument(key)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
