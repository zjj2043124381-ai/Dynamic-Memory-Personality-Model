"""Independent-account validation of a frozen history-based trust schedule."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.cross_memory import FOLLOW, REQUIRED, priors, score
from research.round43.evaluate import budget_check, compare, measure_rows
from .cost import load, validate
from .source import HALF, prepare

PROTOCOL = "63f1034ce68d2be31387c82fb2a11f81beb44c66"


def bins(h):
    seen = set()
    for j, (role, b, _, _) in enumerate(h):
        if role == 1:
            seen.add(b)
        if role == 2:
            n = len(seen)
            yield j, "zero" if not n else "early" if n < 5 else "middle" if n < 15 else "late"


def evaluate(folder, budget):
    budget_check(budget, FOLLOW, REQUIRED)
    if validate(folder, True) != budget["manifest"]:
        raise ValueError("changed inputs")
    fit = priors(load(folder, "fit"))
    if budget["models"] != dict.fromkeys(FOLLOW, digest(encode(fit))):
        raise ValueError("changed priors")
    losses = {p: [] for p in FOLLOW}
    slices = defaultdict(list)
    support = Counter()
    for i, h in enumerate(load(folder, "test")):
        tr = {p: [] for p in FOLLOW}
        for p in FOLLOW:
            losses[p].append(score(h, p, fit, trace=tr[p]))
        slices["A" if i < HALF else "B"].append([losses[p][-1] for p in FOLLOW])
        person = defaultdict(list)
        for j, (t, key) in enumerate(bins(h)):
            if any(tr[p][j][0] != t for p in FOLLOW):
                raise ValueError("target misalignment")
            if key == "late" and abs(tr["clock"][j][1]-tr["trust"][j][1]) > 1e-14:
                raise ValueError("matched late trust invariant")
            person[key].append([tr[p][j][2] for p in FOLLOW])
        for key, group in person.items():
            support[key] += len(group)
            slices[key].append([fmean(v) for v in zip(*group)])
    if budget["scores"] != {k: digest(encode(v)) for k, v in losses.items()}:
        raise ValueError("changed predictions")
    risk = compare(losses, FOLLOW, REQUIRED, ("equal", "half", "uniform"), seed=44002)
    tables = {k: measure_rows(v, FOLLOW) for k, v in slices.items()}
    sign = {p: all(tables[s]["mean"]["trust"] < tables[s]["mean"][p] for s in ("A", "B"))
            for p in REQUIRED}
    passed = all(sign.values()) and all(risk["joint_pass"].values()) and risk["harm_pass"]
    return dict(protocol=PROTOCOL, status="PARTIAL", release="BLOCKED", priors=fit,
                all_numeric_checks=passed and budget["serve"]["strict_cost"] and budget["full"]["strict_cost"],
                risk=risk, direction_pass=sign, slices=tables, batches=support)


def run(kt, content, budget, result, replay=False):
    with TemporaryDirectory() as root:
        prepare(kt, content, root, follow=True)
        data = encode(evaluate(root, json.loads(Path(budget).read_bytes())))+b"\n"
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
