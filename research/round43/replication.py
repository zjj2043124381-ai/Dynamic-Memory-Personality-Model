"""R43B. Disjoint-account replication and replay-sensitive matched contrasts."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import json

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.evidence_memory import score, WARM, priors
from dmpm.repeat_guard import run, ARMS, GATE, LOCAL
from .cost import manifest_for, load
from .evaluate import budget_check, compare, measure_rows
from .source import QUOTA, prepare, second

PROTOCOL = "d7bfa8a186d08343c952628f2d912b8f13920139"


def selections(trace):
    """Subgroups for reporting only. Never select actions from completed runs."""
    keys = defaultdict(list)
    seen_repeat = False
    matched = False
    streak = last_lag = 0
    for t, row in enumerate(trace):
        _, repeat, trigger, length, lag, _, _ = row
        seen_repeat |= repeat
        if t < WARM:
            continue
        keys["repeat" if repeat else "new"].append(t)
        if not seen_repeat:
            keys["prefix"].append(t)
        if trigger:
            keys["triggered"].append(t)
        if length:
            streak = streak+1 if lag == last_lag else 1
        else:
            streak = 0
        last_lag = lag
        matched |= streak >= 3
    keys["with_run" if matched else "without_run"] = list(range(WARM, len(trace)))
    return keys


def examine(panel, model):
    groups, counts = defaultdict(list), Counter()
    scores = {p: [] for p in ARMS}
    max_error = 0.
    for h in panel:
        traces = {p: [] for p in ARMS}
        for p in ARMS:
            v = run(h, p, model, traces[p])
            if p not in LOCAL:
                max_error = max(max_error, abs(v-score(h, p, model)))
            scores[p].append(v)
        for k, positions in selections(traces["guard"]).items():
            counts[k] += len(positions)
            groups[k].append([fmean(traces[p][t][0] for t in positions) for p in ARMS])
        for t in range(WARM, len(h)):
            x, y = traces["guard"][t], traces["local_fixed"][t]
            if not x[2] and x[6] != y[6]:
                raise ValueError("unmatched untriggered prediction")
            if x[2]:
                counts["confirmed_after_prediction"] += int(bool(x[3]))
    if max_error > 1e-12:
        raise ValueError("reference parity failed")
    return scores, dict(counts=counts, max_error=max_error, groups={
        g: measure_rows(rows, ARMS) for g, rows in groups.items()})


def evaluate(folder, path):
    budget = json.loads(Path(path).read_bytes())
    budget_check(budget, ARMS, GATE)
    if budget["manifest"] != manifest_for(folder, True):
        raise ValueError("wrong samples")
    fit = priors(load(folder, "fit"))
    if budget["models"] != dict.fromkeys(ARMS, digest(encode(fit))):
        raise ValueError("fit mismatch")
    panel = json.loads((Path(folder)/"second").read_bytes())
    if len(panel) != QUOTA["test"]:
        raise ValueError("missing accounts")
    scores, audit = examine(panel, fit)
    if {p: digest(encode(v)) for p, v in scores.items()} != budget["scores"]:
        raise ValueError("score mismatch")
    risk = compare(scores, ARMS, GATE, ("uniform", "source", "local_fixed"), 43002)
    subset = audit["groups"]["without_run"]["mean"]
    robust = subset["guard"] < subset["local_fixed"]
    return dict(protocol=PROTOCOL, release="BLOCKED", status="PARTIAL", risk=risk,
                diagnostics=audit, gain_without_runs=robust, all_numeric_checks=bool(
                    robust and risk["harm_pass"] and all(risk["joint_pass"].values())
                    and budget["serve"]["strict_cost"] and budget["full"]["strict_cost"]))


def main(source, budget, result, content=None):
    if content:
        with TemporaryDirectory() as folder:
            prepare(source, content, folder)
            second(source, content, folder)
            body = encode(evaluate(folder, budget))+b"\n"
        if Path(result).read_bytes() != body:
            raise ValueError("aggregate mismatch")
    else:
        body = encode(evaluate(source, budget))+b"\n"
        with Path(result).open("xb") as f:
            f.write(body)
    print("replayed" if content else "created", digest(body))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("budget")
    parser.add_argument("result")
    parser.add_argument("--content")
    main(**vars(parser.parse_args()))
