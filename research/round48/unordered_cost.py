"""Exploratory R48 tariff for unordered evidence. No external cache adapter.

Replaying recalculates scores, byte counts, rotations and arithmetic. A recorded
clock is an observation, not something that recomputing predictions can prove.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from dmpm import safe_strength
from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.unordered_strength import ARMS as NEW
from . import cost
from .cache import RECEIPT

CONTROLS = ("switch", "person48", "tuned", "step90", "equal", "fixed90",
            "q", "window", "adaptive")
ARMS = NEW+CONTROLS
GATE = ARMS[1:]
PHASES = ("serve", "full")
MODULE = "research.round48.unordered_cost"


def predictor(arm):
    if arm in NEW:
        from dmpm.unordered_strength import predict
        return predict
    if arm in CONTROLS:
        return safe_strength.predict
    raise ValueError("unknown unordered comparison arm")


def worker(folder, phase, arm, target):
    if phase not in PHASES:
        raise ValueError("unexpected phase")
    cost.worker(folder, phase, arm, target, predict=predictor(arm))


def _frozen():
    raw = Path(__file__).with_name("budget.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != RECEIPT:
        raise ValueError("changed original R48 receipt")
    return json.loads(raw)


def preflight(folder):
    """Score each native policy once outside the meter before any timed run."""
    old = _frozen()
    meta = cost.validate(folder)
    model = cost.fit(folder)
    if (meta != old["manifest"] or old["protocol"] != cost.LOCK
            or digest(encode(model)) != old["model"]):
        raise ValueError("changed packet, protocol or model")
    n = sum(meta["flow"][s] for s in "AB")
    targets = sum(meta["support"][s]["steps"] for s in "AB")
    days = sum(meta["support"][s]["days"] for s in "AB")
    methods = {a: predictor(a) for a in ARMS}
    scores = {a: [] for a in ARMS}
    seen = steps = 0
    for history in cost.histories(folder):
        for ts, _ in history:
            seen += bool(ts)
            steps += len(ts)
        for arm, fn in methods.items():
            scores[arm].append(fn(history, arm, model))
    if (not n or any(len(v) != n for v in scores.values())
            or (seen, steps) != (days, targets) or cost.validate(folder) != meta):
        raise ValueError("broken preflight coverage")
    hashes, sizes = {}, {}
    for arm, column in scores.items():
        raw = encode(column)
        hashes[arm], sizes[arm] = digest(raw), len(raw)
        if arm in CONTROLS and hashes[arm] != old["scores"][arm]:
            raise ValueError("native control score drift")
    valid = dict(receipt=RECEIPT, model=old["model"], accounts=n, targets=targets,
                 days=days, persisted_bytes=sizes, scores={a: hashes[a] for a in CONTROLS})
    return valid, hashes


def check(report, valid, scores):
    """Require fresh score hashes and all six matched receipts per contrast."""
    old = _frozen()
    if (report["status"] != "PARTIAL" or report["release"] != "BLOCKED"
            or report["exploratory"] is not True or report["protocol"] != cost.LOCK
            or report["validation"] != valid or valid["receipt"] != RECEIPT
            or valid["model"] != old["model"] or set(scores) != set(ARMS)
            or report["scores"] != scores or set(valid["persisted_bytes"]) != set(ARMS)
            or valid["scores"] != {a: old["scores"][a] for a in CONTROLS}
            or any(scores[a] != valid["scores"][a] for a in CONTROLS)):
        raise ValueError("wrong unordered scope or score receipt")
    for phase in PHASES:
        groups = old[phase]["arms"]
        payload = groups["switch"]["runs"][0]["payload_bytes"]
        current = report[phase]
        if set(current["arms"]) != set(ARMS):
            raise ValueError("wrong arm set")
        rows = {}
        for arm, group in current["arms"].items():
            size = valid["persisted_bytes"][arm]
            if arm in CONTROLS and size != groups[arm]["runs"][0]["persisted_bytes"]:
                raise ValueError("legacy output length changed")
            rows[arm] = []
            for r in group["runs"]:
                raw = {k: v for k, v in r.items() if k not in ("complete", "violations", "units")}
                if (any(type(raw[k]) is not int for k in ("trial", "position", "load_or_fit_cpu_ns",
                                                         "state_bytes", "payload_bytes", "persisted_bytes"))
                        or not 0 <= raw["load_or_fit_cpu_ns"] <= raw["cpu_ns"]
                        or raw["state_bytes"] != 0 or raw["payload_bytes"] != payload
                        or raw["persisted_bytes"] != size):
                    raise ValueError("invalid clock or byte counters")
                rows[arm].append(raw)
        if encode(cost.summarize(rows, ARMS, GATE)) != encode(current):
            raise ValueError("inconsistent unordered tariff")


def run(folder, output, replay=False):
    path = Path(output)
    if not replay and path.exists():
        raise FileExistsError(path)
    valid, scores = preflight(folder)
    if replay:
        check(json.loads(path.read_bytes()), valid, scores)
        return
    meta = cost.validate(folder)
    report = dict(status="PARTIAL", release="BLOCKED", exploratory=True, protocol=cost.LOCK,
                  validation=valid, scores=scores, python=sys.version.split()[0],
                  platform=sys.platform, psutil=cost.psutil.__version__)
    with TemporaryDirectory(dir=Path(folder).parent) as td:
        (Path(td)/"params").write_bytes(encode(cost.fit(folder)))
        for phase in PHASES:
            rows = {a: [] for a in ARMS}
            for trial in range(3):
                start = 4*trial
                for pos, arm in enumerate(ARMS[start:]+ARMS[:start]):
                    dst = Path(td)/f"{phase}-{trial}-{pos}"
                    r = cost.run_one(MODULE, folder, phase, arm, dst, meta, valid["model"], scores)
                    rows[arm].append(dict(r, trial=trial, position=pos))
                print(phase, trial, "complete", flush=True)
            report[phase] = cost.summarize(rows, ARMS, GATE)
    if cost.validate(folder) != meta:
        raise ValueError("changed packet during timing")
    check(report, valid, scores)
    with path.open("xb") as f:
        f.write(encode(report)+b"\n")


if __name__ == "__main__":
    if len(sys.argv) == 5:
        worker(*sys.argv[1:])
    else:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("folder")
        parser.add_argument("output")
        parser.add_argument("--replay", action="store_true")
        run(**vars(parser.parse_args()))
