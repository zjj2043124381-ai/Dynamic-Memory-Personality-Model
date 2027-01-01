"""Exploratory R48 tariff for unordered evidence. Native by default.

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
GUARD = "guard10"
GUARD_ARMS = (GUARD, *GATE)
NATIVE_RECEIPT = "989528ef7481c73dea57ad6a02767bfe1de3fa22ceba8c8f9ac95b16eaeea98b"
FACTORIAL_RECEIPT = "44bffd7f96d47abf9c554f2df7f90725419e3082216c12042fd7b97aaa4c122c"
PHASES = ("serve", "full")
MODULE = "research.round48.unordered_cost"


def predictor(arm):
    if arm == GUARD:
        from dmpm.day_guard import predict
        return predict
    if arm in NEW:
        from dmpm.unordered_strength import predict
        return predict
    if arm in CONTROLS:
        return safe_strength.predict
    raise ValueError("unknown unordered comparison arm")


def worker(folder, phase, arm, target):
    if phase not in PHASES or arm not in ARMS:
        raise ValueError("unexpected native phase or arm")
    cost.worker(folder, phase, arm, target, predict=predictor(arm))


def _frozen():
    raw = Path(__file__).with_name("budget.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != RECEIPT:
        raise ValueError("changed original R48 receipt")
    return json.loads(raw)


def _reference(guard):
    """Keep all eleven controls pinned when replacing the primary candidate."""
    ref = Path(__file__).with_name("unordered_budget.json").read_bytes()
    if digest(ref) != NATIVE_RECEIPT:
        raise ValueError("native batch changed")
    expected = json.loads(ref)["scores"]
    if guard:
        raw = Path(__file__).with_name("factorial.json").read_bytes()
        if digest(raw) != FACTORIAL_RECEIPT:
            raise ValueError("factorial batch changed")
        del expected[ARMS[0]]
        expected[GUARD] = json.loads(raw)["scores"]["10"]
    return expected


def preflight(folder, *, adapter=None, guard=False):
    """Score each native policy once outside the meter before any timed run."""
    if guard and adapter is None:
        raise ValueError("guard requires common reuse")
    arms = GUARD_ARMS if guard else ARMS
    expected = _reference(guard) if adapter is not None else None
    old = _frozen()
    meta = cost.validate(folder)
    model = cost.fit(folder)
    if (meta != old["manifest"] or old["protocol"] != cost.LOCK
            or digest(encode(model)) != old["model"]):
        raise ValueError("changed packet, protocol or model")
    n = sum(meta["flow"][s] for s in "AB")
    targets = sum(meta["support"][s]["steps"] for s in "AB")
    days = sum(meta["support"][s]["days"] for s in "AB")
    methods = {a: predictor(a) for a in arms}
    scores = {a: [] for a in arms}
    seen = steps = 0
    for history in cost.histories(folder):
        for ts, _ in history:
            seen += bool(ts)
            steps += len(ts)
        for arm, fn in methods.items():
            if adapter is None:
                value = fn(history, arm, model)
            else:
                trace, other = [], []
                value = fn(history, arm, model, trace=trace)
                if adapter(history, arm, model, trace=other) != value or other != trace:
                    raise ValueError("shared adapter changed trace or score")
            scores[arm].append(value)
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
    if adapter is not None:
        valid["adapter"] = "common_day_topic_v1"
        if hashes != expected:
            raise ValueError("reference scores changed")
        valid["native_receipt"] = NATIVE_RECEIPT
        if guard:
            valid["factorial_receipt"] = FACTORIAL_RECEIPT
    return valid, hashes


def check(report, valid, scores, *, guard=False):
    """Require fresh score hashes and all six matched receipts per contrast."""
    old = _frozen()
    arms = GUARD_ARMS if guard else ARMS
    if guard and (valid.get("adapter") != "common_day_topic_v1"
                  or valid.get("native_receipt") != NATIVE_RECEIPT
                  or valid.get("factorial_receipt") != FACTORIAL_RECEIPT
                  or scores != _reference(True)):
        raise ValueError("wrong guard reference")
    if (report["status"] != "PARTIAL" or report["release"] != "BLOCKED"
            or report["exploratory"] is not True or report["protocol"] != cost.LOCK
            or report["validation"] != valid or valid["receipt"] != RECEIPT
            or valid["model"] != old["model"] or set(scores) != set(arms)
            or report["scores"] != scores or set(valid["persisted_bytes"]) != set(arms)
            or valid["scores"] != {a: old["scores"][a] for a in CONTROLS}
            or any(scores[a] != valid["scores"][a] for a in CONTROLS)):
        raise ValueError("wrong unordered scope or score receipt")
    for phase in PHASES:
        groups = old[phase]["arms"]
        payload = groups["switch"]["runs"][0]["payload_bytes"]
        current = report[phase]
        if set(current["arms"]) != set(arms):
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
        if encode(cost.summarize(rows, arms, GATE)) != encode(current):
            raise ValueError("inconsistent unordered tariff")


def run(folder, output, replay=False, *, common=False, guard=False):
    if guard and not common:
        raise ValueError("--guard requires --common")
    arms = GUARD_ARMS if guard else ARMS
    path = Path(output)
    if not replay and path.exists():
        raise FileExistsError(path)
    if common:
        from . import unordered_common
        module = unordered_common.__name__
        valid, scores = preflight(folder, adapter=unordered_common.predict, guard=guard)
    else:
        module = MODULE
        valid, scores = preflight(folder)
    if replay:
        check(json.loads(path.read_bytes()), valid, scores, guard=guard)
        return
    meta = cost.validate(folder)
    report = dict(status="PARTIAL", release="BLOCKED", exploratory=True, protocol=cost.LOCK,
                  validation=valid, scores=scores, python=sys.version.split()[0],
                  platform=sys.platform, psutil=cost.psutil.__version__)
    with TemporaryDirectory(dir=Path(folder).parent) as td:
        (Path(td)/"params").write_bytes(encode(cost.fit(folder)))
        for phase in PHASES:
            rows = {a: [] for a in arms}
            for trial in range(3):
                start = 4*trial
                for pos, arm in enumerate(arms[start:]+arms[:start]):
                    dst = Path(td)/f"{phase}-{trial}-{pos}"
                    r = cost.run_one(module, folder, phase, arm, dst, meta, valid["model"], scores)
                    rows[arm].append(dict(r, trial=trial, position=pos))
                print(phase, trial, "complete", flush=True)
            report[phase] = cost.summarize(rows, arms, GATE)
    if cost.validate(folder) != meta:
        raise ValueError("changed packet during timing")
    check(report, valid, scores, guard=guard)
    with path.open("xb") as f:
        f.write(encode(report)+b"\n")


def main(argv):
    if len(argv) == 4 and argv[1] in PHASES and argv[2] in ARMS:
        return worker(*argv)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("output")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--common", action="store_true")
    parser.add_argument("--guard", action="store_true")
    args = parser.parse_args(argv)
    if args.guard and not args.common:
        parser.error("--guard requires --common")
    return run(**vars(args))


if __name__ == "__main__":
    main(sys.argv[1:])
