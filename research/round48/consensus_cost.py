"""Exploratory FOLLOWUP tariff. Keep the historical R48 billing ledger intact.

Run with the sealed packet and a new output path. --replay recomputes score
vectors and checks all receipts without starting any timing processes.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from . import cache, cost

MAIN = "consensus"
GATE = cache.ARMS
ARMS = (MAIN, *GATE)
PHASES = ("serve", "full")
MODULE = "research.round48.consensus_cost"


def predict(history, arm, fit, *, trace=None):
    if arm == MAIN:
        from dmpm.consensus_strength import predict as forecast
        return cache._reuse(history, arm, fit, forecast, True, trace)
    return cache.predict(history, arm, fit, trace=trace)


def worker(folder, phase, arm, target):
    if phase not in PHASES or arm not in ARMS:
        raise ValueError("invalid follow-up worker")
    cost.worker(folder, phase, arm, target, predict=predict)


def preflight(folder):
    """All old traces and nine hashes are checked by the shared cache audit."""
    from dmpm.consensus_strength import predict as forecast

    baseline = cache.preflight(folder)
    model = cost.fit(folder)
    if digest(encode(model)) != baseline["model"]:
        raise ValueError("prior changed during preflight")
    values = []
    for h in cost.histories(folder):
        original, cached = [], []
        ref = forecast(h, MAIN, model, trace=original)
        value = predict(h, MAIN, model, trace=cached)
        if ref != value or original != cached:
            raise ValueError("cached consensus trace or score differs")
        values.append(value)
    if len(values) != baseline["accounts"]:
        raise ValueError("incomplete consensus coverage")
    body = encode(values)
    return baseline, digest(body), len(body)


def check(report, baseline, candidate, candidate_bytes):
    """Verify the new ledger against the prior measurements and live replay."""
    if (report["status"] != "PARTIAL" or report["release"] != "BLOCKED"
            or report["exploratory"] is not True or report["protocol"] != cost.LOCK
            or report["validation"] != baseline or set(baseline["scores"]) != set(GATE)
            or report["scores"] != {**baseline["scores"], MAIN: candidate}):
        raise ValueError("incorrect follow-up scope or scores")
    old = Path(__file__).with_name("budget.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(old) != cache.RECEIPT or baseline["receipt"] != cache.RECEIPT:
        raise ValueError("wrong R48 receipt")
    source = json.loads(old)
    if (baseline["model"] != source["model"] or
            any(baseline["scores"][k] != source["scores"][k] for k in GATE)):
        raise ValueError("historical control drift")
    for phase in PHASES:
        prior = source[phase]["arms"]
        payload = prior["switch"]["runs"][0]["payload_bytes"]
        current = report[phase]
        rows = {}
        for arm, group in current["arms"].items():
            size = (candidate_bytes if arm == MAIN else
                    prior[arm]["runs"][0]["persisted_bytes"])
            runs = []
            for r in group["runs"]:
                keys = ("trial", "position", "load_or_fit_cpu_ns", "state_bytes")
                if (any(type(r[k]) is not int for k in keys)
                        or not 0 <= r["load_or_fit_cpu_ns"] <= r["cpu_ns"]
                        or r["state_bytes"] != 0 or r["payload_bytes"] != payload
                        or r["persisted_bytes"] != size):
                    raise ValueError("unexpected byte or clock counters")
                runs.append({k: v for k, v in r.items()
                             if k not in ("complete", "violations", "units")})
            rows[arm] = runs
        if cost.summarize(rows, ARMS, GATE) != current:
            raise ValueError("inconsistent follow-up charges")


def run(folder, output, replay=False):
    path = Path(output)
    if not replay and path.exists():
        raise FileExistsError(path)
    valid, candidate, size = preflight(folder)
    metadata = cost.validate(folder)
    if replay:
        check(json.loads(path.read_bytes()), valid, candidate, size)
        return
    scores = {**valid["scores"], MAIN: candidate}
    report = dict(status="PARTIAL", release="BLOCKED", exploratory=True, protocol=cost.LOCK,
                  validation=valid, scores=scores, python=sys.version.split()[0],
                  platform=sys.platform, psutil=cost.psutil.__version__)
    with TemporaryDirectory(dir=Path(folder).parent) as td:
        (Path(td)/"params").write_bytes(encode(cost.fit(folder)))
        for phase in PHASES:
            rows = {arm: [] for arm in ARMS}
            for trial in range(3):
                start = 4*trial
                for pos, arm in enumerate(ARMS[start:]+ARMS[:start]):
                    dst = Path(td)/f"{phase}-{trial}-{pos}"
                    r = cost.run_one(MODULE, folder, phase, arm, dst, metadata, valid["model"], scores)
                    rows[arm].append(dict(r, trial=trial, position=pos))
                print(phase, trial, "complete", flush=True)
            report[phase] = cost.summarize(rows, ARMS, GATE)
    if cost.validate(folder) != metadata:
        raise ValueError("packet modified during follow-up")
    check(report, valid, candidate, size)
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
