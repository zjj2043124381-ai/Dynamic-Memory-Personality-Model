"""Matched post-hoc cache benchmark. Does not change the original tariff or policy.

Three rotations per phase. Adjacent native/cache pairs reverse their execution
order by trial, position and phase. Measure both implementations on both phases.
All workers pay for inputs, imports, building the cache, expansion and output.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from . import cache, cost

MODES = ("native", "cache")
PHASES = ("serve", "full")
MODULE = {"native": "research.round48.cost", "cache": "research.round48.cache"}


def order(phase, trial, pos):
    odd = (PHASES.index(phase)+trial+pos) % 2
    return MODES[::-1] if odd else MODES


def aggregate(rows, phase):
    out = {}
    for mode in MODES:
        if set(rows[mode]) != set(cache.ARMS):
            raise ValueError("missing arm")
        for arm, receipts in rows[mode].items():
            for r in receipts:
                if (r["slot"] != order(phase, r["trial"], r["position"]).index(mode)
                        or r["state_bytes"] != 0):
                    raise ValueError("wrong implementation order or checkpoint charge")
        out[mode] = cost.summarize(rows[mode], cache.ARMS, cache.GATE)
    if set(rows) != set(MODES):
        raise ValueError("comparison drift")
    savings = {}
    for arm in cache.ARMS:
        old, new = [out[k]["arms"][arm] for k in MODES]
        ok = all(out[k]["within_caps"] for k in MODES)
        savings[arm] = dict(
            strict=ok and new["median_cpu_ns"] <= old["median_cpu_ns"]
            and all(x["units"] <= y["units"] for x, y in zip(new["runs"], old["runs"], strict=True)),
            fraction=1-new["median_units"]/old["median_units"] if ok else None)
    return dict(**out, savings=savings)


def check(data, validation):
    if (data["validation"] != validation or not data["exploratory"] or data["release"] != "BLOCKED"
            or data["status"] != "PARTIAL" or data["protocol"] != cost.LOCK):
        raise ValueError("wrong cache report")
    original = json.loads(Path(__file__).with_name("budget.json").read_bytes())
    for phase in PHASES:
        obj = data[phase]
        for mode in MODES:
            for arm, row in obj[mode]["arms"].items():
                before = original[phase]["arms"][arm]["runs"][0]
                for run in row["runs"]:
                    load = run["load_or_fit_cpu_ns"]
                    if (type(load) is not int or not 0 <= load <= run["cpu_ns"]
                            or any(type(run[k]) is not int or run[k] != before[k]
                                   for k in ("payload_bytes", "persisted_bytes", "state_bytes"))):
                        raise ValueError("inconsistent input, output or CPU")
        rows = {m: {a: [{k: v for k, v in r.items() if k not in ("units", "complete", "violations")}
                         for r in g["runs"]] for a, g in obj[m]["arms"].items()} for m in MODES}
        if aggregate(rows, phase) != obj:
            raise ValueError("inconsistent paired benchmark")


def run(folder, output, replay=False):
    path = Path(output)
    if not replay and path.exists():
        raise FileExistsError(path)
    valid = cache.preflight(folder)
    print("trajectories verified", valid["targets"], valid["unique_topics"], flush=True)
    if replay:
        check(json.loads(path.read_bytes()), valid)
        return
    meta = cost.validate(folder)
    report = dict(status="PARTIAL", release="BLOCKED", exploratory=True, protocol=cost.LOCK,
                  validation=valid, python=sys.version.split()[0],
                  psutil=cost.psutil.__version__, platform=sys.platform)
    scores = valid["scores"].copy()
    with TemporaryDirectory(dir=Path(folder).parent) as td:
        (Path(td)/"params").write_bytes(encode(cost.fit(folder)))
        for phase in PHASES:
            rows = {m: {a: [] for a in cache.ARMS} for m in MODES}
            for trial in range(3):
                start = 4*trial
                for pos, a in enumerate(cache.ARMS[start:]+cache.ARMS[:start]):
                    for slot, mode in enumerate(order(phase, trial, pos)):
                        dst = Path(td)/f"{phase}-{trial}-{pos}-{slot}"
                        counters = cost.run_one(MODULE[mode], folder, phase, a, dst,
                                                meta, valid["model"], scores)
                        rows[mode][a].append(dict(counters, trial=trial, position=pos, slot=slot))
                print(phase, trial, "complete", flush=True)
            report[phase] = aggregate(rows, phase)
    if scores != valid["scores"] or cost.validate(folder) != meta:
        raise ValueError("modified model or inputs")
    check(report, valid)
    with path.open("xb") as f:
        f.write(encode(report)+b"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("output")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(**vars(args))
    print(digest(Path(args.output).read_bytes()))
