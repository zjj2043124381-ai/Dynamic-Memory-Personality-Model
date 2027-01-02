"""R64 sequential process meter. Two phases, three paired trials, eight arms.

Workers use research.round54.cost.worker and the R63 interface. R48 checks
source, model and outcome bytes on every isolated run. We change the order
only, then reuse the R41 prices, caps and paired gates and R50 verification.
A process bill covers this workload, not a complete deployment lifecycle.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.transfer_memory import ARMS
from research.round41.cost import summarize
from research.round48.cost import run_one
from research.round50 import cost
from research.round50.source import read


PHASES = ("serve", "full")


def schedule():
    """Six distinct starts. Each arm occupies opposite phase positions per pair."""
    order = {}
    for phase, offset in zip(PHASES, (0, 4), strict=True):
        order[phase] = []
        for trial in range(3):
            i = (offset + 3*trial) % len(ARMS)
            order[phase].append(list(ARMS[i:] + ARMS[:i]))
    return order


def _positions(rows, orders, *, to_legacy):
    # Position never enters the charge. Validate the observed schedule before
    # mapping to the old R41 ordering for its order-sensitive verifier. Convert
    # back immediately for publication. No reordering of the measured pairs.
    if set(rows) != set(ARMS):
        raise ValueError("missing or additional arm")
    for index, arm in enumerate(ARMS):
        for trial, (run, order) in enumerate(zip(rows[arm], orders, strict=True)):
            actual, legacy = order.index(arm), (index - 4*trial) % len(ARMS)
            before, after = (actual, legacy) if to_legacy else (legacy, actual)
            if (type(run["position"]) is not int or type(run["trial"]) is not int
                    or run["position"] != before or run["trial"] != trial):
                raise ValueError("unregistered position or trial")
            run["position"] = after


def _check(engine, lock, lock_id):
    if (not lock_id or lock["protocol"] != lock_id or lock["release"] != "BLOCKED"
            or lock["status"] != "PARTIAL" or lock["models"]["1"].get("frozen", False) is not False
            or len(engine.ARMS) != len(ARMS) or set(engine.ARMS) != set(ARMS)):
        raise ValueError("expected sequential R64 lock and eight arms")


def measure(test, output, lock, *, engine, module, lock_id):
    """Run once on a private test packet next to dev. Never replace a bill.

    module is the trusted Python module name for the R54 worker CLI. engine
    provides ARMS, subset(model, arm), fit(data, arm) and losses(data, model,
    arm). The fit must return identical bytes to the corresponding subset.
    """
    import psutil
    root, out = Path(test), Path(output)
    if out.exists():
        raise FileExistsError(out)
    _check(engine, lock, lock_id)
    dev = root.parent / "dev"
    if read(dev, "dev")[0] != lock["development"]:
        raise ValueError("training data mismatch")
    meta = read(root, "test")[0]
    sizes = {"test": (root/"blocks").stat().st_size, "dev": (dev/"blocks").stat().st_size}
    params = {a: encode(engine.subset(lock["models"]["1"], a)) for a in ARMS}
    bill = dict(status="PARTIAL", release="BLOCKED", lock=lock_id, lock_sha256=digest(encode(lock)),
                python=sys.version.split()[0], platform=sys.platform, psutil=psutil.__version__,
                dev=lock["development"], test=meta, module=module, packet_bytes=sizes,
                models={k: digest(v) for k, v in params.items()}, scores={}, order=schedule())
    with TemporaryDirectory(dir=root.parent) as tmp:
        folder = Path(tmp)
        for phase, orders in bill["order"].items():
            rows = {a: [] for a in ARMS}
            for trial, order in enumerate(orders):
                for pos, arm in enumerate(order):
                    if phase == "serve":
                        (folder/"params").write_bytes(params[arm])
                    result = run_one(module, root, phase, arm, folder/"scores",
                                     {"hashes": {"test": meta["sha256"]}},
                                     bill["models"][arm], bill["scores"])
                    rows[arm].append(dict(result, trial=trial, position=pos))
                print(phase, trial, flush=True)
            _positions(rows, orders, to_legacy=True)
            bill[phase] = summarize(rows, ARMS, ARMS[1:])
            _positions({a: v["runs"] for a, v in bill[phase]["arms"].items()},
                       orders, to_legacy=False)
    if read(root, "test")[0] != meta or read(dev, "dev")[0] != lock["development"]:
        raise ValueError("input drift")
    with out.open("xb") as target:
        target.write(encode(bill) + b"\n")
    return bill


def verify(bill, scores, meta, lock, *, engine, lock_id, module=None):
    """Check order, packet lengths and lock, then reprice all 48 observations."""
    try:
        _check(engine, lock, lock_id)
        if (bill["order"] != schedule() or bill["lock_sha256"] != digest(encode(lock))
                or not isinstance(bill["module"], str) or not bill["module"]
                or (module is not None and bill["module"] != module)):
            raise ValueError("meter schedule, lock or module")
        sizes = bill["packet_bytes"]
        if (set(sizes) != {"dev", "test"}
                or any(type(v) is not int or v <= 0 for v in sizes.values())):
            raise ValueError("invalid packet sizes")
        canonical = deepcopy(bill)
        for phase in PHASES:
            rows = {a: v["runs"] for a, v in canonical[phase]["arms"].items()}
            _positions(rows, bill["order"][phase], to_legacy=True)
            for arm, runs in rows.items():
                extra = (sizes["dev"] if phase == "full"
                         else len(encode(engine.subset(lock["models"]["1"], arm))))
                if any(run["payload_bytes"] != sizes["test"] + extra for run in runs):
                    raise ValueError("wrong logical payload size")
        return cost._verify(canonical, scores, meta, lock, arms=ARMS,
                            parameters=engine.subset, lock_id=lock_id)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("invalid R64 meter") from exc
