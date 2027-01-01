"""R49 read-only tariff audit against replayed inputs, scores and model.

No worker, timing, NumPy or psutil import. The raw counters are measurements,
not a signed log: this verifies their consequences, not their authenticity.
"""
from math import isfinite
from statistics import median

from dmpm.account_holdout import CAPS, digest, metering
from dmpm.activation_cost import encode
from dmpm.matched_memory import ARMS, GATE


# Independently pin the release that held the calibration and frozen protocol.
LOCK = "2704b6356814c37a6fa2a8a06d33edebd1431736"
PHASES = ("serve", "full")
RAW = ("trial", "position", "cpu_ns", "elapsed_fit_ns", "elapsed_ns",
       "peak_rss_bytes", "payload_bytes", "persisted_bytes", "read_bytes", "write_bytes")


def _sha(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value))


def _phase(phase, lengths):
    """Reprice each R37 row. Compare exact JSON types, not 1 == True."""
    rows = {}
    payloads = set()
    good = True
    for slot, arm in enumerate(ARMS):
        runs = []
        for trial, saved in enumerate(phase["arms"][arm]["runs"]):
            raw = {k: saved[k] for k in RAW}
            if (type(raw["trial"]) is not int or raw["trial"] != trial or
                    type(raw["position"]) is not int or
                    raw["position"] != (slot-4*trial) % len(ARMS)):
                raise ValueError("invalid trial order or rotation")
            if (type(raw["persisted_bytes"]) is not int or raw["persisted_bytes"] != lengths[arm]
                    or type(raw["payload_bytes"]) is not int or raw["payload_bytes"] <= 0
                    or type(raw["elapsed_fit_ns"]) is not int or raw["elapsed_fit_ns"] < 0
                    or raw["elapsed_fit_ns"] > raw["cpu_ns"]):
                raise ValueError("inconsistent payload, fit time or result size")
            payloads.add(raw["payload_bytes"])
            runs.append(dict(raw, **metering(raw)))
        if len(runs) != 3:
            raise ValueError("three rotations required")
        complete = all(x["complete"] for x in runs)
        good &= complete and all(not x["violations"] for x in runs)
        rows[arm] = dict(runs=runs,
                         median_cpu_ns=median(x["cpu_ns"] for x in runs) if complete else None,
                         median_units=median(x["units"] for x in runs) if complete else None)
    if len(payloads) != 1:
        raise ValueError("unequal phase input sizes")
    main = rows["selective"]
    passed = {arm: good and main["median_cpu_ns"] <= rows[arm]["median_cpu_ns"]
              and all(x["units"] <= y["units"] for x, y in
                      zip(main["runs"], rows[arm]["runs"], strict=True))
              for arm in ARMS[1:]}
    rebuilt = dict(status="PARTIAL", release="BLOCKED", lifecycle="BLOCKED", caps=CAPS,
                   within_caps=good, paired_cost_pass=passed, strict_cost=all(passed.values()),
                   arms=rows)
    if encode(rebuilt) != encode(phase):
        raise ValueError("derived tariff fields disagree with raw counters")
    return passed


def verify(budget, scores, meta, model_digest):
    """Return deployment-only passes after checking every arm in both phases."""
    try:
        if (budget["status"] != "PARTIAL" or budget["release"] != "BLOCKED"
                or budget["lock"] != LOCK or not _sha(model_digest)
                or budget["model"] != model_digest or meta["stage"] != "final"
                or type(meta["scored"]) is not int or meta["scored"] <= 0
                or any(not _sha(meta["hashes"][k]) for k in ("blocks", "counts"))
                or encode(meta) != encode(budget["manifest"])
                or set(scores) != set(ARMS) or set(budget["scores"]) != set(ARMS)):
            raise ValueError("unmatched R49 inputs, lock, model or arms")
        lengths = {}
        for arm in ARMS:
            v = scores[arm]
            if len(v) != meta["scored"] or any(
                    type(x) not in (float, int) or not isfinite(x) or not 0 <= x <= 1 for x in v):
                raise ValueError("expected aligned Brier losses")
            encoded = encode(v)
            if digest(encoded) != budget["scores"][arm]:
                raise ValueError("nonidentical score bytes")
            lengths[arm] = len(encoded)
        phases = [_phase(budget[key], lengths) for key in PHASES]
        return {arm: all(phase[arm] for phase in phases) for arm in GATE}
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("malformed R49 cost ledger") from exc
