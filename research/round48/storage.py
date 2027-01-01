"""R48 fixed-codec retention audit. No account rows leave this module.

A compact checkpoint stores the policy snapshot. The archive stores that same
snapshot and every nonempty, released context batch, matching the archive arm.
Timing and memory of the audit harness are outside the service tariff. Byte
peaks are maxima over accounts at the named checkpoint, not process RSS.
"""
import json

from dmpm.activation_cost import encode
from dmpm.safe_strength import State


def _totals():
    return dict(n=0, compact_bytes=0, archive_bytes=0,
                compact_peak_bytes=0, archive_peak_bytes=0)


def _save(state, log, totals):
    """Save and reload both exact payloads, including the frozen coefficient."""
    snap = state.snapshot()
    small = encode(snap)
    large = encode({"state": snap, "history": log})
    compact = State.restore(json.loads(small))
    obj = json.loads(large)
    archive = State.restore(obj["state"])
    if (encode(compact.snapshot()) != small or
            encode({"state": archive.snapshot(), "history": obj["history"]}) != large):
        raise ValueError("checkpoint did not round trip")
    totals["n"] += 1
    for key, payload in (("compact", small), ("archive", large)):
        totals[key+"_bytes"] += len(payload)
        peak = key+"_peak_bytes"
        totals[peak] = max(totals[peak], len(payload))
    return compact, archive, obj["history"]


def _account(history, fit, report):
    stream, log, probes = State(), [], []
    resumed = None
    for targets, context in history:
        if targets:
            if resumed is None:
                compact, archive, log = _save(stream, log, report["first_target"])
                resumed = (compact, archive)
            # The harness records only the question and number of already
            # released batches. Multiple target days may share that offset.
            for k, _ in targets:
                p = stream.forecast(k, fit)
                if any(other.forecast(k, fit) != p for other in resumed):
                    raise ValueError("resumed forecast mismatch")
                probes.append((len(log), k, p))
            report["targets"] += len(targets)
        if context:
            batch = [list(row) for row in context]
            stream.update(batch, fit)
            if resumed is not None:
                for other in resumed:
                    other.update(batch, fit)
            log.append(batch)
            report["released"] += len(batch)

    compact, archive, saved = _save(stream, log, report["end"])
    # Separate cold replay from the serialized log. No model state or
    # target outcome enters this path. Check even trailing unscored updates.
    fresh = State()
    offset = 0
    for stop, k, p in probes:
        while offset < stop:
            fresh.update(saved[offset], fit)
            offset += 1
        if fresh.forecast(k, fit) != p:
            raise ValueError("archive replay forecast mismatch")
        report["replayed_targets"] += 1
    for batch in saved[offset:]:
        fresh.update(batch, fit)
    expected = encode(stream.snapshot())
    for other in (fresh, compact, archive, *(resumed or ())):
        if encode(other.snapshot()) != expected:
            raise ValueError("final state mismatch")


def audit(histories, fit):
    """Consume account histories once. Fail closed on any replay disagreement.

    first_target precedes all updates on the first scored day. Accounts with
    no scored days contribute only at end. Only forward use is tested. Equal
    snapshots can still require different predictions after the same removal.
    """
    report = dict(status="PARTIAL", release="BLOCKED", accounts=0, targets=0,
                  released=0, replayed_targets=0, checkpoints=["first_target", "end"],
                  first_target=_totals(), end=_totals())
    for history in histories:
        _account(history, fit, report)
        report["accounts"] += 1
    return report
