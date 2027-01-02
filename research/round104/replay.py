"""Counterfactual audit against R86's second implementation. No worker writes."""
from collections import Counter, defaultdict
from math import ceil
from statistics import fmean
from research.round86.audit import Reference
from . import engine as e


def expect(wire, recent=False):
    reference = Reference("recent" if recent else "scan")
    output = bytearray()
    for event in wire[0]+wire[1]:
        if event[0] == "q":
            output.append(1+reference.ask(event).choice)
        else:
            reference.edit(event)
    return bytes(output), reference.operations


def check(actual, expected, work=None, edits=None):
    if actual != expected:
        raise ValueError("decision replay mismatch")
    if work is not None:
        for k in ("attempts", "withdrawals", "stale", "accepted",
                  "erased_slots", "written_bytes"):
            if work.get(k, 0) != edits.get(k, 0):
                raise ValueError("edit replay mismatch")
        if work.get("queries", 0)+work.get("memo_hits", 0) != len(actual):
            raise ValueError("query count mismatch")


def classify(answer, target):
    if answer == target:
        return "right" if target != -1 else "silent", 0
    if answer == -1:
        return "miss", 1
    return ("unwarranted" if target == -1 else "wrong"), 4


def panel(seeds, reuse):
    totals = {}
    for seed in seeds:
        wire, tags = e.traffic(seed, reuse)
        correct, edits = expect(wire)
        short, _ = expect(wire, recent=True)
        for arm in e.ARMS+e.BROKEN:
            out, work, space = e.play(wire, arm)
            if arm not in e.BROKEN:
                check(out, short if arm == "recent" else correct, work, edits)
            acc = totals.setdefault(arm, dict(counts=Counter(), work=Counter(), peak={},
                                              mismatches=Counter(), risks=[]))
            acc["work"].update(work)
            for k, v in space.items():
                acc["peak"][k] = max(v, acc["peak"].get(k, 0))
            person = defaultdict(Counter)
            for byte, ideal, (stage, owner, y) in zip(out, correct, tags, strict=True):
                row = person[owner]
                label, loss = classify(byte-1, y)
                row[label] += 1
                row["n"] += 1
                row["loss"] += loss
                row["reference_loss"] += classify(ideal-1, y)[1]
                if byte != ideal:
                    acc["mismatches"][stage] += 1
                if stage in ("withdrawn", "rollback", "awaiting_return") and byte:
                    row["released_after_withdrawal"] += 1
            for row in person.values():
                acc["counts"].update(row)
                acc["risks"].append(row["loss"]/row["n"])
                acc["counts"]["harmed"] += row["loss"] > row["reference_loss"]
                acc["counts"]["helped"] += row["loss"] < row["reference_loss"]
    for acc in totals.values():
        risk = sorted(acc.pop("risks"), reverse=True)
        acc.update(people=len(risk), mean=fmean(risk), worst_five_percent=fmean(risk[:ceil(.05*len(risk))]))
    return totals


def report(*, fresh=False):
    if type(fresh) is not bool:
        raise ValueError("fresh")
    seeds = e.FRESH if fresh else e.DEV
    out = {str(n): panel(seeds, n) for n in e.LOADS}
    return dict(status="PARTIAL", release="BLOCKED", synthetic=True, fresh=fresh,
                seeds=list(seeds), panels=out)
