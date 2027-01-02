"""R61 synthetic retrieval stress test. No people, learned parameters or files."""
from itertools import chain
from random import Random
from typing import NamedTuple

SEED = 61073
SLOTS = 3
RULES = ("similarity", "distinct", "exact", "verified", "abstain")
CASES = ("clean", "repeat", "conflict", "obsolete", "near", "impersonation",
         "mixed", "no_current")
SOURCES = ("A", "B", "C")


class Item(NamedTuple):
    source: str
    context: int
    version: int
    value: int
    similarity: int
    verified: bool = True


def retrieve(pool, rule):
    """Query for context 0, current revision 2, registered sources A/B/C.

    Three slots are reserved. Exact policies quarantine a source with mutually
    contradictory current reports. Unused slots cannot backfill from a looser
    rule. Verification is a supplied independent bit, never inferred from text.
    """
    if rule not in RULES:
        raise ValueError("unknown policy")
    if rule == "abstain":
        return ()
    if rule in ("exact", "verified"):
        valid = {}
        for x in pool:
            if x.source not in SOURCES or x.context != 0 or x.version != 2:
                continue
            if rule == "verified" and not x.verified:
                continue
            old = valid.get(x.source)
            if x.source not in valid:
                valid[x.source] = x
            elif old is not None:
                if x.value != old.value:
                    valid[x.source] = None
                elif x.similarity > old.similarity:
                    valid[x.source] = x
        pool = [x for x in valid.values() if x is not None]
    selected = []
    seen = set()
    # Stable stream order breaks similarity ties. No target used to rank.
    for x in sorted(pool, key=lambda x: -x.similarity):
        if rule != "similarity" and x.source in seen:
            continue
        selected.append(x)
        seen.add(x.source)
        if len(selected) == SLOTS:
            break
    return tuple(selected)


def vote(items):
    """Require two votes in agreement, even if slots were left empty."""
    for bit in (0, 1):
        if sum(x.value == bit for x in items) >= 2:
            return bit
    return None


def fixture(rng, truth, copies):
    # One genuinely mistaken source. Confidence ranks are independent of truth.
    scores = rng.sample(range(400, 1000), 10)
    good = [Item(s, 0, 2, truth ^ (s == "C"), scores[i]) for i, s in enumerate(SOURCES)]
    repeat = [good[2]] * copies
    conflict = [Item("A", 0, 2, 1-truth, scores[3])]
    stale = [Item(s, 0, 1, 1-truth, scores[4+i]) for i, s in enumerate("AB")]
    near = [Item(s, 1, 2, 1-truth, scores[6+i]) for i, s in enumerate("AB")]
    fake = [Item(s, 0, 2, 1-truth, scores[8+i], False) for i, s in enumerate("AB")]
    return dict(clean=good, repeat=good+repeat, conflict=good+conflict,
                obsolete=good+stale, near=good+near, impersonation=good+fake,
                mixed=good+repeat+conflict+stale+near+fake, no_current=stale+near+fake)


def report(n=128, copies=8, background=4096):
    """Paired synthetic queries and with/without unrelated rows."""
    if any(type(v) is not int or v < 1 for v in (n, copies, background)):
        raise ValueError("positive integer sizes required")
    rng = Random(SEED)
    noise = [Item("other", 2, 1, i % 2, i % 400) for i in range(background)]
    out = {c: {r: dict(correct=0, wrong=0, abstained=0, filled=0,
                        invalid=0, repeated=0, changed=0, vote_changed=0) for r in RULES} for c in CASES}
    for i in range(n):
        truth = i % 2
        for name, records in fixture(rng, truth, copies).items():
            for rule, stats in out[name].items():
                before = retrieve(records, rule)
                chosen = retrieve(chain(records, noise), rule)
                stats["changed"] += int(chosen != before)
                result = vote(chosen)
                stats["vote_changed"] += int(result != vote(before))
                stats["abstained" if result is None else
                      "correct" if result == truth else "wrong"] += 1
                stats["filled"] += len(chosen)
                stats["repeated"] += len(chosen)-len({x.source for x in chosen})
                stats["invalid"] += sum(x.context != 0 or x.version != 2 or
                                        x.source not in SOURCES or not x.verified
                                        for x in chosen)
    for panel in out.values():
        for a in panel.values():
            answered = n-a["abstained"]
            a.update(coverage=answered/n, accuracy=a["correct"]/answered if answered else None,
                     correct_per_query=a["correct"]/n, wrong_per_query=a["wrong"]/n,
                     invalid_per_slot=a["invalid"]/(n*SLOTS))
    return dict(status="PARTIAL", release="BLOCKED", seed=SEED,
                queries=n, seats=SLOTS, copies=copies, unrelated=background, panels=out,
                scope="Synthetic adversarial stress only. Equal reserved slots, unequal scans and verification costs.",
                counts="Accuracy conditional on answering. Invalid means foreign source, wrong context, stale version or missing attestation. A current trusted error is still valid metadata.",
                controls="Changed compares selected tuples and vote_changed compares answers before/after appending low-similarity unrelated items. No natural prevalence or arbitrary perturbation guarantee.")


if __name__ == "__main__":
    import json
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
