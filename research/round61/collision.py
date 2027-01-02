"""R61 post hoc synthetic test of candidate truncation and exact retrieval."""
from heapq import nlargest
import json
from operator import attrgetter
from random import Random

from . import noise


RULES = ("similarity", "truncate_first", "filter_first", "indexed")
SIZES = (0, 4, 32, 256, 4096)
K = noise.SLOTS


def build(pool):
    """Build a generic versioned index. Work unit = one input row visited."""
    table = {}
    size = 0
    for position, item in enumerate(pool):
        key = item.source, item.context, item.version
        table.setdefault(key, []).append((position, item))
        size += 1
    return table, size


def lookup(table):
    """Independent exact policy. Keep the first occurrence for tie ordering.

    As in noise.retrieve(..., "exact"), the source is claimed, not attested.
    A conflicting value quarantines that whole source, even if low ranked.
    """
    ranked = []
    visited = 0
    for source in noise.SOURCES:
        hits = table.get((source, 0, 2), ())
        if not hits:
            continue
        visited += len(hits)
        values = set()
        best = hits[0][1]
        for _, row in hits:
            values.add(row.value)
            if row.similarity > best.similarity:
                best = row
        if len(values) == 1:
            ranked.append((-best.similarity, hits[0][0], best))
    return tuple(row for _, _, row in sorted(ranked)[:K]), visited


def compare(pool):
    """Rank-only, truncate then filter, filter then truncate, indexed filter."""
    head = nlargest(K, pool, key=attrgetter("similarity"))
    table, built = build(pool)
    indexed, visited = lookup(table)
    exact = noise.retrieve(pool, "exact")
    if indexed != exact:
        raise ValueError("index retrieval differs from full exact scan")
    return dict(similarity=(tuple(head), 0, built),
                truncate_first=(noise.retrieve(head, "exact"), 0, built+len(head)),
                filter_first=(exact, 0, built),
                indexed=(indexed, built, visited))


def _totals():
    return {key: dict(correct=0, wrong=0, abstained=0, filled=0, build_rows=0,
                      read_rows=0, different_from_exact=0) for key in RULES}


def _add(totals, records, truth):
    results = compare(records)
    for rule, (selection, build_rows, read_rows) in results.items():
        s = totals[rule]
        s["build_rows"] += build_rows
        s["read_rows"] += read_rows
        s["different_from_exact"] += int(selection != results["filter_first"][0])
        s["filled"] += len(selection)
        answer = noise.vote(selection)
        s["abstained" if answer is None else
          "correct" if answer == truth else "wrong"] += 1


def report(n=128, sizes=SIZES):
    """Paired backgrounds. Each query gets an independent synthetic store."""
    sizes = tuple(sizes)
    if (type(n) is not int or n <= 0 or not sizes or
            any(type(k) is not int or k < 0 for k in sizes) or
            len(sizes) != len(set(sizes))):
        raise ValueError("positive query count and distinct nonnegative sizes required")
    rng = Random(noise.SEED)
    panels = {}
    cases = ("clean", "conflict")
    for case in cases:
        panels[case] = {name: {str(k): _totals() for k in sizes}
                        for name in ("low", "overlap")}
    for i in range(n):
        truth = i % 2
        rows = noise.fixture(rng, truth, copies=8)
        for name in ("low", "overlap"):
            # Matched foreign items and arrival order. Only similarity varies.
            # Overlap uses the same 400..999 range as relevant items.
            g = Random(noise.SEED + 1000 + i)
            foreign = []
            for j in range(max(sizes)):
                u = g.random()
                similarity = int(400*u) if name == "low" else 400+int(600*u)
                foreign.append(noise.Item("other", 2, 1, j % 2, similarity))
            for k in sizes:
                for case in cases:
                    _add(panels[case][name][str(k)], rows[case]+foreign[:k], truth)
    for values in panels.values():
        for level in values.values():
            for totals in level.values():
                for s in totals.values():
                    answered = n-s["abstained"]
                    s.update(coverage=answered/n, wrong_per_query=s["wrong"]/n,
                             accuracy=s["correct"]/answered if answered else None,
                             build_rows_per_store=s["build_rows"]/n,
                             read_rows_per_query=s["read_rows"]/n)
    return dict(status="PARTIAL", release="BLOCKED", seed=noise.SEED,
                queries_per_cell=n, candidate_slots=K, panels=panels,
                scope="Post hoc synthetic. Independent stores. No timing, tariff, integrity or human claim.",
                contrast="Truncate first filters only the top K raw rows. Filter first and indexed check all matching records before keeping up to K source votes. No backfill.",
                cost="Row visits, not comparisons inside sorting. Each scan counts its input. Truncate first adds a second scan of at most K rows. Index build visits the full store once. Lookup probes three keys and visits their hits. Hashing, memory, ordering and maintenance not priced.",
                limits="Both exact rules trust the supplied source key. A false claim can defeat both. Abstention is not correctness.")


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
