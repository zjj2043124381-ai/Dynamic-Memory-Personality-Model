"""Reading choices under counterbalanced scoring rubrics, DOI 10.3390/bs15040532.

Use the authors' version 1 workbook with python -B -m dmpm.restudy PATH.
No network access. Do not print or persist participant-level observations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from math import comb, fsum, isfinite
from pathlib import Path

SHA256 = "c020ca9d977b0bcdf995e97a7e3a4be2ddd001da1d6fe63716c9dd1070338650"
TOPICS = ("Geological Processes", "Inorganic Substances", "Crystalline Solids",
          "Elements", "Compounds")
CODES = ("GP", "IS", "CS", "Elmt", "Cmpd")
GROUPS = {"VariedPts": 34, "RevVariedPts": 35, "ConstantPts": 35, "NoPts": 32}
# Figure 1. Compounds always receives eight points in both varied groups.
HIGH = {"VariedPts": (1, 2), "RevVariedPts": (0, 3)}
LOW = {"VariedPts": HIGH["RevVariedPts"], "RevVariedPts": HIGH["VariedPts"]}


def randomization(a, b):
    """Exact conditional two-sided assignment test with fixed group sizes.

    Each input is the signed within-person contrast IS + CS - GP - Elmt
    in original, integer units, regardless of which rubric was assigned.
    Under the sharp null move the whole person, never individual clicks.
    """
    if not a or not b or any(type(v) is not int for v in chain(a, b)):
        raise ValueError("need two nonempty integer samples")
    m, n = len(a), len(a) + len(b)
    total = sum(a) + sum(b)
    observed = n * sum(a) - m * total
    counts = [Counter() for _ in range(m + 1)]
    counts[0][0] = 1
    for i, x in enumerate(chain(a, b)):
        for k in range(min(i + 1, m), 0, -1):
            for subtotal, multiplicity in counts[k - 1].items():
                counts[k][subtotal + x] += multiplicity
    denominator = comb(n, m)
    if sum(counts[m].values()) != denominator:
        raise ArithmeticError("assignment count mismatch")
    tail = sum(v for s, v in counts[m].items() if abs(n * s - m * total) >= abs(observed))
    return {"extreme": tail, "assignments": denominator, "p": tail / denominator}


def _columns():
    return (["RubricGroup"] + ["StudyChoice" + str(i) for i in range(1, 20)]
            + [prefix + code for prefix in ("Choice_", "StudyTimeMin_", "PropSA_")
               for code in CODES])


def load_rows(path):
    """Extract only group, choice, aggregate time and aggregate scoring fields."""
    from openpyxl import load_workbook

    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("expected RAVE1_Exp1.xlsx version 1")
    book = load_workbook(path, data_only=True, read_only=True, keep_links=False)
    try:
        sheet = book["RAVE1_Exp1"]
        records = sheet.values
        headers = next(records)
        required = _columns()
        if any(headers.count(c) != 1 for c in required):
            raise ValueError("source schema changed")
        indices = [headers.index(c) for c in required]
        rows = [{c: row[i] for c, i in zip(required, indices)} for row in records]
        if Counter(r["RubricGroup"] for r in rows) != GROUPS:
            raise ValueError("unexpected group sizes")
        return rows
    finally:
        book.close()


def _read(row):
    slots = [row["StudyChoice" + str(k)] for k in range(1, 20)]
    visits = [x for x in slots if x not in (None, ".")]
    if not visits or any(x not in TOPICS for x in visits):
        raise ValueError("missing trajectory or invalid concept")
    counts = [visits.count(t) for t in TOPICS]
    if counts != [row["Choice_" + c] for c in CODES]:
        raise ValueError("sequence disagrees with published totals")
    minutes = [row["StudyTimeMin_" + c] for c in CODES]
    scores = [row["PropSA_" + c] for c in CODES]
    if (any(not isfinite(x) or x < 0 for x in minutes)
            or any(not 0 <= x <= 1 for x in scores)):
        raise ValueError("invalid minutes or score")
    return {"first": [int(t == visits[0]) for t in TOPICS],
            "ever": [int(x > 0) for x in counts],
            "repeat": [max(0, x - 1) for x in counts],
            "visits": counts, "minutes": minutes, "score": scores}


def summarize(rows):
    pairs = [(r["RubricGroup"], _read(r)) for r in rows]
    if any(g not in GROUPS for g, _ in pairs):
        raise ValueError("unknown group")
    overall = {k: sum(sum(r[k]) for _, r in pairs) for k in ("visits", "ever", "repeat")}
    overall.update(people=len(pairs), unvisited=5 * len(pairs) - overall["ever"])
    groups = {g: [r for kind, r in pairs if kind == g] for g in HIGH}
    if not all(groups.values()):
        raise ValueError("both varied rubrics are required")
    sample = sum(map(len, groups.values()))
    results = {}
    for key in ("first", "ever", "repeat", "visits", "minutes", "score"):
        def subtotal(r, indices):
            return sum(r[key][i] for i in indices)

        high = fsum(subtotal(r, HIGH[g]) for g, records in groups.items() for r in records)
        low = fsum(subtotal(r, LOW[g]) for g, records in groups.items() for r in records)
        contrasts = [[subtotal(r, (1, 2)) - subtotal(r, (0, 3)) for r in records]
                     for records in groups.values()]
        # Two topics in each arm. The first choice is a single event.
        scale = 1 if key == "first" else 2
        a, b = contrasts
        equal = (fsum(a) / len(a) - fsum(b) / len(b)) / (2 * scale)
        row = dict(high_sum=high, low_sum=low, denominator=scale * sample,
                   observed_gap=(high - low) / (scale * sample), balanced_gap=equal)
        if key in ("first", "ever", "repeat"):
            row["randomization"] = randomization(a, b)
        results[key] = row
    tests = sorted((v["randomization"]["p"], k)
                   for k, v in results.items() if "randomization" in v)
    previous = 0.
    for i, (p_value, key) in enumerate(tests):
        previous = max(previous, min(1., (len(tests) - i) * p_value))
        results[key]["randomization"]["holm"] = previous
    return dict(overall=overall, varied_people=sample, outcomes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(load_rows(args.workbook)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
