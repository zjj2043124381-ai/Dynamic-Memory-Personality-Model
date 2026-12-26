"""Which ideas benefit from selective practice in Reilly et al.?

Offline reanalysis of two released recall tables. Participants, not idea
units, are the sampling units. All contrasts condition on the study text.
Input is read locally. Only aggregate results are returned.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, variance

SOURCES = {
    "exp1_recall.csv": "a7e62a901cae569b29b0e0363436965116dfff1a2f370809790ff3f3889e7447",
    "exp2_recall.csv": "0fc676073dbeb3131d66ff5695c9c4d9c06447ab8c32d0169f93c4bd4ae5edc1",
}
TARGET = {"RPm": "main", "RPp": "detail"}
GROUPS = (*TARGET, "NRP")
CATEGORIES = ("main", "detail", "other")
FLAG = {(1, 1, 0): "main", (1, 0, 1): "detail", (0, 0, 0): "other"}
FIELDS = ("p_id", "subjectGroup", "idea_units", "correct", "RP_any", "RP_imp", "RP_per")


def _binary(x):
    if x not in ("0", "0.0", "1", "1.0"):
        raise ValueError("expected a recorded binary flag")
    return int(x[0])


def scores(rows):
    """Collapse a complete person by unit table. Use the same labels in NRP."""
    units = {}
    assignments = {}
    people = {}
    for row in rows:
        if any(not isinstance(row.get(f), str) or not row[f].strip() for f in FIELDS):
            raise ValueError("missing field")
        person, arm, unit = (row[f].strip() for f in FIELDS[:3])
        if arm not in GROUPS or assignments.setdefault(person, arm) != arm:
            raise ValueError("invalid or changing assignment")
        flags = tuple(_binary(row[f]) for f in FIELDS[4:])
        if flags not in FLAG or units.setdefault(unit, FLAG[flags]) != FLAG[flags]:
            raise ValueError("inconsistent idea label")
        cells = people.setdefault(person, {})
        if unit in cells:
            raise ValueError("duplicate person x unit")
        cells[unit] = _binary(row["correct"])

    sizes = Counter(units.values())
    if set(sizes) != set(CATEGORIES):
        raise ValueError("need main, detail and other units")
    result = {a: [] for a in GROUPS}
    for person in sorted(people):
        cells = people[person]
        if len(cells) != len(units):
            raise ValueError("incomplete person x unit table")
        hits = Counter(units[u] for u, hit in cells.items() if hit)
        result[assignments[person]].append({k: hits[k] / sizes[k] for k in CATEGORIES})
    if any(len(v) < 2 for v in result.values()):
        raise ValueError("need at least two participants per group")
    return dict(sizes), result


def contrasts(sizes, arms):
    """Two practice groups versus control, with five outcomes per comparison.

    For controls, define target and complement as if they had been assigned
    to that practice condition. Compute specificity inside each person.
    """
    for arm, target in TARGET.items():
        rest = [k for k in CATEGORIES if k != target]
        total = sum(sizes[k] for k in rest)

        def outcomes(s):
            outside = math.fsum(s[k] * sizes[k] for k in rest) / total
            return {**s, "all_unpracticed": outside, "specificity": s[target] - outside}

        treated = [outcomes(p) for p in arms[arm]]
        controls = [outcomes(p) for p in arms["NRP"]]
        for key in treated[0]:
            yield arm, key, [p[key] for p in treated], [p[key] for p in controls]


def welch(treated, control, family):
    """Group difference in percentage points with approximate two-sided intervals."""
    from scipy.stats import t

    if type(family) is not int or family < 1:
        raise ValueError("invalid family size")
    a, b = variance(treated) / len(treated), variance(control) / len(control)
    if a + b == 0:
        raise ValueError("Welch interval undefined for two constant groups")
    df = (a + b) ** 2 / (a**2 / (len(treated) - 1) + b**2 / (len(control) - 1))
    effect = 100 * (mean(treated) - mean(control))

    def ci(m):
        radius = float(t.isf(.025 / m, df)) * math.sqrt(a + b) * 100
        return [effect - radius, effect + radius]

    return dict(practice=100 * mean(treated), control=100 * mean(control),
                difference_pp=effect, df=df, nominal95=ci(1), simultaneous95=ci(family))


def analyze(directory):
    """Verify both released files before estimating the family of 20 contrasts."""
    tables = {}
    for name, expected in SOURCES.items():
        path = Path(directory) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"expected original file bytes for {name}")
        with path.open(encoding="utf-8-sig", newline="") as f:
            sizes, groups = scores(csv.DictReader(f))
        tables[name] = (sizes, groups, list(contrasts(sizes, groups)))
    family = sum(len(c) for _, _, c in tables.values())
    out = {"family_size": family, "experiments": {}}
    for name, (sizes, groups, cases) in tables.items():
        out["experiments"][name] = {
            "units": sizes, "people": {a: len(v) for a, v in groups.items()},
            "effects": {f"{a}-{k}": welch(x, y, family) for a, k, x, y in cases},
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing both recall CSVs")
    print(json.dumps(analyze(parser.parse_args().directory), indent=2, allow_nan=False))
