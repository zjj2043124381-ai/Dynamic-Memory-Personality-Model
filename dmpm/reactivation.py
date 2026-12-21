"""Audit the public Beron et al. peripheral-memory data, OSF 4fu9q.

Read local CSVs only. Report per-person contrasts and source discrepancies.
These estimates do not reproduce the paper's mixed-effects probit model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from random import Random
from statistics import NormalDist, fmean

# In order: face table, object table. Experiment 2 really has matching bytes.
HASHES = (
    ("779d4989ada2985b8d39c7c659979d9cac923d3b4f2eaded24f6befe1e8878de",
     "109bfa7b7e5262dae2adb6bbe0854858aa29bb55a34bfa0b68b008babe970029"),
    ("049b706433acf20dc915ff7b5693e3dd20d13dd96de0c13886871d80ba5d2ae1",
     "049b706433acf20dc915ff7b5693e3dd20d13dd96de0c13886871d80ba5d2ae1"),
    ("c1449542a387e1d67fc8c1cf9c2e0571aee1378af242dc2bcf81251efc0ab1bf",
     "0a24edb8deb5e382380f0e1a4b07300081ac80b6e6a95b089a6545e7df560a6a"),
    ("dcde14a8c78126b204b57265eaf7216179cb48ef15bb1e87295d574c089e81e6",
     "c28de0f9b0b7e226f4b4aee1e7e2b7712e24c58126f269015829175ff49c233a"),
)
NORMAL = NormalDist()
GROUPS = ("RI", "RC")


@dataclass
class Sample:
    labels: dict[str, str]
    scores: dict[str, float]
    repeated: set[str]
    audit: dict

    def vectors(self, labels=None, *, clean=False):
        """Omit whole ambiguous people in sensitivity analyses, never pick a row."""
        use = self.labels if labels is None else labels
        if not self.scores.keys() <= use.keys():
            raise ValueError("unmapped participants")
        return tuple([y for k, y in sorted(self.scores.items()) if use[k] == g
                      and not (clean and k in self.repeated)] for g in GROUPS)


def _binary(v):
    if v not in ("0", "1"):
        raise ValueError("expected binary code")
    return int(v)


def discriminability(hits: int, old: int, false_alarms: int, new: int) -> float:
    if old < 1 or new < 1 or not (0 <= hits <= old and 0 <= false_alarms <= new):
        raise ValueError("invalid recognition counts")
    return (NORMAL.inv_cdf((hits + 0.5) / (old + 1))
            - NORMAL.inv_cdf((false_alarms + 0.5) / (new + 1)))


def summarize(rows, *, objects: bool, trim=True, low_ms=250) -> Sample:
    """IDs are opaque and only comparable within an experiment."""
    if low_ms not in (200, 250):
        raise ValueError("use 200 ms (article) or 250 ms (script)")
    labels, keys = {}, Counter()
    readings = defaultdict(list)
    for r in rows:
        if not objects and r["Phase"] != "Testing":
            continue
        if objects and r["Phase"] not in ("Testing", "Test_o_blanco"):
            raise ValueError("unknown recognition phase")
        person, group = r["ID"], r["Group"]
        if not person.strip() or group not in GROUPS or labels.setdefault(person, group) != group:
            raise ValueError("invalid group or conflicting labels within one table")
        trial = int(r["Trial"])
        keys[person, trial, "" if objects else r["Stim"]] += 1
        if objects:
            response, old = _binary(r["Response"]), _binary(r["Condition"])
            if _binary(r["Accuracy"]) != int(response == old):
                raise ValueError("response and accuracy disagree")
            rt = float(r["RT"])
            if not isfinite(rt) or rt < 0:
                raise ValueError("invalid latency")
            if not trim or low_ms <= rt <= 2500:
                readings[person].append((old, response))
        else:
            readings[person].append(_binary(r["Recall"]))
    scores, auxiliary = {}, {}
    for person, items in readings.items():
        if objects:
            old = [v for condition, v in items if condition]
            new = [v for condition, v in items if not condition]
            if not old or not new:
                continue
            scores[person] = discriminability(sum(old), len(old), sum(new), len(new))
            auxiliary[person] = (fmean(old), fmean(new))
        else:
            scores[person] = fmean(items)
    repeated = {p for (p, _, _), count in keys.items() if count > 1}
    audit = dict(rows=sum(keys.values()), retained=sum(len(v) for v in readings.values()),
                 people=len(labels), scorable=len(scores), extra_keys=sum(keys.values()) - len(keys),
                 repeated_people=len(repeated))
    if objects:
        audit["mean_hit_false_alarm_by_file_group"] = {
            g: [fmean(v[j] for k, v in auxiliary.items() if labels[k] == g) for j in (0, 1)]
            for g in GROUPS if any(labels[k] == g for k in auxiliary)
        }
    return Sample(labels, scores, repeated, audit)


def _draw(vectors, n, rng):
    left, right = vectors
    if min(len(left), len(right)) < 2:
        raise ValueError("need at least two people in each arm")
    diff = fmean(left) - fmean(right)
    draws = [fmean(rng.choices(left, k=len(left))) - fmean(rng.choices(right, k=len(right)))
             for _ in range(n)]
    return diff, draws


def _report(diff, draws):
    seq = sorted(draws)
    return dict(ri_minus_rc=diff, interval=[seq[round(q * (len(seq)-1))] for q in (.025, .975)])


def _details(sample, n, rng):
    vec = sample.vectors()
    d, b = _draw(vec, n, rng)
    result = dict(sample.audit, groups={g: {"n": len(v), "mean": fmean(v)}
                                         for g, v in zip(GROUPS, vec)}, **_report(d, b))
    if sample.repeated:
        a, c = sample.vectors(clean=True)
        result["drop_people_with_duplicate_keys"] = fmean(a) - fmean(c)
    return result, (d, b)


def audit(folder: Path, *, n: int = 4999, seed: int = 718, trim=True, low_ms=250) -> dict:
    """Refuse version drift. Do not infer a missing arm from published means."""
    if type(n) is not int or n < 1:
        raise ValueError("bootstrap must be positive")
    rng = Random(seed)
    experiments, estimates = {}, {}
    for j, hashes in enumerate(HASHES, 1):
        paths = [folder / f"Experiment{j}_{s}.csv" for s in ("faces", "objects")]
        for path, expected in zip(paths, hashes):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"source version mismatch: {path.name}")
        with paths[0].open(encoding="utf-8-sig", newline="") as f:
            face = summarize(csv.DictReader(f, delimiter=";"), objects=False)
        block = {"faces": _details(face, n, rng)[0]}
        experiments[str(j)] = block
        if hashes[0] == hashes[1]:
            block["objects"] = {"status": "duplicate of face table; not estimable"}
            continue
        with paths[1].open(encoding="utf-8-sig", newline="") as f:
            obj = summarize(csv.DictReader(f, delimiter=";"), objects=True, trim=trim, low_ms=low_ms)
        common = obj.labels.keys() & face.labels.keys()
        conflict = sum(face.labels[k] != obj.labels[k] for k in common)
        block["linkage"] = dict(common=len(common), disagreements=conflict,
                                face_only=len(face.labels) - len(common),
                                object_only=len(obj.labels) - len(common))
        block["objects"], estimates[j] = _details(obj, n, rng)
        if conflict:
            block["objects"]["status"] = "group identity disputed; both codings shown"
            if conflict == len(common) == len(obj.labels):
                d, b = estimates[j]
                block["objects"]["if_face_labels"] = _report(-d, [-v for v in b])
    # Different participants in each experiment. Reuse paired draws for label flips.
    d3, b3 = estimates[3]
    d4, b4 = estimates[4]
    contrasts = {"object_labels": _report(d3 - d4, [a-b for a, b in zip(b3, b4)])}
    if "if_face_labels" in experiments["4"]["objects"]:
        contrasts["face_labels"] = _report(d3 + d4, [a+b for a, b in zip(b3, b4)])
    return {"source": "4fu9q", "seed": seed, "draws": n,
            "object_rt_ms": [low_ms, 2500] if trim else None, "experiments": experiments,
            "exploratory_dprime_exp3_minus_exp4": contrasts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--bootstrap", type=int, default=4999)
    p.add_argument("--seed", type=int, default=718)
    rt = p.add_mutually_exclusive_group()
    rt.add_argument("--all-rt", action="store_true", help="Keep all valid response times.")
    rt.add_argument("--paper-rt", action="store_true", help="Use 200 ms instead of script's 250 ms.")
    a = p.parse_args()
    print(json.dumps(audit(a.folder, n=a.bootstrap, seed=a.seed, trim=not a.all_rt,
                           low_ms=200 if a.paper_rt else 250),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
