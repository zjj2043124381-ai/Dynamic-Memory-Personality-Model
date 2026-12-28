"""External two-choice evaluation with no layout covariate or outcome download.

Usage: python -B -m dmpm.external_reversal RL_retest_OSF_v3.zip responses.csv outcomes.csv
Only the published pilot CSVs in REVERSAL.md are accepted. No fitting on the
pilot except each individual's own first 80 physical trials.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from . import reversal as r


REVISION = "813aeb5ad2c7bbed90ecd7d947bce9fe981c9702"
BLOBS = ("41b741e543a5be4d8e375cfcd6ce522db51227d6",
         "de269b859b22afec08d018b0a9bf6c6ce8a8447d")
MODELS = ("linked", "delay", "Q", "window", "dual", "shared", "noF", "noD",
          "noL", "full", "cut_read", "cut_store", "delete")
# First field is reference, second is candidate. Positive favors candidate.
PAIRS = tuple((k, goal) for goal in ("linked", "delay")
              for k in ("Q", "window", "dual", "shared", "noL")) + (
    ("linked", "delay"), ("noD", "linked"), ("noF", "linked"),
    ("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("A", "D"),
)


def _table(data, response, people=24, slots=1000):
    reader = csv.reader(io.StringIO(data.decode("utf-8")))
    header = ["subject", *map(str, range(slots))]
    if response:
        header.append("condition")
    if next(reader, None) != header:
        raise ValueError("unexpected columns")
    matrix, groups = [], []
    for i, row in enumerate(reader):
        if len(row) != len(header) or row[0] != str(i):
            raise ValueError("misaligned subject or slot")
        if response:
            group = row.pop()
            if group not in ("regular", "irregular"):
                raise ValueError("unexpected group")
            groups.append(group)
        if any(v not in ("", "0.0", "1.0") for v in row[1:]):
            raise ValueError("nonbinary action or reward")
        matrix.append([0. if not v else 2*float(v)-1 for v in row[1:]])
    if len(matrix) != people:
        raise ValueError("unexpected subject count")
    return np.array(matrix), np.array(groups)


def pilot(responses, outcomes):
    """Pin both exact CSVs, then audit the alignment without reading optimal actions."""
    for data, expected in zip((responses, outcomes), BLOBS):
        obj = b"blob %d\0" % len(data) + data
        if hashlib.sha1(obj, usedforsecurity=False).hexdigest() != expected:
            raise ValueError("wrong pilot file or line endings")
    choices, groups = _table(responses, True)
    rewards, _ = _table(outcomes, False)
    if (groups == "regular").sum() != 14:
        raise ValueError("unexpected group sizes")
    if not np.array_equal(choices == 0, rewards == 0):
        raise ValueError("missingness differs")
    # Placeholder only for compatibility with validate(). Drop side in both studies.
    return np.stack((choices, rewards, np.ones_like(choices)), axis=-1), groups


def delayed(rows):
    """As in linked, but displaced evidence needs confirmation from a later trial.

    Each transfer waits for the next observed outcome. Missing slots age pending
    mass. Agreement releases it once, disagreement discards it. Both fast traces
    and timing of the present prediction remain unchanged.
    """
    keep = 1 - 1 / np.array(r.WIDTHS, float)
    fast, mass, slow, size, pending, amount = np.zeros((6, len(keep)))
    last = 0.
    for a, reward, _ in rows:
        access = np.where(last*slow > 0, .5/(1+size), 0.)
        yield (fast+access*slow)/(1+mass+access*size)
        e = a*reward
        strength = fast/(1+mass)
        gate = keep*np.where(strength*e < 0, .125 if last == e else .5, 1.)
        slow *= .9375
        size *= .9375
        if a:
            admit = pending*e > 0
            slow += .9375*pending*admit
            size += .9375*amount*admit
            pending = (1-gate)*fast
            amount = (1-gate)*mass
            last = e
        else:
            # No observed trial can confirm a transfer during a gap.
            pending *= .9375
            amount *= .9375
        incoming = 1 + .5*e*strength
        fast = gate*fast + incoming*e
        mass = gate*mass + incoming*abs(a)


def inputs(panel):
    cues, states = r.design(panel)
    cues = np.delete(cues, 1, axis=-1)  # side times layout, even in development
    states["delay"] = np.stack([np.stack(list(delayed(x))) for x in panel])
    return cues, states


def predict(train, test):
    cu, su = inputs(train)
    cv, sv = inputs(test)
    y, z = train[..., 0], test[..., 0]
    logits = {}
    for key in MODELS:
        tx = np.concatenate((cu, su[key]), axis=-1)
        ex = np.concatenate((cv, sv[key]), axis=-1)
        prior = r.ridge(tx, y, np.zeros(tx.shape[-1]), 3.)
        logits[key] = r.calibrate(ex, z, prior)
    for label, key in zip("ABCD", ("full", "cut_read", "cut_store", "delete")):
        logits[label] = 2*sv[key][..., -1] + .75*cv[..., 0]
    return logits


def report(train, test, groups):
    if train.shape != (24, 160, 3) or test.shape != (24, 1000, 3):
        raise ValueError("unexpected study shape")
    scores = predict(train, test)
    y = test[..., 0]
    results = {}
    for name, segment in (("late", slice(800, None)), ("early", slice(80, 800))):
        obs = y[:, segment]
        loss = {k: r.means(r.nll(obs, s[:, segment]), obs, 0)
                for k, s in scores.items()}
        part = {}
        for group in ("all", "regular", "irregular"):
            use = np.ones(len(test), bool) if group == "all" else groups == group
            part[group] = {"people": int(use.sum()), "choices": int(np.count_nonzero(obs[use])),
                           "nll": {k: float(v[use].mean()) for k, v in loss.items()}}
        if name == "late":
            part["contrasts"] = {a+"-"+b: r.paired(loss[a]-loss[b], len(PAIRS))
                                 for a, b in PAIRS}
        results[name] = part
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("responses", type=Path)
    parser.add_argument("outcomes", type=Path)
    args = parser.parse_args()
    dev = r.load_panel(args.archive)
    external, groups = pilot(args.responses.read_bytes(), args.outcomes.read_bytes())
    print(json.dumps(report(dev, external, groups), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
