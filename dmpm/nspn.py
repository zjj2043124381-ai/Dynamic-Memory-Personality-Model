"""Out-of-study replay on the anonymous two-visit NSPN two-step table.

The two-stage task and the longer retest interval are deliberate transfer
challenges. The target is first-stage choice, not an estimate of personality.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from . import review

DIGEST = "493916e236a8e3c21d94db53faace9537a345d20b901be7a6b61431b3a4a803f"
FIELDS = ("subject", "measurment", "trial", "choice1", "choice2", "RT1", "RT2",
          "reward", "transition", "second_stage_state")
STOP = (121, 201)


def parse(raw):
    """Keep only anonymous linkage, trial order and signed triples."""
    data = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if tuple(data.fieldnames or ()) != FIELDS:
        raise ValueError("unexpected longitudinal schema")
    people = {}
    for row in data:
        if None in row or any(v is None for v in row.values()):
            raise ValueError("malformed observation")
        if not row["subject"].isdigit() or row["measurment"] not in ("1", "2"):
            raise ValueError("invalid pairing")
        visit = int(row["measurment"])-1
        t = int(row["trial"])
        a, s = int(row["choice1"]), int(row["second_stage_state"])
        y = int(row["reward"])
        if (a not in (1, 2) or s not in (1, 2) or y not in (0, 1)
                or int(row["transition"]) != int(a != s)):
            raise ValueError("invalid choice, transition or reward")
        history = people.setdefault(int(row["subject"]), ({}, {}))[visit]
        if not 2 <= t <= STOP[visit] or (history and t <= next(reversed(history))):
            raise ValueError("out of order, repeated or invalid trial")
        history[t] = (3-2*a, 3-2*s, 2*y-1)
    if not people or any(not a or not b for a, b in people.values()):
        raise ValueError("missing participant or visit")
    return [people[i] for i in sorted(people)]


def contiguous(people):
    """Use exactly the frozen intervals. Do not bridge gaps or seek a later start."""
    old = range(2, 122)
    new = range(2, 152)
    pairs = []
    n_old = n_new = 0
    for first, second in people:
        has_old = all(t in first for t in old)
        has_new = all(t in second for t in new)
        n_old += has_old
        n_new += has_new
        if has_old and has_new:
            pairs.append((np.array([first[t] for t in old], float),
                          np.array([second[t] for t in new], float)))
    return pairs, (len(people), n_old, n_new, len(pairs))


def cohort(raw):
    if len(raw) != 5578524 or hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("expected the pinned TST_nspn.csv from OSF am7tf")
    pairs, counts = contiguous(parse(raw))
    if counts != (554, 299, 298, 183):
        raise ValueError("unexpected sample")
    return pairs


def recode(pairs):
    """Negative control for alignment across visits, preserving transition signs."""
    return [(old*np.array([-1., -1., 1.]), new) for old, new in pairs]


def study(archive, csv_data):
    r = review.r
    g = r.g
    pairs = cohort(csv_data)
    dev, _, priors = g.action_samples(archive)
    if len(dev) != 40:
        raise ValueError("unexpected training participants")
    models = {}
    flipped = {}
    for name in review.st.BASES:
        grid = g.widened(dev, priors[name], name)[0]
        sample, counts = review.examples(grid)
        train = r.heldout(grid)
        runs = [(pairs, models)]
        if name == "linked":
            runs.append((recode(pairs), flipped))
        for rows, dest in runs:
            test = r.build(grid, g.widened(rows, priors[name], name)[0])
            replay, audit = review.replay(sample, train, test, 1)
            audit["folds"] = counts
            # Additional attribution after the frozen comparison. No archive reads.
            audit["current_only"] = float(test.public.mean())
            benefit = test.public-replay.scores()["screen"]
            audit["over_current"] = dict(net=float(benefit.mean()),
                                         improved=int((benefit > 1.e-12).sum()),
                                         harmed=int((benefit < -1.e-12).sum()),
                                         bottom=float(np.sort(benefit)[:(len(benefit)+3)//4].mean()))
            dest[name] = replay, audit
    out = review.compare(models)
    scores = flipped["linked"][0].scores()
    out["flipped_history"] = {k: float((scores[k]-scores["screen"]).mean())
                              for k in ("first", "restore")}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.archive.read_bytes(), args.table.read_bytes()),
                     allow_nan=False, sort_keys=True))
