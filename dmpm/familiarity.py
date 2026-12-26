"""Does repeating a claim increase endorsement or discrimination?

Offline reanalysis of the public truthiness 1.2.5 tables. Stimulus labels
refer to the original study. The module neither prints statements nor
joins people to external data. Run with a directory of pinned R data files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from statistics import fmean

DIGESTS = {
    "phases": "17767fed0cceba680cdbe9d6d173b85b39b126973708576833c597c21facd9c8",
    "ratings": "44d30d2291582b1f7d04b278e1f8deb6e8adc2664719a755674b563bb46785c6",
    "sessions": "1ced939a51f539c840af54e0b18a96dc2338b7a78a5c196b0652e5b5677a9e9a",
    "stimulus_conditions": "9e1e700bdb848db53fdaf54470ef40e2ebfebe290dd6f75d7907795f2bc8fab3",
    "stimulus_materials": "69f1b911af92f698066612af092c4dff926a8f89a3e743be2275568e049d0875",
}
PHASES = ("immediate", "1 day", "1 week", "1 month")


def load_rows(directory):
    """Keep only the ID keys, the release's keep flags and measured variables."""
    import rdata

    def read(name, columns):
        data = (Path(directory) / (name + ".rda")).read_bytes()
        if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
            raise ValueError("unexpected source file: " + name)
        # R tibbles in this release are decoded as data frames.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message='Missing constructor for R class "tbl')
            frame = rdata.read_rda(BytesIO(data))[name]
        return frame[columns.split()].copy()

    sessions = read("sessions", "ID list_id keep")
    phases = read("phases", "ID phase_id keep")
    ratings = read("ratings", "ID phase_id stim_id trating")
    conditions = read("stimulus_conditions", "list_id stim_id repetition interval")
    items = read("stimulus_materials", "stim_id actual_truth")
    eligible = phases.loc[phases["keep"], ["ID", "phase_id"]]
    table = ratings.merge(eligible, on=["ID", "phase_id"], validate="many_to_one")
    for frame, keys in ((sessions, ["ID"]), (conditions, ["list_id", "stim_id"]),
                        (items, ["stim_id"])):
        table = table.merge(frame, on=keys, how="left", validate="many_to_one")
    if (table.isna().any().any() or not table["keep"].all()
            or len(table) != len(eligible) * 32 or len(ratings) != 72215):
        raise ValueError("unexpected retained table")
    for r in table.itertuples(index=False):
        phase = int(r.phase_id)
        if phase not in range(1, 5) or r.interval != PHASES[phase - 1]:
            raise ValueError("phase and assigned interval disagree")
        if r.repetition not in ("repeated", "new"):
            raise ValueError("unexpected exposure condition")
        yield (r.ID, r.stim_id, phase, r.repetition == "repeated",
               bool(r.actual_truth), int(r.trating))


def cells(rows):
    """Each retained person-period must have eight ratings per design cell."""
    seen = set()
    panel = defaultdict(lambda: defaultdict(list))
    for person, item, phase, old, label, score in rows:
        if type(old) is not bool or type(label) is not bool:
            raise ValueError("need exposure and study truth labels")
        if type(phase) is not int or phase not in range(1, 5):
            raise ValueError("invalid phase")
        if type(score) is not int or not 1 <= score <= 7:
            raise ValueError("expected an integer from 1 to 7")
        if (person, item) in seen:
            raise ValueError("a person must not rate an item twice")
        seen.add((person, item))
        panel[person, phase][old, label].append(score)
    if not panel or any(len(d) != 4 or any(len(v) != 8 for v in d.values())
                        for d in panel.values()):
        raise ValueError("need a balanced 2 x 2 panel per person and phase")
    return panel


def _rank(true, false):
    """Within a person-period, chance of ranking true above false, ties split."""
    return fmean((a > b) + .5 * (a == b) for a in true for b in false)


def differences(sample):
    """Repeated minus new. Compare distinct items within the same rating period."""
    delta = {}
    for label, key in ((True, "true"), (False, "false")):
        x, y = sample[True, label], sample[False, label]
        delta[key] = fmean(x) - fmean(y)
        delta[key + "_at_least_5"] = fmean(i >= 5 for i in x) - fmean(i >= 5 for i in y)
    delta["rating"] = (delta["true"] + delta["false"]) / 2
    delta["separation"] = delta["true"] - delta["false"]
    delta["auc"] = (_rank(sample[True, True], sample[True, False])
                    - _rank(sample[False, True], sample[False, False]))
    return delta


def bounds(total, observed, average, maximum):
    """Finite-cohort completion bound, conditional on the retained cells."""
    if not 0 < observed <= total or maximum <= 0 or abs(average) > maximum:
        raise ValueError("impossible completion")
    center = observed * average / total
    width = (total - observed) * maximum / total
    return [center - width, center + width]


def crossed(rows, draws=3999, seed=1226):
    """Sensitivity to both people and items, conditioning on the rotation.

    Resample items within each study-label x assignment pattern. The same
    weights apply wherever an item appears. This preserves every denominator
    and allows ties in the paired rank statistic. The design uses eight items per cell.
    """
    import numpy as np

    if type(draws) is not int or draws < 1:
        raise ValueError("need positive draws")
    rows = tuple(rows)
    cells(rows)
    if {r[2] for r in rows} != set(range(1, 5)):
        raise ValueError("missing a complete phase")
    person = sorted({r[0] for r in rows})
    items = sorted({r[1] for r in rows})
    idx = {v: i for i, v in enumerate(person)}
    ids = {v: i for i, v in enumerate(items)}
    design = defaultdict(list)
    values = defaultdict(list)
    for p, k, h, old, label, score in rows:
        design[k].append((p, h, old, label))
        values[p, h, old, label].append((ids[k], score))
    groups = defaultdict(list)
    for k in items:
        if len({t[-1] for t in design[k]}) != 1:
            raise ValueError("conflicting truth labels for one item")
        groups[tuple(sorted(design[k]))].append(ids[k])
    if any(len(g) != 8 for g in groups.values()):
        raise ValueError("expected eight items per truth x rotation cell")
    blocks = np.array(list(groups.values()))
    slots = sorted({(p, h) for p, _, h, *_ in rows})
    owner = np.array([idx[p] for p, _ in slots])
    phase = np.array([h for _, h in slots])
    # Columns: new false, new true, repeated false, repeated true.
    tensor = np.array([[sorted(values[p, h, old, label])
                        for old in (False, True) for label in (False, True)]
                       for p, h in slots])
    item, score = tensor[..., 0], tensor[..., 1]
    ranks = 1 + np.sign(score[:, 1::2, :, None] - score[:, ::2, None, :])
    rng = np.random.default_rng(seed)
    sims = []
    for offset in range(0, draws, 16):
        n = min(draws - offset, 16)
        w = rng.multinomial(len(person), [1 / len(person)] * len(person), n)
        weights = w[:, owner].astype(float)
        for h in range(1, 5):
            mask = phase == h
            count = weights[:, mask].sum(axis=1)
            if np.any(count == 0):
                raise ValueError("bootstrap draw has an empty phase")
            weights[:, mask] /= 4 * count[:, None]
        mult = np.zeros((n, len(items)), dtype=np.int16)
        mult[:, blocks] = rng.multinomial(8, [1 / 8] * 8, (n, len(blocks)))
        m = mult[:, item]
        avg = np.einsum("bscj,scj->bsc", m, score) / 8
        auc = np.einsum("bscj,bsck,scjk->bsc", m[:, :, 1::2], m[:, :, ::2], ranks) / 128
        df = avg[:, :, 2] - avg[:, :, 0]
        dt = avg[:, :, 3] - avg[:, :, 1]
        metrics = np.stack([(df + dt) / 2, dt - df, auc[:, :, 1] - auc[:, :, 0]], axis=2)
        sims.append(np.einsum("bs,bsm->bm", weights, metrics))
    intervals = np.quantile(np.concatenate(sims), [.025, .975], axis=0).T
    return dict(zip(("rating", "separation", "auc"), intervals.tolist()))


def analyze(rows, draws=3999, seed=1226):
    """Resample entire people, preserving their pattern of missing phases.

    Equal weight per delay, equal weight per observed person at that delay.
    Intervals condition on the study items and are pointwise.
    """
    import numpy as np

    if type(draws) is not int or draws < 0:
        raise ValueError("invalid bootstrap size")
    panel = cells(rows)
    people = sorted({p for p, _ in panel})
    if any((p, 1) not in panel for p in people):
        raise ValueError("follow-up outside initial cohort")
    metrics = {k: differences(v) for k, v in panel.items()}
    keys = tuple(next(iter(metrics.values())))
    index = {p: i for i, p in enumerate(people)}
    values = np.zeros((len(people), 4, len(keys)))
    present = np.zeros((len(people), 4))
    for (p, h), d in metrics.items():
        values[index[p], h - 1] = [d[k] for k in keys]
        present[index[p], h - 1] = 1
    counts = present.sum(axis=0)
    if not counts.all():
        raise ValueError("missing a complete phase")
    means = values.sum(axis=0) / counts[:, None]
    report = {"observed": counts.astype(int).tolist(),
              "by_phase": {key: col.tolist() for key, col in zip(keys, means.T)},
              "equal_phase": dict(zip(keys, means.mean(axis=0).tolist()))}
    month = report["by_phase"]["rating"][-1]
    report["month_in_initial_cohort"] = bounds(len(people), int(counts[-1]), month, 6)
    if draws:
        rng = np.random.default_rng(seed)
        sims = []
        for offset in range(0, draws, 128):
            n = min(128, draws - offset)
            ix = rng.integers(len(people), size=(n, len(people)))
            den = present[ix].sum(axis=1)
            if not den.all():
                raise ValueError("bootstrap draw has an empty phase")
            sims.append((values[ix].sum(axis=1) / den[:, :, None]).mean(axis=1))
        intervals = np.quantile(np.concatenate(sims), [.025, .975], axis=0).T
        report["pointwise95"] = dict(zip(keys, intervals.tolist()))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    records = list(load_rows(args.directory))
    result = analyze(records)
    result["crossed95"] = crossed(records)
    print(json.dumps(result, indent=2, allow_nan=False))
