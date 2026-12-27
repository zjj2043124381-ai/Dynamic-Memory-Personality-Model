"""Read gating, persistent change and adaptive retention. No network access."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from math import fsum
from pathlib import Path

from .plasticity import Episode, Rule, balanced_history


def bridge_probe(condition="strong", mode="full"):
    """Match a temporarily less accessible bridge to a weaker stored bridge."""
    old = balanced_history(.90, condition)
    factor = .20
    weak = replace(old, traces=tuple(
        replace(t, strength=factor*t.strength) if t.event.key == "AB" else t
        for t in old.traces
    ))
    query = ("A",)
    before = old.read(query, 1, cue="AB", multiplier=factor).probability
    control = weak.read(query, 1).probability
    # A new event about B has no direct overlap with the target A.
    event = Episode("demo", "new", 1, 1, ("B",), -1)
    rule = Rule(mode=mode)
    left, right = (s.observe([event], rule) for s in (old, weak))
    isolated = left.transplant(right, ["target"])

    def weight(state):
        return next(t.strength for t in state.traces if t.event.key == "target")

    return dict(masked=before, weakened=control,
                mask_released=old.read(query, 1).probability,
                target_after=[weight(left), weight(right)],
                target_only_gap=left.read(query, 8).probability -
                isolated.read(query, 8).probability)


def regimes():
    """Exact prefix expectation. Scores target the latent sign BEFORE each draw.

    Each of A, B, A lasts four trials. Symmetry fixes the first sign to +.
    Identical visible cue schedules in all worlds. No future-label features.
    """
    cues = "AAAABBBBAAAA"
    worlds = {"stable": (1, 1, 1), "switch": (1, -1, -1), "return": (1, -1, 1)}
    out = {}
    for name, truth in worlds.items():
        # At each observation an independent sign is correct with chance .75.
        paths = [(1., 0, 0., 0, 0, 0)]
        rows = []
        for t, cue in enumerate(cues):
            label = truth[t // 4]
            next_paths, sums = [], {k: [] for k in ("all", "fade", "restart", "index")}
            for mass, total, faded, run, a, b in paths:
                if t and cues[t-1] != cue:
                    run = 0
                scores = dict(all=total, fade=faded, restart=run, index=a if cue == "A" else b)
                for key, z in scores.items():
                    # Odds of the wrong sign, converted to a probability.
                    sums[key].append(mass / (1 + 3**(label*z))**2)
                for x in (-1, 1):
                    q = .75 if x == label else .25
                    next_paths.append((mass*q, total+x, .5*faded+x, run+x,
                                       a+x if cue == "A" else a, b+x if cue == "B" else b))
            paths = next_paths
            rows.append({k: fsum(v) for k, v in sums.items()})
        out[name] = {k: [fsum(r[k] for r in rows[i:i+4])/4 for i in (0, 4, 8)]
                     for k in rows[0]}
    return out


# Same eight recent features in every model. Five alternative older summaries.
TAILS = ("retain", "steady", "change", "mirror", "mass")
READERS = ("recent",) + TAILS
COLUMNS = READERS + ("joint", "pool", "naive_sum", "mean_logit")
CONTRASTS = (("change", "mass"), ("change", "steady"), ("change", "recent"),
             ("pool", "recent"), ("pool", "joint"), ("naive_sum", "pool"),
             ("pool", "mean_logit"))


def tails(seq):
    """One column per rule, option 2 minus option 1. Score before each update."""
    import numpy as np

    n, steps = seq.action.shape
    last, count, total, mass, fixed, change, mirror = np.zeros((7, n, 2))
    out = np.empty((n, steps, len(TAILS)))
    for t in range(steps):
        uniform = mass * total / np.maximum(1, count)
        for j, value in enumerate((total, fixed, change, mirror, uniform)):
            out[:, t, j] = value[:, 1] - value[:, 0]
        seen = seq.position[:, t] > 0
        key = np.flatnonzero(seen), seq.action[seen, t]-1
        prev = last[key]
        new = seq.reward[seen, t]
        flip = prev*new < 0
        g = np.where(flip, .25, 1.)
        count[key] += prev != 0
        total[key] += prev
        fixed[key] = .5*(fixed[key]+prev)
        change[key] = g*(change[key]+prev)
        mirror[key] = np.where(flip, 1., .25)*(mirror[key]+prev)
        mass[key] = g*(mass[key] + (prev != 0))
        last[key] = new
    return out


def _design(seq):
    import numpy as np
    from . import older

    base = older._matrix(seq.action, 50 + 49*seq.reward, (.5,))[:, :, :8]
    return np.concatenate((base, tails(seq)), axis=-1)


def _fit(x, y):
    import numpy as np
    from . import bandit

    scale = np.sqrt((x*x).mean(axis=0))
    scale[scale == 0] = 1.
    z = x / scale
    # No intercept; swapping the arm labels must negate each logit.
    slopes = np.zeros((x.shape[1], len(READERS)+1))
    for j, name in enumerate(READERS + ("joint",)):
        cols = list(range(8))
        if name == "joint":
            cols.extend(range(8, x.shape[1]))
        elif name != "recent":
            cols.append(8+TAILS.index(name))
        _, _, beta, grad = bandit._solve(z[:, cols][None, :, :],
                                         y[None, :], intercepts=False)
        if not np.isfinite(grad) or grad > 1e-6:
            raise ArithmeticError("fit did not converge")
        slopes[cols, j] = beta / scale[cols]
    return slopes


def _score(seq, x, slopes):
    import numpy as np
    from .replication import per_person

    margin = (3 - 2*seq.action)[..., None] * (x @ slopes)
    loss = np.logaddexp(0., margin)
    # Equal probability mixture. Compute log of the actual chosen probability.
    members = margin[..., :len(READERS)]
    pool = np.log(len(READERS)) - np.logaddexp.reduce(-loss[..., :len(READERS)], axis=-1)
    naive = np.logaddexp(0., members.sum(axis=-1))
    mean_logit = np.logaddexp(0., members.mean(axis=-1))
    return np.column_stack([per_person(v, seq) for v in
                            (*np.moveaxis(loss, -1, 0), pool, naive, mean_logit)])


def _gaps(point, resampled):
    import numpy as np

    out = {}
    for a, b in CONTRASTS:
        i, j = COLUMNS.index(a), COLUMNS.index(b)
        ci = np.quantile(resampled[:, i]-resampled[:, j], [.025, .975])
        out[a+"-"+b] = [float(point[i]-point[j]), *ci.tolist()]
    return out


def _refit(train, tests, draws, seed):
    """One paired draw of people per file. Share each refit across test files."""
    import numpy as np

    rng = np.random.default_rng(seed)
    valid = train.position > 0
    x = _design(train)[valid]
    y = (train.action[valid] == 2).astype(float)
    owner = np.broadcast_to(train.owner[:, None], valid.shape)[valid]
    groups = [np.flatnonzero(owner == i) for i in np.unique(owner)]
    results = []
    for _ in range(draws):
        ids = rng.integers(len(groups), size=len(groups))
        take = np.concatenate([groups[j] for j in ids])
        slopes = _fit(x[take], y[take])
        row = []
        for seq, design in tests:
            loss = _score(seq, design, slopes)
            row.append(loss[rng.integers(len(loss), size=len(loss))].mean(axis=0))
        results.append(np.mean(row, axis=0))
    return np.stack(results)


def study(samples, draws=1999, seed=271226, *, refit=False):
    """Frozen development/test split, with optional training uncertainty."""
    import numpy as np
    from .replication import FILES

    if type(draws) is not int or draws < 1 or set(samples) != set(FILES):
        raise ValueError("supply four named samples and a positive draw count")
    train = samples["L2017a"]
    valid = train.position > 0
    slopes = _fit(_design(train)[valid], (train.action[valid] == 2).astype(float))
    rng = np.random.default_rng(seed)
    means, boot, files, tests = [], [], {}, []
    for key in FILES:
        if key == "L2017a":
            continue
        seq = samples[key]
        tests.append((seq, _design(seq)))
        losses = _score(*tests[-1], slopes)
        n = len(losses)
        means.append(losses.mean(axis=0))
        boot.append(losses[rng.integers(n, size=(draws, n))].mean(axis=1))
        files[key] = dict(n=n, choices=int((seq.position > 12).sum()),
                          loss=dict(zip(COLUMNS, means[-1].tolist())))
    point = np.mean(means, axis=0)
    resampled = np.mean(boot, axis=0)
    weights = [row["n"] for row in files.values()]
    people = np.average(means, axis=0, weights=weights)
    result = dict(source="partial feedback", train_choices=int(valid.sum()),
                  files=files, equal_files=dict(zip(COLUMNS, point.tolist())),
                  equal_people=dict(zip(COLUMNS, people.tolist())),
                  fixed_fit_differences=_gaps(point, resampled),
                  people_differences=_gaps(people, np.average(boot, axis=0, weights=weights)),
                  seed=seed, draws=draws)
    if refit:
        result["refit_seed"] = seed + 1
        result["refit_differences"] = _gaps(point, _refit(train, tests, draws, seed+1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="verified decay_1 files")
    parser.add_argument('--refit', action='store_true', help='resample training people too')
    args = parser.parse_args()
    if args.refit and args.directory is None:
        parser.error('--refit requires a data directory')
    if args.directory is None:
        result = dict(source="synthetic", bridge=bridge_probe(),
                      direct=bridge_probe(mode="direct"), regimes=regimes())
    else:
        from .replication import FILES, read_file
        result = study({k: read_file(k, (args.directory / (k+".mat")).read_bytes())
                        for k in FILES}, refit=args.refit)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
