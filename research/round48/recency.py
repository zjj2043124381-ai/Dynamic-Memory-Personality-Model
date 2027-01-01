"""Exploratory R48 pilot only. Nothing here modifies the locked A/B comparison.

Reuses a previously inspected development population. Odd indices are an
internal check, not a fresh holdout. Reproduce with
python -B -m research.round48.recency ../pilot --replay
"""
import json
from pathlib import Path
from statistics import fmean

from dmpm.activation_cost import encode
from dmpm.cross_memory import clip
from dmpm.guarded_exit import endpoint, priors
from dmpm.person_risk import cvar95
from dmpm.safe_strength import State
from .source import checksum

RATES = (1., .875, .5)
UNITS = ("step", "source_day")
RULES = ("switch", "flat")
ARMS = [(u, r, a) for u in UNITS for r in RATES for a in RULES]
HASHES = dict(test="8506ca1c2f5629c3dffe7f24ca826c4d70b9add5f77ab73810b2324875766986",
              fit="5b517a1cc932e2a262d3e468b20f37be71c8e1221c09ee024651fab4c6aef4a7")


def _votes(context, fit):
    # A source has a single topic in the import contract.
    groups, steps = {}, []
    for src, k, y in context:
        z = y-fit[k]
        groups.setdefault((src, k), []).append(z)
        steps.append((k, z))
    return dict(step=steps, source_day=[(k, fmean(v)) for (_, k), v in groups.items()])


def _write(stats, votes, rho):
    # Decay also applies to absent topics on a release day. The clock is
    # frozen on all target-only days. None denotes the pooled accumulator.
    for pair in stats.values():
        pair[0] *= rho
        pair[1] *= rho
    for k, z in votes:
        for key in (None, k):
            pair = stats.setdefault(key, [0., 0.])
            pair[0] += z
            pair[1] += 1


def _pair(stats, state, k, base):
    if state.w is None:
        raise ValueError("no context warmup")
    total, count = stats[None]
    local, support = stats.get(k, (0., 0.))
    shift = .75*(total/(count+6))+.25*(local/(support+6))
    i = clip(base)
    # Retain the original raw n, first three exercise labels, cutoff and
    # threshold across all candidates to isolate the residual estimator.
    a = i if state.n < 50 and abs(shift) <= .05+1e-14 else clip(base+shift)
    return endpoint(i, a, state.w, state.n >= 50 or i < .6), i+.85*(a-i)


def score(history, fit, *, trace=None):
    state = State()
    stats = {(u, r): {} for u in UNITS for r in RATES}
    losses = {key: [] for key in ARMS}
    active = set()
    base = []
    for targets, context in history:
        if targets:
            topics = {k for k, _ in targets}
            prior = {k: clip(fit[k]) for k in topics}
            offers = {}
            for (u, r), values in stats.items():
                pairs = {k: _pair(values, state, k, fit[k]) for k in topics}
                for j, arm in enumerate(RULES):
                    offers[u, r, arm] = {k: p[j] for k, p in pairs.items()}
            if trace is not None:
                trace.append(offers)
            # All methods committed before examining any target label.
            base.append(fmean((prior[k]-y)**2 for k, y in targets))
            for key, pred in offers.items():
                losses[key].append(fmean((pred[k]-y)**2 for k, y in targets))
                if any(pred[k] != prior[k] for k in topics):
                    active.add(key)
        if context:
            state.update(context, fit)
            votes = _votes(context, fit)
            for (u, r), values in stats.items():
                _write(values, votes[u], r)
    if not base:
        raise ValueError("no scored day")
    return fmean(base), {key: (fmean(v), key in active) for key, v in losses.items()}


def stress():
    """Same step totals, different order. Same source means, different volume."""
    prefix = [[0, 0, 1], [1, 0, 1], [2, 0, 0]]
    right = [[j, 0, 1] for j in range(3, 38)]
    wrong = [[j, 0, 0] for j in range(38, 53)]
    def probe(contexts):
        trace = []
        score([[[], c] for c in contexts]+[[[[0, 0]], []]], [.5], trace=trace)
        return {key: values[0] for key, values in trace[0].items()}
    fall = probe([[x] for x in prefix+right+wrong])
    rise = probe([[x] for x in prefix+wrong+right])
    def volume(counts):
        return probe([[[j, 0, int(j == 0)] for j, n in enumerate(counts) for _ in range(n)]])
    even, burst = volume([6, 6, 6]), volume([16, 1, 1])
    return [dict(unit=u, rho=r, rule=a, fall=fall[k], rise=rise[k],
                 continuation=(fall[k]**2+(1-rise[k])**2)/2,
                 reversal=((1-fall[k])**2+rise[k]**2)/2,
                 balanced=even[k], concentrated=burst[k])
            for k in ARMS for u, r, a in [k]]


def _half(root, fit, parity):
    pri, results = [], {key: [] for key in ARMS}
    with (root/"test").open("rb") as f:
        for idx, line in enumerate(f):
            if idx % 2 != parity:
                continue
            base, losses = score(json.loads(line), fit)
            pri.append(base)
            for k, pair in losses.items():
                results[k].append(pair)
    if len(pri) != 2736:
        raise ValueError("incomplete pilot half")
    return pri, results


def development(folder):
    root = Path(folder)
    if (not json.loads((root/"manifest").read_bytes())["pilot"]
            or any(checksum(root/k) != v for k, v in HASHES.items())):
        raise ValueError("only the registered development packet is allowed")
    fit = priors(json.loads((root/"fit").read_bytes()))
    _, tune = _half(root, fit, 0)
    means = {k: fmean(x for x, _ in rows) for k, rows in tune.items()}
    chosen = {(u, a): min(RATES, key=lambda r: means[u, r, a])
              for u in UNITS for a in RULES}
    prior, check = _half(root, fit, 1)
    rows = []
    for u, r, a in ARMS:
        losses, active = zip(*check[u, r, a])
        harm = [x-y for x, y in zip(losses, prior, strict=True)]
        rows.append(dict(unit=u, rho=r, rule=a, selected=chosen[u, a] == r,
                         tuning_mean=means[u, r, a], mean=fmean(losses),
                         harmed=sum(x > 1e-14 for x in harm), silent=active.count(False),
                         cvar95=float(cvar95(losses)), cvar95_vs_prior=float(cvar95(harm))))
    return dict(status="PARTIAL", release="BLOCKED", development=True,
                independent=False, hashes=HASHES, tuning_even=2736, check_odd=2736,
                split="zero-based account row, even tunes mean, ties favor larger rho",
                clock="nonempty context days only, raw gate n retained",
                check_prior=fmean(prior), rows=rows, synthetic=stress())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    payload = encode(development(args.folder))+b"\n"
    path = Path(__file__).with_suffix(".json")
    if args.replay:
        if path.read_bytes() != payload:
            raise ValueError("pilot mismatch")
    else:
        with path.open("xb") as f:
            f.write(payload)
    print("verified" if args.replay else "created", checksum(path))
