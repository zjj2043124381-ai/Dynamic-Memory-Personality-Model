"""Can a learned value of four more reports improve a six-report decision?

All ten reports are sampled without replacement from the same public vote
histogram. Their order is simulated. No model sees labels or later reports
at ranking time. The reference is used to measure changes in tie-aware score.
"""
import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from .orca import _panels, vote_types


def _profile(votes):
    return tuple(sorted(filter(bool, votes), reverse=True))


def partition(types):
    """Balance five folds by size, keeping label-free histograms intact."""
    size = Counter()
    for votes, n in types.items():
        if (not votes or any(type(v) is not int for v in (*votes, n))
                or min(votes) < 0 or sum(votes) < 10 or n <= 0):
            raise ValueError("need nonnegative counts, ten votes and positive multiplicity")
        size[_profile(votes)] += n
    if len(size) < 5:
        raise ValueError("need at least five different vote profiles")
    loads = [0] * 5
    assignment = {}
    for p in sorted(size, key=lambda p: (-size[p], p)):
        f = loads.index(min(loads))
        assignment[p] = f
        loads[f] += size[p]
    return assignment


def _score(reports):
    """Expected credit of a plurality decision under uniform random ties."""
    counts = np.zeros((len(reports), int(reports.max())+1), int)
    for r in reports.T:
        counts[np.arange(len(r)), r] += 1
    top = counts == counts.max(axis=1, keepdims=True)
    return top[:, 0] / top.sum(axis=1)


def _draw(votes, u):
    remaining = np.tile(np.asarray(votes, dtype=int), (len(u), 1))
    panel = np.empty(u.shape, int)
    for j, col in enumerate(u.T):
        ticket = np.floor(col*(sum(votes)-j))
        selected = (remaining.cumsum(axis=1) <= ticket[:, None]).sum(axis=1)
        panel[:, j] = selected
        remaining[np.arange(len(u)), selected] -= 1
    return panel


def _codes(first):
    """Label-invariant six-position code using each report's first match."""
    if first.ndim != 2 or first.shape[1] != 6:
        raise ValueError("only the first six reports may enter")
    canon = (first[:, :, None] == first[:, None, :]).argmax(axis=2)
    return canon @ (6**np.arange(6))


def _patterns(prefix=(0,)):
    """Enumerate set partitions without using a training or test sample."""
    if len(prefix) == 6:
        yield prefix
        return
    for j in range(max(prefix)+2):
        yield from _patterns(prefix+(j,))


def _shape(panel):
    return tuple(sorted(filter(bool, panel), reverse=True))


def _shape_index(patterns):
    keys = [_shape(Counter(row).values()) for row in patterns]
    unique = sorted(set(keys))
    return unique, np.array([unique.index(k) for k in keys])


def _hit(counts):
    return int(counts[0] == max(counts))/counts.count(max(counts))


def _conditional(ten, shapes):
    """Condition on the full panel, then average over the six-report subsets."""
    value = np.zeros((len(shapes), 5))
    for six, ways in _panels(ten, 6):
        a, b = _hit(six), _hit(ten)
        value[shapes.index(_shape(six))] += ways*np.array(
            (1, a, b, max(b-a, 0), max(a-b, 0)))
    return value/comb(10, 6)


def _exact(votes, shapes, memo):
    # Alternatives apart from the reference are exchangeable. A zero count
    # of the reference must still be retained when compressing the panel.
    mass = Counter()
    for ten, ways in _panels(votes, 10):
        mass[(ten[0], *_shape(ten[1:]))] += ways
    out = np.zeros((len(shapes), 5))
    for ten, ways in mass.items():
        if ten not in memo:
            memo[ten] = _conditional(ten, shapes)
        out += ways*memo[ten]
    return out/comb(sum(votes), 10)


def _simulated(votes, n, repeats, rng, codebook):
    panel = _draw(votes, rng.random((n*repeats, 10)))
    first = panel[:, :6]
    a, b = _score(first), _score(panel)
    index = codebook[_codes(first)]
    mass = np.zeros((n, 203, 5))
    for field, values in enumerate((np.ones(len(a)), a, b, np.maximum(b-a, 0),
                                    np.maximum(a-b, 0))):
        np.add.at(mass[:, :, field], (np.arange(len(a))//repeats, index), values)
    return mass/repeats


def replay(types, repeats=0, seed=281):
    """Yield expected mass, scores and improvement/regression by image and state.

    Exact enumeration is the default. For each unlabeled six-vote count shape
    all compatible partitions of the six positions have equal probability.
    Positive repeats instead simulate ordered panels, as a sensitivity check.
    """
    if type(repeats) is not int or repeats < 0:
        raise ValueError("nonnegative integer repeats required")
    split = partition(types)
    rng = np.random.default_rng(seed)
    # Use first-appearance indices in place of arbitrary labels.
    raw = np.array(list(_patterns()))
    codes = _codes(raw)
    patterns = codes[:, None] // (6**np.arange(6)) % 6
    codebook = np.full(6**6, -1)
    codebook[codes] = np.arange(len(codes))
    shapes, index = _shape_index(patterns)
    ways = np.bincount(index)[index, None]
    batches, mult = ([[] for _ in range(5)] for _ in range(2))
    memo = {}
    for v, n in sorted(types.items()):
        f = split[_profile(v)]
        if repeats:
            rows = _simulated(v, n, repeats, rng, codebook)
            mult[f].extend([1]*n)
        else:
            rows = (_exact(v, shapes, memo)[index]/ways)[None, :, :]
            mult[f].append(n)
        batches[f].append(rows)
    return patterns, [(np.concatenate(group), np.array(m))
                      for group, m in zip(batches, mult)]


def descriptors(patterns, mask="FDL"):
    """Proxies F/D/L in a short replay. Disabled blocks are zeroed.

    F restores accessibility with a matching cue. D changes the stored
    strength of a trace. L retains simple statistics over all six reports.
    All labels here are mutually exclusive alternatives to the same query.
    """
    if set(mask) - set("FDL"):
        raise ValueError("unknown feature block")
    rows = []
    for p in patterns:
        group = np.asarray(p)
        same = group == group[-1]
        # A minimal readout of the last two reports, present in every arm.
        row = [float(same[-2])]
        weights = np.full(6, 0.5)
        if "D" in mask:
            for t in range(1, 6):
                w = weights[:t]
                target = (group[:t] == group[t]).astype(float)
                eta = 0.4 * (0.5 + 0.5*w) * (0.5 + 0.5*target)
                w += eta * (target-w)
        access = np.where(same, 1.0, 0.25) if "F" in mask else np.ones(6)
        row.extend((access.mean()-1, weights.mean()-0.5,
                    weights.std(), (access*weights).mean()-0.5))
        cnt = np.sort(np.bincount(group, minlength=6))
        row.extend((cnt[-1]/6, (cnt[-1]-cnt[-2])/6,
                    np.count_nonzero(cnt)/6, (cnt @ cnt-6)/30)
                   if "L" in mask else (0.,)*4)
        rows.append(row)
    return np.array(rows)


def allocation(value, count, budget, allowed=None):
    """Spend an expected budget on top scores, randomizing across cutoff ties."""
    value, count = np.asarray(value, float).round(12), np.asarray(count, float)
    if (value.ndim != 1 or count.shape != value.shape or not np.isfinite(budget)
            or budget < 0 or (count < 0).any() or not np.isfinite(count).all()
            or not np.isfinite(value).all()):
        raise ValueError("invalid ranks, frequencies or budget")
    eligible = count > 0
    if allowed is not None:
        if np.shape(allowed) != value.shape:
            raise ValueError("invalid eligibility")
        eligible &= np.asarray(allowed, bool)
    a = np.zeros_like(count)
    if count[eligible].sum() <= budget:
        a[eligible] = 1
    elif budget > 0:
        order = np.flatnonzero(eligible)
        order = order[np.argsort(-value[order], kind="stable")]
        idx = np.searchsorted(np.cumsum(count[order]), budget)
        cut = value[order[min(idx, len(order)-1)]]
        ahead, tie = eligible & (value > cut), eligible & (value == cut)
        a[ahead] = 1
        a[tie] = np.clip((budget-count[ahead].sum())/count[tie].sum(), 0, 1)
    return a


def _fit(x, counts, total, params=None, steps=120):
    """Full-batch Adam on squared errors, aggregated exactly by prefix state."""
    if counts.sum() <= 0:
        raise ValueError("empty training population")
    if params is None:
        rng = np.random.default_rng(73)
        params = [rng.normal(0, 0.32, (x.shape[1], 12)), np.zeros(12),
                  rng.normal(0, 0.06, 12), np.zeros(1)]
    theta = [w.copy() for w in params]
    m, v = ([np.zeros_like(w) for w in theta] for _ in range(2))
    for k in range(1, steps+1):
        a, b, c, d = theta
        h = np.tanh(x @ a + b)
        grad = (counts*(h @ c + d)-total)/counts.sum()
        hidden = grad[:, None]*c*(1-h*h)
        gradients = (x.T @ hidden, hidden.sum(0), h.T @ grad, grad.sum())
        for i, g in enumerate(gradients):
            m[i] = 0.9*m[i]+0.1*g
            v[i] = 0.999*v[i]+0.001*g*g
            theta[i] -= 0.02*(m[i]/(1-0.9**k))/(np.sqrt(v[i]/(1-0.999**k))+1e-8)
    a, b, c, d = theta
    return theta, np.tanh(x @ a + b) @ c + d


def search_offset(predicted, quiet, count, gain, fraction):
    """Compare local mutation with a census of the same 21 offsets on validation."""
    def assess(k):
        prob = allocation(predicted+quiet*(k/100), count, fraction*count.sum())
        return float(prob @ gain)

    scores = {0: assess(0)}

    def best(candidates):
        return max(candidates, key=lambda k: (scores[k], -abs(k), -k))

    # A local search can stop at a plateau. It may only inspect its neighbors.
    visited = {0}
    k = 0
    for radius in (4, 2, 1, 1):
        options = {max(-10, k-radius), k, min(10, k+radius)}
        for candidate in options-visited:
            scores[candidate] = assess(candidate)
        visited.update(options)
        k = best(options)
    for candidate in set(range(-10, 11))-visited:
        scores[candidate] = assess(candidate)
    return k, best(scores), len(visited)


def _totals(fold):
    rows, size = fold
    table = np.einsum("i,ijk->kj", size, rows)
    return table[0], table[2]-table[1], table[0]-table[1]


MASKS = ("", "F", "D", "L", "FD", "FL", "DL", "FDL")


def learn(features, quiet, train, calibration, fraction):
    """No test set is passed to either fitting or offset selection."""
    n, gain, mistakes = train
    x = features["FDL"]
    alert = ~quiet
    init = _fit(x, n*alert, gain*alert)[0]
    _, old = _fit(x, n*alert, gain*alert, init)
    pred = {"random": np.zeros(len(n)), "margin": -x[:, 6],
            "hard": old, "unlock": old, "lookup": gain/(n+1)}
    risk_start = _fit(x, n*alert, mistakes*alert)[0]
    pred["risk"] = _fit(x, n, mistakes, risk_start)[1]
    design = np.column_stack([np.ones(len(n)), x])
    pred["ridge"] = design @ np.linalg.solve(
        design.T @ (n[:, None]*design)+0.1*np.eye(design.shape[1]), design.T @ gain)
    # Order-free count shape, with one zero-gain pseudocount per shape.
    _, index = _shape_index(np.array(list(_patterns())))
    pred["shape"] = (np.bincount(index, weights=gain) /
                     (np.bincount(index, weights=n)+1))[index]
    for mask in MASKS:
        z = features[mask]
        start = init if mask == "FDL" else _fit(z, n*alert, gain*alert)[0]
        pred["net_"+(mask or "none")] = _fit(z, n, gain, start)[1]
    value = pred["net_FDL"]
    k, best, tried = search_offset(value, quiet, *calibration[:2], fraction)
    pred["local"] = value+quiet*(k/100)
    pred["census"] = value+quiet*(best/100)
    return pred, (k, best, tried)


def _paired(a, b):
    """Conditional on frozen fits, cutoffs and panel law, image as unit."""
    diff = a-b
    mean = diff.mean()
    width = 1.96*diff.std(ddof=1)/np.sqrt(len(diff))
    return [float(10000*d) for d in (mean, mean-width, mean+width)]


def price_cut(scores, calibration, price):
    """Select a threshold using only calibration net scores. Ties read less."""
    n, gain = calibration[:2]
    cuts = np.r_[np.arange(-10, 101)/100, np.inf]
    utility = (scores[None, :] > cuts[:, None]) @ (gain-price*n)
    return cuts[np.flatnonzero(utility >= utility.max()-1e-12)[-1]]


def study(types, repeats=0, seed=281, fraction=0.05):
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0,1]")
    patterns, folds = replay(types, repeats, seed)
    features = {m: descriptors(patterns, m) for m in MASKS}
    quiet = patterns[:, -1] == patterns[:, -2]
    parts = [_totals(f) for f in folds]
    size = sum(types.values())
    before = sum(m @ r[:, :, 1].sum(1) for r, m in folds)
    after = sum(m @ r[:, :, 2].sum(1) for r, m in folds)
    result = {"images": size, "profiles": len(partition(types)),
              "states": len(patterns), "repeats": repeats,
              "seed": seed if repeats else None, "fraction": fraction,
              "six": before/size, "ten": after/size}
    stats, effects, details = {}, {}, []
    price_rules = ("net_FDL", "risk", "shape")
    prices = {price: {name+suffix: np.zeros(2)
                      for name in price_rules for suffix in ("", "_tuned")}
              for price in (0.02, 0.06, 0.10)}
    for i, (rows, mult) in enumerate(folds):
        j = (i+1) % 5
        train = np.sum([parts[f] for f in range(5) if f not in (i, j)], axis=0)
        scores, offsets = learn(features, quiet, train, parts[j], fraction)
        n, gain, _ = parts[i]
        # Separate uncapped policies. Risk serves as a deliberately naive
        # upper bound on gain, as if extra reports always repaired the answer.
        for price, by_name in prices.items():
            for name in price_rules:
                cut = price_cut(scores[name], parts[j], price)
                for suffix, threshold in (("", price), ("_tuned", cut)):
                    use = (scores[name] > threshold).astype(float)
                    by_name[name+suffix] += [use @ n, use @ (gain-price*n)]
        delta = rows[:, :, 2]-rows[:, :, 1]
        budget = fraction*mult.sum()
        if n[~quiet].sum()+1e-10 < budget:
            raise ValueError("hard rule cannot fill this budget, reduce the fraction")
        up = mult @ rows[:, :, 3]
        down = mult @ rows[:, :, 4]
        for name, s in scores.items():
            prob = allocation(s, n, budget, ~quiet if name == "hard" else None)
            effects.setdefault(name, []).append(np.repeat(delta @ prob, mult))
            acc = stats.setdefault(name, np.zeros(5))
            acc += [prob @ n, prob @ (n*quiet), prob @ up, prob @ down,
                    prob @ (gain*quiet)]
        details.append({"test": i, "images": int(mult.sum()),
                        "local_k_census_k_local_count": offsets,
                        "quiet_share": float(n @ quiet/mult.sum()),
                        "quiet_gain_if_all": float(gain @ quiet/mult.sum()),
                        "delta_per_10k": {name: float(10000*arr[-1].mean())
                                          for name, arr in effects.items()}})
    result["price_per_review"] = {
        str(price): {name: {"review_fraction": reads/size,
                            "net_per_10k": surplus*10000/size}
                     for name, (reads, surplus) in by_name.items()}
        for price, by_name in prices.items()}
    result["folds"] = details
    result["rules"] = {}
    for name, (reviews, q, up, down, dq) in stats.items():
        result["rules"][name] = dict(
            accuracy=(before+up-down)/size, gain_per_10k=(up-down)*10000/size,
            read_fraction=reviews/size, share_quiet=q/reviews,
            up_per_10k=up*10000/size, down_per_10k=down*10000/size,
            quiet_gain_per_10k=dq*10000/size,
            break_even_per_extra_vote=(up-down)/(4*reviews))
    totals = {name: np.concatenate(arr) for name, arr in effects.items()}
    result["paired_per_10k"] = {
        name+"-"+baseline: _paired(totals[name], totals[baseline])
        for name, baseline in [("unlock", "hard"), ("net_FDL", "unlock"),
                               ("net_FDL", "margin"), ("net_FDL", "random"),
                               ("net_FDL", "risk"),
                               ("net_FDL", "net_L"), ("net_FDL", "lookup"),
                               ("net_FDL", "ridge"), ("net_FDL", "shape"),
                               ("local", "net_FDL"),
                               ("census", "net_FDL"), ("census", "local")]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, help="cifar10h-counts.npy")
    parser.add_argument("raw", type=Path, help="cifar10h-raw.zip")
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument("--seed", type=int, default=281)
    parser.add_argument("--fraction", type=float, default=0.05)
    args = parser.parse_args()
    types = vote_types(args.counts.read_bytes(), args.raw.read_bytes())
    result = study(types, args.repeats, args.seed, args.fraction)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
