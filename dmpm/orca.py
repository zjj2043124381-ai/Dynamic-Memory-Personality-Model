"""Replay an agreement-based review policy on recorded human votes.

This is an ORCA-inspired routing test, not a language-model run. The caller
provides the public CIFAR-10H releases; no files are fetched or written here.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from graphlib import TopologicalSorter
import hashlib
import io
import json
from math import comb
from pathlib import Path
import zipfile

DIGESTS = ("9b36b4550349af56c79083356312eb4af856cc5fd3caf1f669d40b9d0bbb69ff",
           "4b0283f9b2ae72a616eeb4a2a38474cc2a238eb041bfb8df5ead3a8a47f35aa3")
METRICS = ("one", "six", "stop_on_agreement", "agree", "wrong_agreement",
           "missed_repair", "avoided_regression")


def vote_types(counts, raw):
    """Only use the raw table for reference labels, never as unfiltered votes."""
    import numpy as np

    for content, expected in zip((counts, raw), DIGESTS):
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("unexpected CIFAR-10H version")
    a = np.load(io.BytesIO(counts), allow_pickle=False)
    if (a.shape != (10000, 10) or (a < 0).any() or a.sum(axis=1).min() < 6
            or not np.array_equal(a, a.astype(int))):
        raise ValueError("invalid vote table")
    truth = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z, z.open("cifar10h-raw.csv") as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            if int(r["is_attn_check"]):
                continue
            i, y = int(r["cifar10_test_test_idx"]), int(r["true_label"])
            if not 0 <= y < 10 or truth.setdefault(i,y) != y:
                raise ValueError("conflicting reference")
    if set(truth) != set(range(len(a))):
        raise ValueError("unmatched reference")
    # The first count denotes the reference. All other categories are exchangeable.
    return Counter((int(row[truth[i]]), *sorted(
        (int(v) for j,v in enumerate(row) if j != truth[i] and v), reverse=True))
        for i,row in enumerate(a))


def _panels(votes, left=6, prefix=(), ways=1):
    if not left:
        yield prefix, ways
    elif votes:
        for k in range(max(0, left-sum(votes[1:])), min(votes[0],left)+1):
            yield from _panels(votes[1:], left-k, prefix+(k,), ways*comb(votes[0],k))


def exact(votes):
    """Expectation over distinct ballot positions, not independent draws.

    Condition on the unordered panel. Its first two ballots are a random
    ordered pair among 30. A tie has a uniform random winner. All labels
    have equal voting weight; the reference is used only for scoring.
    """
    if (not votes or any(type(v) is not int or v < 0 for v in votes)
            or sum(votes) < 6):
        raise ValueError("need at least six nonnegative integer ballots in total")
    n = sum(votes)
    total = comb(n,6)
    full = early = agree = wrong = missed = saved = Fraction(0)
    for panel, ways in _panels(votes):
        lead = max(panel)
        hit = Fraction(int(panel[0] == lead), panel.count(lead))
        same = Fraction(sum(v*(v-1) for v in panel),30)
        good = Fraction(panel[0]*(panel[0]-1),30)
        prob = Fraction(ways,total)
        full += prob*hit
        early += prob*(good + (1-same)*hit)
        agree += prob*same
        wrong += prob*(same-good)
        missed += prob*(same-good)*hit
        saved += prob*good*(1-hit)
    return (Fraction(votes[0],n), full, early, agree, wrong, missed, saved)


def summarize(types, draws=4999, seed=292):
    """Paired bootstrap of images. Use fixed counts, no resampling of workers."""
    import numpy as np

    if not types or draws < 100 or any(type(n) is not int or n < 1 for n in types.values()):
        raise ValueError("expected vote types with positive counts and >=100 draws")
    keys = sorted(types)
    count = np.array([types[k] for k in keys])
    n = int(count.sum())
    a = np.array([exact(k) for k in keys], dtype=float)

    def stats(freq):
        means = (freq/n) @ a
        one, six, early, agree = means[..., :4].T
        reads = 6-4*agree
        # Budget-matched lotteries. Recalculate the mixing rates in each draw.
        random_26 = one + (six-one)*(reads-2)/4
        random_16 = one + (six-one)*(reads-1)/5
        extra = np.stack((reads,random_26,random_16),axis=-1)
        gaps = np.stack((early-one,early-six,early-random_26,early-random_16),axis=-1)
        return np.concatenate((means, extra), axis=-1), gaps

    base, gain = stats(count)
    rng = np.random.default_rng(seed)
    dev = []
    for start in range(0,draws,128):
        freq = rng.multinomial(n,count/n,size=min(draws-start,128))
        delta = stats(freq)[1]-gain
        dev.extend(np.abs(delta).max(axis=1))
    radius = float(np.quantile(dev,.95))
    names = (*METRICS,"reads","random_26","random_16")
    rivals = ("one","six","random_26","random_16")
    return dict(images=n, ballots=sum(sum(k)*types[k] for k in keys), types=len(keys),
                draws=draws, seed=seed, means=dict(zip(names,base.tolist())),
                early_minus={k:dict(gain=float(g), simultaneous95=[float(g-radius),
                             float(g+radius)]) for k,g in zip(rivals,gain)})


def review_plan(dependencies, changed, *, alternatives=None):
    """Flag changed artifacts and unsupported descendants in dependency order.

    Keys include inputs. Each required parent must be current. For every
    alternative group at least one pre-certified substitute must be current.
    Missing edges cannot be inferred. Planning does not certify any evidence.
    """
    def names(items):
        if isinstance(items, (str,bytes)):
            raise ValueError("use a collection of names")
        return set(items)

    required = {k:names(v) for k,v in dependencies.items()}
    choices = {k:tuple(names(group) for group in groups)
               for k,groups in (alternatives or {}).items()}
    if not choices.keys() <= required.keys() or any(
            not groups or not all(groups) for groups in choices.values()):
        raise ValueError("unknown target or empty group of alternatives")
    graph = {k:parents.union(*choices.get(k,())) for k,parents in required.items()}
    stale = names(changed)
    if stale.union(*graph.values()).difference(graph):
        raise ValueError("unknown dependency or changed artifact")
    steps = []
    for name in TopologicalSorter(graph).static_order():
        unsupported = any(group <= stale for group in choices.get(name,()))
        if name in stale or required[name] & stale or unsupported:
            stale.add(name)
            steps.append(name)
    return tuple(steps)


def _audit_draw(phase):
    """One synthetic 40-root audit. The coupled streams are intentional here."""
    modulus = 1 << 32
    step = modulus // 4
    # Each decision has two opportunities. Select ten anonymized positions
    # and map the response *at that position* back to its physical root.
    order = list(range(40))
    roots = order.copy()
    response = []
    state = phase
    for i in range(39, -1, -1):
        state = (1664525*state + 1013904223) % modulus
        # The multiplier is 1 mod 4, so the three offsets never change.
        response.append((state + 2*step) % modulus < 3*step)
        if i:
            # Floor of (i+1) times the midpoint uniform, in integer arithmetic.
            j = ((2*((state+step) % modulus)+1)*(i+1)) >> 33
            k = ((2*((state+3*step) % modulus)+1)*(i+1)) >> 33
            order[i], order[j] = order[j], order[i]
            roots[i], roots[k] = roots[k], roots[i]
    return tuple((roots[pos], response[pos]) for pos in order[:10])


def audit_phase_counts(phases=range(513, 1 << 32, 2048)):
    """Exact joint review and response counts for a synthetic failure case.

    By default enumerate all 2**21 initial states congruent to 513 mod 2048.
    These deterministic counts describe this design only. The human vote
    replay and its bootstrap never use this deliberately dependent sampler.
    """
    counts = [0]*40
    for phase in phases:
        for root, responded in _audit_draw(phase):
            counts[root] += responded
    return tuple(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, help="cifar10h-counts.npy")
    parser.add_argument("raw", type=Path, help="cifar10h-raw.zip")
    args = parser.parse_args()
    types = vote_types(args.counts.read_bytes(), args.raw.read_bytes())
    print(json.dumps(summarize(types), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
