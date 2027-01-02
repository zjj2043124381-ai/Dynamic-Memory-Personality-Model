"""R70 joint gate, continuous loss and paired whole-base uncertainty."""
from statistics import fmean
from . import evidence as e, oracle

SEEDS = tuple(range(70071, 70081))
CONTRASTS = (("verified", "joint"), ("joint", "votes"))
DRAWS, SEED = 2000, 70091


def _decision(d1, d2, pair):
    return dict(strict_mean=pair["mean"] < 0, fewer_or_equal_harmed=d1["harmed"] <= d2["harmed"],
                no_tail_increase=d1["tail5"] <= d2["tail5"], balance=pair["harmed"] <= pair["helped"])


def compare(seeds=SEEDS, people=96):
    """A row is a coupled world. Never resample individual waves or separate copies."""
    import numpy as np
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or people < 8 or people % 8:
        raise ValueError("unbalanced profiles")
    scenarios = list(e.CASES)
    tables = {k: {a: [] for a in e.ARMS} for k in scenarios}
    for seed in seeds:
        for i in range(people//8):
            for k in scenarios:
                stream, target = e.fixture(seed, k, i)
                for arm in e.ARMS:
                    raw = e.play(stream, arm)
                    tables[k][arm].append(e._loss(raw, target.outcomes))
    n = len(seeds)*(people//8)
    cases = dict(tables)
    cases["all"] = {a: [value for k in scenarios for value in tables[k][a]] for a in e.ARMS}
    rng = np.random.default_rng(SEED)
    boot = rng.integers(n, size=(DRAWS, n))
    expectations = oracle.report()
    result = {}
    for a, b in CONTRASTS:
        name = a+"-"+b
        cols = []
        output = {}
        for k, table in cases.items():
            x, y = table[a], table[b]
            A, B, paired = e._effect(x), e._effect(y), e._pair(x, y)
            flags = _decision(A, B, paired)
            if k != "all":
                estimate = expectations["cells"][k]["paired"][name]
                series = (np.asarray(x)-np.asarray(y))/(4*e.WAVES*e.SCALE**2)
                cols.append(series)
            else:
                estimate = expectations["equal_regime_mean"][name]
                series = np.array(cols).mean(axis=0)
            if abs(fmean(series)-paired["mean"]) > 1e-14:
                raise ArithmeticError("paired denominators")
            limits = np.quantile(series[boot].mean(axis=1), [.025, .975]).tolist()
            output[k] = dict(left=A, right=B, difference=paired, expected=estimate,
                             descriptive_interval=limits, gates=flags, passes=all(flags.values()))
        result[name] = dict(scenarios=output,
                            universal=all(output[k]["passes"] for k in scenarios))
    return dict(status="PARTIAL", release="BLOCKED", synthetic_only=True, independent_bases=n,
                seed=SEED, bootstraps=DRAWS, comparisons=result)
