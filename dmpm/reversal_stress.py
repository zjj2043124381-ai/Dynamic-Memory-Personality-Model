"""Exploratory 4 x 4 environment test. No external labels or fitting."""
from __future__ import annotations

import json
import numpy as np

from .person_risk import paired_risk

SCENARIOS = ("stable", "reverse", "burst", "return")
SIGNALS = (.50, .58, .72, .87)
NAMES = ("context_filter", "always", "window", "fast_q", "equal_mix")
N = 512
H = 100


def streams():
    # Shared innovations align each synthetic person across environments.
    u = np.random.Generator(np.random.PCG64(37102)).random((N, H))
    for level in SIGNALS:
        for case in SCENARIOS:
            probs = np.full(H, level)
            if case == "reverse":
                probs[40:] = 1-level
            elif case == "burst":
                probs[40:46] = .5
            elif case == "return":
                probs[40:65] = 1-level
            yield case, level, (u < probs).astype(float)


def predict(observations):
    """No current response, regime, trial-to-switch or true strength in features."""
    x = np.asarray(observations, float)
    if x.ndim != 2 or not np.isin(x, [0., 1.]).all() or not min(x.shape):
        raise ValueError("binary panel required")
    n, tmax = x.shape
    output = np.empty((n, tmax, len(NAMES)))
    slow = fast = np.full(n, .72)
    belief = np.ones(n)
    for t in range(tmax):
        # Fixed initial positive context, one transition hazard after each outcome.
        p = .28 + .44*belief
        w = (1.44 + x[:, max(0, t-8):t].sum(axis=1))/(2 + min(8, t))
        output[:, t] = np.column_stack((p, slow, w, fast, (slow+w+fast)/3))
        y = x[:, t]
        posterior = belief*np.where(y == 1, .72/p, .28/(1-p))
        belief = .02 + .96*posterior
        slow = .88*slow + .12*y
        fast = fast + np.where(abs(y-fast) >= .30, .5, .125)*(y-fast)
    return output


def run():
    result = []
    for case, level, y in streams():
        loss = ((predict(y)-y[:, :, None])**2).mean(axis=1)
        report = paired_risk(loss, NAMES, seed=37103, alpha=.05/16)
        contrasts = {}
        for arm, data in report["contrasts"].items():
            contrasts[arm] = dict(
                mean=data["mean_harm"]["estimate"],
                interval=data["mean_harm"]["bootstrap_simultaneous"],
                bounded=data["mean_harm"]["bounded_simultaneous"],
                tail=data["cvar95_harm"]["estimate"],
                tail_interval=data["cvar95_harm"]["bootstrap_simultaneous"],
                delta_tail=data["delta_cvar95"]["estimate"], harmed=data["harmed"])
        result.append(dict(case=case, strength=level, versus=contrasts,
                           mean=report["policies"]["context_filter"]["mean"]))
    return dict(status="PARTIAL", release_gate="BLOCKED", scope="synthetic exploratory",
                seed=37102, bootstrap_seed=37103, draws=4000, n=N, horizon=H, cells=result)


def adaptive_strength(x):
    """Marginalize five possible emission strengths instead of fixing one."""
    levels = np.array([.5, .6, .7, .8, .9])
    high = np.full((len(x), len(levels)), 1/len(levels))
    low = np.zeros_like(high)
    p = np.empty_like(x, dtype=float)
    for j in range(x.shape[1]):
        p[:, j] = (high*levels + low*(1-levels)).sum(axis=1)
        like = np.where(x[:, j, None] == 1, levels, 1-levels)
        a, b = high*like, low*(1-like)
        normalizer = (a+b).sum(axis=1, keepdims=True)
        high, low = (.98*a+.02*b)/normalizer, (.02*a+.98*b)/normalizer
    return p


def transfer():
    """Exploratory follow-up on new strengths, noise, switch times and people."""
    u = np.random.Generator(np.random.PCG64(37202)).random((N, H))
    cells = []
    for level in (.54, .64, .76, .84):
        for case in SCENARIOS:
            p = np.full(H, level)
            if case == "reverse":
                p[47:] = 1-level
            elif case == "burst":
                p[47:56] = .5
            elif case == "return":
                p[47:73] = 1-level
            y = (u < p).astype(float)
            new = adaptive_strength(y)
            forecasts = np.concatenate([new[:, :, None], predict(y)], axis=2)
            risk = paired_risk(((forecasts-y[:, :, None])**2).mean(axis=1),
                               ("adaptive_strength", *NAMES), seed=37203, alpha=.05/16)
            cells.append(dict(case=case, strength=level, contrasts={
                name: dict(mean=c["mean_harm"]["estimate"],
                           mean_interval=c["mean_harm"]["bootstrap_simultaneous"],
                           tail=c["cvar95_harm"]["estimate"],
                           harmed=c["harmed"])
                for name, c in risk["contrasts"].items()}))
    return dict(status="PARTIAL", release_gate="BLOCKED", scope="exploratory synthetic follow-up",
                seed=37202, bootstrap_seed=37203, draws=4000, n=N, horizon=H, cells=cells)


if __name__ == "__main__":
    print(json.dumps({"fixed": run(), "adaptive": transfer()}, sort_keys=True))
