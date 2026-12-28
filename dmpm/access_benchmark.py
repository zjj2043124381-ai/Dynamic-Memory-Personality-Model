"""Apply the same access contracts to six original action forecasters.

The changing task is a reused stress domain, separate from the external
stay/switch sample. Every input for a decision is available at its own time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import access as a, incremental as v

N, VISITS = 150, 2
PRIMARY = ("budget", "timing", "restore", "heads")
FAMILY = len(PRIMARY)*(len(v.MODELS)-1)+len(PRIMARY)+1


def sample(archive):
    # The old row key is always the previous session, never the current visit.
    _, early = v.cohorts(archive)
    shared = np.stack([h for h, _ in early["ny"]])
    dev = [(h, x[:N]) for h, x in early["lisbon"]]
    _, different, _ = v.ts.load_changing(archive)
    test = [(person[j, -N:], person[j+1, :N])
            for person in different for j in range(VISITS)]
    if (len(shared), len(dev), len(test)) != (27, 40, 84):
        raise ValueError("unexpected groups")
    prior = v.l.common_coefficients(shared)
    return v.replay(prior, dev), v.replay(prior, test)


def policy(train, target):
    x, history, dev_loss = train
    z, g, base = target
    i = np.arange(len(z))
    pilot = g[:, 0]-a.READ
    cut, start, hold = a.plans(v.inputs(x[:, :3], history[:, 0]), history,
                               v.inputs(z[:, :3], g[:, 0]))
    forecast, _ = v.estimate(z, g[:, 0], v.fit(x, history))
    actions = v.decide(forecast)
    fixed = {}
    for key, table, reward in (("budget", (history-a.READ).cumsum(1),
                               (g-a.READ).cumsum(1)),
                              ("timing", a.timing(history), a.timing(g)),
                              ("restore", a.restore(history), a.restore(g))):
        best = table.mean(0).argmax()
        fixed[key] = (int(best), reward[:, best]/6 + (0 if key == "budget" else pilot/6))
    dev_cut = v.choose_cut(history)
    fixed["heads"] = (dev_cut, (g[:, :dev_cut]-a.READ).sum(1)/6)
    options = dict(
        budget=((g-a.READ).cumsum(1)[i, cut]-a.CHECK)/6,
        timing=(pilot+a.timing(g)[i, start]-a.CHECK*(1+(start > 0).astype(int)))/6,
        restore=(pilot+a.restore(g)[i, hold]-a.CHECK)/6,
        heads=v.payoff(g, actions).mean(1))
    charge = (history[:, :dev_cut]-a.READ).sum(1)/6
    return dict(absolute={k: base-y for k, y in options.items()}, fixed=fixed,
                net=options, development=float((dev_loss-charge).mean()),
                simple=base-fixed["heads"][1], no_access=base,
                always=base-(g-a.READ).mean(1),
                stop50=base-(g[:, :2]-a.READ).sum(1)/6,
                recovery_choices=np.bincount(hold, minlength=3).tolist(),
                heads_active=int(actions.sum()))


def contrast(x):
    people = x.reshape(-1, VISITS).mean(1)
    return dict(paired=v.b.contrast(people, FAMILY), wins=int((people > 0).sum()),
                tail=v.tail(people), visits=x.reshape(-1, VISITS).mean(0).tolist())


def compare(dev, test):
    x, ref = dev
    z, target = test
    scores = {}
    for name in v.MODELS:
        old_loss, old = ref[name]
        loss, g = target[name]
        if old_loss.shape != old.shape or loss.shape != g.shape or g.shape[1] != 6:
            raise ValueError("need six paired loss and gain blocks per visit")
        scores[name] = policy((x, old, old_loss.mean(1)), (z, g, loss.mean(1)))
    chosen = min(scores, key=lambda k: scores[k]["development"])
    anchor = scores["linked"]
    details = {}
    for name, s in scores.items():
        details[name] = dict(
            average={k: float(x.mean()) for k, x in s["absolute"].items()},
            references={k: float(s[k].mean()) for k in ("simple", "no_access", "always", "stop50")},
            fixed_indices={k: val[0] for k, val in s["fixed"].items()},
            incremental={k: float((s["net"][k]-s["fixed"][k][1]).mean()) for k in PRIMARY},
            recovery_choices=s["recovery_choices"], heads_active=s["heads_active"])
    tests = {}
    for key in PRIMARY:
        for name, s in scores.items():
            if name != "linked":
                tests[key+"_"+name] = contrast(s["absolute"][key]-anchor["absolute"][key])
        tests[key+"_fixed"] = contrast(anchor["net"][key]-anchor["fixed"][key][1])
    tests["heads_champion"] = contrast(scores[chosen]["simple"]-anchor["absolute"]["heads"])
    if len(tests) != FAMILY:
        raise ValueError("incomplete test family")
    return dict(chosen=chosen, models=details, tests=tests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    print(json.dumps(compare(*sample(p.parse_args().archive.read_bytes())),
                     sort_keys=True, allow_nan=False))
