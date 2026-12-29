"""Stopping after a paid history and a pause. No coupling or quota across people."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import renewal as r

STARTS = (2, 6, 14, 30)
PUBLIC = (9, 11, 13)  # latest and cumulative public loss, context change
ALL = (4, 7, 8) + PUBLIC  # paid gain history, latest paid gain and disagreement
COST = r.CHECK / r.B
BASES = ("linked", "Q", "window", "state_window")


def chain(start):
    if start not in STARTS:
        raise ValueError("expected an original paused prefix")
    return [start << i for i in range(r.B - start.bit_length())]


def paths(tree, nodes):
    """Score the complete plans: wait k blocks, then read every remaining block."""
    size = 1 << len(nodes)
    plans = nodes[0]*size + (size >> np.arange(len(nodes)+1)) - 1 - r.N
    loss = tree.public[:, None] - r.schedules(tree.gain)[:, plans]
    # Check the path differences independently with the one-block recursion.
    delay_cost = r.local_values(tree)[:, nodes] / r.B
    if not np.allclose(np.diff(loss, axis=1), delay_cost, atol=1e-12, rtol=0):
        raise ArithmeticError("local values disagree with the complete plans")
    return loss


def ridge(x, y, z):
    """Standardize with development data only. Minimize MSE + squared slopes."""
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-12] = 1.
    design = (x-center)/scale
    avg = y.mean()
    coef = np.linalg.solve(design.T @ design + len(y)*np.eye(x.shape[1]),
                           design.T @ (y-avg))
    return avg + design @ coef, avg + ((z-center)/scale) @ coef


def decide(train, info, nodes, *, features=ALL, margin=1., once=False):
    """Fit backwards using realized returns of the fitted suffix, never its oracle.

    Only the development tree has labels. Each decision uses that node's inputs,
    and only a wait reaches the next decision. Development is not a validation set.
    """
    if len(train.info) < 2 or not nodes or len(info) == 0:
        raise ValueError("empty trajectory or insufficient development data")
    if once:
        nodes = nodes[:1]
    later = np.zeros(len(train.info))
    delta = r.local_values(train) / r.B
    wait = np.zeros((len(info), len(nodes)), bool)
    for j in reversed(range(len(nodes))):
        node = nodes[j]
        target = later - delta[:, node]
        fitted, predicted = ridge(train.info[:, node][:, features], target,
                                  info[:, node][:, features])
        threshold = margin*target.std(ddof=1)/np.sqrt(len(target))
        wait[:, j] = predicted > threshold
        later = np.where(fitted > threshold, target, 0.) - COST
    delay = np.cumprod(wait, axis=1).sum(axis=1)
    return delay, np.minimum(delay+1, len(nodes))


def matched(loss, delay, visits, *, once=False):
    """Expected loss for random reassignment of the waits within each visit."""
    if len(delay) != len(loss) or visits < 1 or len(loss) % visits:
        raise ValueError("unaligned visit rows")
    weights = np.eye(loss.shape[1])[delay].reshape(-1, visits, loss.shape[1]).mean(0)
    checks = np.minimum(np.arange(loss.shape[1])+1, loss.shape[1]-1)
    if once:
        if np.any(delay > 1):
            raise ValueError("single decision cannot skip twice")
        checks[:] = 1
    paid = loss.reshape(-1, visits, loss.shape[1]) + COST*checks
    return (paid*weights).sum(axis=2).ravel()


def replay(train, test, visits):
    if not (visits > 0 and len(test.info) and len(test.info) % visits == 0):
        raise ValueError("incomplete participants")
    rows = np.arange(len(test.info))
    blocks, details = [], []
    for start in STARTS:
        nodes = chain(start)
        loss = paths(test, nodes)
        fixed = int(paths(train, nodes).mean(axis=0).argmin())
        values = dict(restore=loss[:, 0], uniform=loss[:, fixed],
                      never=loss[:, -1], hindsight=loss.min(axis=1))
        for name, kwargs in (("stop", {}), ("public", {"features": PUBLIC}),
                             ("zero", {"margin": 0.}), ("one", {"once": True})):
            delay, checks = decide(train, test.info, nodes, **kwargs)
            values[name] = loss[rows, delay] + COST*checks
            if name == "one":
                values["matched_one"] = matched(loss, delay, visits, once=True)
            if name == "stop":
                # Same first decision as stop, force recovery immediately after a wait.
                values["cap"] = loss[rows, np.minimum(delay, 1)] + COST
                values["matched"] = matched(loss, delay, visits)
                steps = np.diff(loss, axis=1)
                taken = np.arange(len(nodes)) < delay[:, None]
                details.append(dict(
                    waits=delay, rate=delay > 0, charges=COST*checks,
                    repeated=delay > 1,
                    avoided=(-np.minimum(steps, 0)*taken).sum(1),
                    missed=(np.maximum(steps, 0)*taken).sum(1),
                    no_return=delay == len(nodes)))
        blocks.append(values)

    def average(data):
        return {key: np.stack([b[key] for b in data], 1).reshape(-1, visits, 4)
                .mean(axis=(1, 2)) for key in data[0]}

    result, audit = average(blocks), average(details)
    if not np.allclose(result["restore"]-result["stop"],
                       audit["avoided"]-audit["missed"]-audit["charges"],
                       atol=1e-12, rtol=0):
        raise ArithmeticError("unbalanced decision ledger")
    return result, audit


def contrast(delta, index):
    n = len(delta)
    return dict(mean=float(delta.mean()), lower=float(np.quantile(
                delta[index].mean(1), .01)), improved=int((delta > 1e-12).sum()),
                bottom=float(np.sort(delta)[:(n+3)//4].mean()))


def report(models):
    """Compare losses on exactly the same people. Hindsight is a diagnostic."""
    base = "linked" if "linked" in models else "condition"
    main = models[base][0]["stop"]
    n = len(main)
    index = np.random.default_rng(38127).integers(n, size=(20000, n))
    results = {}
    for key, (values, audit) in models.items():
        if any(v.shape != (n,) or not np.isfinite(v).all()
               for v in (*values.values(), *audit.values())):
            raise ValueError("nonfinite or unmatched participants")
        results[key] = dict(loss={k: float(v.mean()) for k, v in values.items()},
                            audit={k: float(v.mean()) for k, v in audit.items()},
                            over_own_restore=contrast(values["restore"]-values["stop"], index))
    vs = {k: contrast(v-main, index) for k, v in models[base][0].items()
          if k not in ("stop", "hindsight")}
    vs.update({b: contrast(v["stop"]-main, index) for b, (v, _) in models.items()
               if b != base})
    gates = ("restore", "uniform", *BASES[1:])
    passed = (all(vs[k]["lower"] > 0 and vs[k]["bottom"] >= 0 for k in gates)
              if base == "linked" else None)
    # Post-hoc, after observing the primary comparison. Same rule on each base.
    home = models[base][0]
    short = {k: contrast(home[k]-home["one"], index)
             for k in ("restore", "uniform", "cap", "matched_one")}
    short.update({b: contrast(v["one"]-home["one"], index)
                  for b, (v, _) in models.items() if b != base})
    return dict(n=n, bases=results, over=vs, passed=passed,
                diagnostic=dict(one_over=short,
                                cap_over_restore=contrast(home["restore"]-home["cap"], index),
                                stop_over_cap=contrast(home["cap"]-main, index)))


def cohorts(archive, table):
    """Yield a common development and test replay for each model and sample."""
    g = r.g
    dev, actions, priors = g.action_samples(archive)
    slow = list(zip(*g.v.b.slow(archive)))
    common, old = g.a.development(archive)
    external = g.a.external(g.a.table(table))
    if (len(dev), len(actions), len(slow), len(external)) != (40, 84, 20, 80):
        raise ValueError("wrong cohort size")
    for base in (*BASES, "condition"):
        if base == "condition":
            prior, sample, domains = common, old, [("external", external, 4)]
        else:
            prior, sample = priors[base], dev
            domains = [("actions", actions, 2), ("paced", slow, 1)]
        grid = g.widened(sample, prior, base)[0]
        train = r.heldout(grid)
        for name, pairs, visits in domains:
            test = r.build(grid, g.widened(pairs, prior, base)[0])
            yield name, base, train, test, visits


def study(archive, table):
    result = dict(actions={}, paced={}, external={})
    for name, base, train, test, visits in cohorts(archive, table):
        result[name][base] = replay(train, test, visits)
    return {key: report(value) for key, value in result.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.archive.read_bytes(), args.table.read_bytes()),
                     sort_keys=True, allow_nan=False))
