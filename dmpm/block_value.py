"""Value of two kinds of personal memory, scored on held-out future blocks.

Offline replay. No model sees a block's outcomes before the access decision.
A personal vector can be loaded later from an archive and the observed prefix
refitted. The four potential scores are computed for evaluation only.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from scipy.special import expit
from scipy.stats import t as student

from . import retrieval_value as rv, twostep as ts

SLOW = "4e430e5f5645fd66201f45c69ad73ee5374b601a02c71ad7c5bf2ae5bafe04fa"
PATTERN = re.compile(r"data/healthy-volunteers_slow-paced-task_debrief_LS/(\d+)_session([1-4])_log")
BLOCK, STEPS = 25, 150
B = STEPS // BLOCK
MODELS = ("linked", "Q", "window", "noF", "noD", "noL")
ARMS = ("shared", "habit", "feedback", "both")
FEE = np.array([0., .0005, .0005, .001])
METER = .0001
LIMIT = np.log(4./3.) / B


def development(raw):
    base, old, new, _ = ts.load(raw)
    _, changing, _ = ts.load_changing(raw)
    # Development histories have 300 trials. Match history length and time zero.
    histories = np.concatenate([old[:, -STEPS:], changing[:, 1, -STEPS:]])
    future = np.concatenate([new[:, :STEPS], changing[:, 2, :STEPS]])
    calibration = np.r_[np.arange(40) % 4 == 3, np.arange(42) % 4 == 3]
    return base, histories, future, calibration


def slow(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        keys = ts.verified_members(z, PATTERN, SLOW)
        people = sorted({p for p, _ in keys}, key=int)
        if len(people) != 20 or len(keys) != 80:
            raise ValueError("unexpected slow task")
        return tuple(np.stack([ts.decode(z.read(keys[p, session]), STEPS) for p in people])
                     for session in ("3", "4"))


def moments(rows):
    """A cheap summary, not a score from a personal forecaster."""
    if not len(rows):
        return np.zeros(6)
    a, state, reward = rows.T
    stay = a[1:]*a[:-1]
    return np.array([a.mean(), stay.mean(), (stay*reward[:-1]).mean(),
                     (a*state).mean(), (state*reward).mean(), reward.mean()])


def information(old, current):
    if old.shape != (STEPS, 3) or current.shape != old.shape:
        raise ValueError("need a complete history and current task")
    archive = moments(old)
    out = []
    for t in range(0, STEPS, BLOCK):
        recent = moments(current[max(0, t-BLOCK):t])
        past = moments(current[:t])
        diff = np.abs(recent-archive) if t else np.zeros_like(archive)
        out.append(np.r_[t/STEPS, float(t == 0), archive, past, recent, diff])
    return np.stack(out)


def designs(rows):
    # Match twostep.before and add three structural ablations with identical cues.
    a, state, reward = rows.T
    cues, m = ts.r.features(np.column_stack((a, reward, np.ones(len(a)))))
    cues[:, 1] = 1.
    trace = np.cumsum(a*state)/(np.arange(len(a))+3.)
    sign = np.r_[0., (trace*state*reward)[:-1]]
    return {k: np.column_stack((cues, sign, m[k])) for k in MODELS}


def profiles(common, x, y):
    # Split the deviation, not the shared model. All other parameters still adapt.
    dev = .5*(ts.r.ridge(x, y, common, 10.)-common)
    habit = np.zeros_like(dev)
    habit[[0, 1, 4]] = dev[[0, 1, 4]]
    return common+np.stack([np.zeros_like(dev), habit, dev-habit, dev])


def protected(prob, y):
    """Each block can spend only 1/B of the original total risk allowance."""
    if (prob.shape not in ((4, STEPS), (6, STEPS), (8, STEPS)) or y.shape != (STEPS,) or not np.isin(y, [-1, 1]).all()
            or not ((prob > 0) & (prob < 1)).all()):
        raise ValueError("invalid potential forecasts")
    p = prob.reshape(len(prob), B, BLOCK)
    base = p[:1]
    actual = y.reshape(1, B, BLOCK)
    balance = np.full((len(prob), B), LIMIT)
    gains = np.empty_like(p, dtype=float)
    for j in range(BLOCK):
        lower = np.exp(-.5*balance)
        b = base[..., j]
        q = np.clip(p[..., j], lower*b, 1.-lower*(1.-b))
        q[0] = b[0]
        gains[..., j] = ts.score(b, actual[..., j])-ts.score(q, actual[..., j])
        balance += gains[..., j]
        if balance.min() < -1e-10:
            raise ArithmeticError("block overdraft")
        balance = np.maximum(0., balance)
    return float(ts.score(prob[0], y).mean()), gains.mean(-1).T


def prior_models(train):
    d = [designs(row) for row in train]
    result = {}
    for k in MODELS:
        x = np.stack([item[k] for item in d])
        result[k] = ts.r.ridge(x, train[..., 0], np.zeros(x.shape[-1]), 3.)
    return result


def panel(priors, old, current, models=MODELS):
    if old.shape != current.shape or old.shape[1:] != (STEPS, 3):
        raise ValueError("misaligned panel")
    features = []
    outcomes = {k: [] for k in models}
    for history, stream in zip(old, current):
        features.append(information(history, stream))
        x0, x1 = designs(history), designs(stream)
        for k in models:
            p = profiles(priors[k], x0[k], history[:, 0])
            prob = ts.forecast(x1[k], stream[:, 0], p)
            outcomes[k].append(protected(prob, stream[:, 0]))
    return np.stack(features), {k: (np.array([r[0] for r in records]),
                                    np.stack([r[1] for r in records]))
                                for k, records in outcomes.items()}


def estimate(x, gains, calibrate, *, fee=FEE):
    """One regression per nondefault route. Hold people out to set slopes."""
    if (fee.shape not in ((4,), (8,)) or calibrate.dtype != np.bool_ or calibrate.shape != (len(x),) or
            not calibrate.any() or calibrate.all() or gains.shape != (*x.shape[:2], len(fee))):
        raise ValueError("disjoint participant subsets required")
    train = ~calibrate
    x_fit = x[train].reshape(-1, x.shape[-1])
    x_cal = x[calibrate].reshape(-1, x.shape[-1])
    out = []
    for j in range(1, len(fee)):
        y = gains[train, :, j].ravel()
        target = gains[calibrate, :, j].ravel()
        mean, sd = float(y.mean()), max(float(y.std()), 1.e-8)
        net = rv._train(x_fit, (y-mean)/sd, np.full(len(y), 1./len(y)))
        adjustment = {}
        for method, value in rv._values(x_cal, net).items():
            if method not in ("n128", "linear"):
                continue
            p = mean+sd*value
            d = p-p.mean()
            slope = float(np.clip((d @ (target-target.mean()))/(d @ d + 1e-10), 0., 1.))
            adjustment[method] = (float(target.mean()-slope*p.mean()), slope)
        out.append((net, mean, sd, adjustment))
    schedule = (gains.mean(0)-fee).argmax(-1)
    return out, schedule


def predict(x, fitted, method):
    scores = np.zeros((*x.shape[:-1], 1+len(fitted[0])))
    for j, (net, mean, sd, adjustment) in enumerate(fitted[0], 1):
        a, b = adjustment[method]
        scores[..., j] = a+b*(mean+sd*rv._values(x, net)[method])
    return scores


def pick(values, arms):
    return np.take_along_axis(values, arms[..., None], axis=-1)[..., 0]


def route(scores):
    # The screening charge has already been incurred, including on abstentions.
    return (scores-FEE).argmax(-1)


def report(gross, actions, meter):
    if actions.shape != gross.shape[:2] or not np.isin(actions, np.arange(4)).all():
        raise ValueError("invalid decisions")
    gains = pick(gross, actions)-FEE[actions]-meter
    y = gains.mean(1)
    return y, dict(net=float(y.mean()), improved=int((y > 0).sum()),
                   tail=float(np.sort(y)[:len(y)//4].mean()), worst=float(y.min()),
                   counts=np.bincount(actions.ravel(), minlength=4).tolist(),
                   per_block=gains.mean(0).tolist())


def contrast(d, family=4):
    if d.ndim != 1 or len(d) < 2 or not np.isfinite(d).all():
        raise ValueError("paired participant contrasts required")
    half = float(student.ppf(1-.025/family, len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
    return [float(d.mean()), float(d.mean()-half), float(d.mean()+half)]


def billing(gross, actions):
    """Reprice fixed block decisions without optimizing them on test outcomes."""
    score = pick(gross, actions)
    raw = (score-gross[..., 3]).mean(1)
    saved = (FEE[3]-FEE[actions]).mean(1)-METER
    flat = raw+FEE[3]*(actions == 0).mean(1)-METER
    return dict(mean_fee=float(FEE[actions].mean()+METER),
                gross_vs_both=contrast(raw), saving_vs_both=contrast(saved),
                flat_vs_both=contrast(flat),
                break_even_screen=float((raw+saved).mean()+METER))


def compare(x, labels, fits):
    result, totals = {}, {}
    for k, (common, gross) in labels.items():
        blind = np.broadcast_to(fits[k][1], gross.shape[:2])
        policies = {"both": (np.full_like(blind, 3), 0.), "time": (blind, 0.)}
        for name in ("n128", "linear"):
            predicted = predict(x, fits[k], name)
            policies[name] = (route(predicted), METER)
        vals, lines = {}, {}
        for name, (action, charge) in policies.items():
            vals[name], lines[name] = report(gross, action, charge)
            lines[name]["absolute"] = float((common-vals[name]).mean())
        pred = predict(x, fits[k], "n128")
        arm = route(pred)
        # Reassign the same mix of decisions to random owners in each block.
        counts = np.eye(4)[arm].mean(0)
        shuffled = (gross*counts[None]).sum(-1).mean(1)-(counts*FEE).sum(-1).mean()-METER
        lines["billing"] = billing(gross, arm)
        lines["scheduled_arms"] = fits[k][1].tolist()
        lines["shared_loss"] = float(common.mean())
        lines["vs_time"] = contrast(vals["n128"]-vals["time"])
        lines["vs_both"] = contrast(vals["n128"]-vals["both"])
        lines["vs_linear"] = contrast(vals["n128"]-vals["linear"])
        lines["vs_shuffled"] = contrast(vals["n128"]-shuffled)
        lines["vs_shared"] = contrast(vals["n128"])
        lines["expected"] = float((pick(pred, arm)-FEE[arm]-METER).mean())
        lines["slopes"] = [row[-1]["n128"][1] for row in fits[k][0]]
        totals[k] = common-vals["n128"]
        result[k] = lines
    result["linked_vs"] = {k: contrast(y-totals["linked"]) for k, y in totals.items() if k != "linked"}
    return result


def synthetic(n=40, seed=282815):
    """Matched exogenous draws. Perturbation starts only after choice 50."""
    rng = np.random.default_rng(seed)
    bias = rng.choice([-1., 1.], n)*rng.uniform(.3, 1., n)
    habit = rng.uniform(.4, 1.3, n)
    align = rng.choice([-1., 1.], n)
    old, new = rng.random((2, STEPS, 3, n))

    def draw(u, kind):
        data = np.empty((n, STEPS, 3))
        prev = trace = np.zeros(n)
        for t, (coin, step, win) in enumerate(u):
            switch = -1. if kind == "habit" and t >= 50 else 1.
            mapping = -align if kind == "map" and 50 <= t < 100 else align
            logit = switch*(bias+habit*prev)+1.5*mapping*trace
            p = .5 if kind == "noise" and 50 <= t < 55 else expit(logit)
            a = np.where(coin < p, 1., -1.)
            state = a*mapping*np.where(step < .8, 1., -1.)
            reward = np.where(win < .5+.28*state*(-1)**(t//30), 1., -1.)
            trace = .8*trace+.2*state*reward
            prev = a
            data[:, t] = np.stack((a, state, reward), axis=1)
        return data

    return draw(old, "same"), {k: draw(new, k) for k in ("same", "habit", "map", "noise")}


def stress(priors, fitted):
    history, streams = synthetic()
    out = {}
    for scenario, stream in streams.items():
        x, labels = panel(priors, history, stream, ("linked",))
        gross = labels["linked"][1]
        score = predict(x, fitted, "n128")
        action = route(score)
        if scenario == "same":
            ref = score.copy()
            ref_gain = gross.copy()
        if not np.allclose(score[:, :3], ref[:, :3], atol=1.e-12, rtol=0.):
            raise ArithmeticError("value changed before any new evidence")
        _, row = report(gross, action, METER)
        row["predicted_delta"] = (score-ref).mean(0)[3:, 1:].tolist()
        row["observed_delta"] = (gross-ref_gain).mean(0)[3:, 1:].tolist()
        row["versus_both"] = row["net"]-float((gross[:, :, 3]-FEE[3]).mean())
        out[scenario] = row
    return out


def conflict(old, now):
    """Diagnostic conflict flags. Two past blocks only. No reference to causes."""
    result = np.zeros((len(old), B), dtype=int)
    level = 3.*np.sqrt(1./STEPS+1./(2*BLOCK))
    for i, (a, b) in enumerate(zip(old, now)):
        ref = moments(a)
        for j in range(2, B):
            delta = np.abs(moments(b[(j-2)*BLOCK:j*BLOCK])-ref)
            result[i, j] = int(max(delta[:2]) > level)+2*int(delta[3] > level)
    return result


def suspend(pred, flags, *, whole=False):
    """Disallow only conflicting components, then re-price the remaining arms."""
    if flags.shape != pred.shape[:-1] or not np.isin(flags, range(4)).all():
        raise ValueError("invalid conflict bits")
    blocked = np.where(flags > 0, 3, 0) if whole else flags
    feasible = (blocked[..., None] & np.arange(4)) == 0
    return np.where(feasible, pred-FEE, -np.inf).argmax(-1)


def challenge(priors, fitted):
    """Additional paired test. Seed and cases differ from the initial probe."""
    old, streams = synthetic(64, 282816)
    records = {}
    for name, stream in streams.items():
        x, labels = panel(priors, old, stream, ("linked",))
        g = labels["linked"][1]
        p = predict(x, fitted, "n128")
        flags = conflict(old, stream)
        actions = {"plain": route(p), "specific": suspend(p, flags),
                   "whole": suspend(p, flags, whole=True)}
        if name == "same":
            prefix = actions["specific"][:, :3].copy()
        if not np.array_equal(prefix, actions["specific"][:, :3]):
            raise ArithmeticError("lookahead")
        stats = {}
        for method, a in actions.items():
            y, d = report(g, a, METER)
            stats[method] = (y, d)
        y, d = stats["specific"]
        records[name] = dict(net={k: v[1]["net"] for k, v in stats.items()},
                             tail={k: v[1]["tail"] for k, v in stats.items()},
                             vs_plain=contrast(y-stats["plain"][0], 8),
                             vs_whole=contrast(y-stats["whole"][0], 8),
                             flags=np.bincount(flags.ravel(), minlength=4).tolist(),
                             full_stop=d["counts"][0],
                             returns=int(((actions["specific"][:, 1:] != 0) &
                                         (actions["specific"][:, :-1] == 0)).sum()),
                             changed=int((actions["specific"] != actions["plain"]).sum()))
    return records


def study(raw, *, probe=False, check=False):
    train, old, current, calibration = development(raw)
    priors = prior_models(train)
    x, dev = panel(priors, old, current)
    fits = {k: estimate(x, g, calibration) for k, (_, g) in dev.items()}
    test_old, test_current = slow(raw)
    z, labels = panel(priors, test_old, test_current)
    out = dict(fit=int((~calibration).sum()), calibration=int(calibration.sum()),
               held=len(z), trials=len(z)*STEPS, decisions=len(z)*B,
               human=compare(z, labels, fits))
    if check:
        out["challenge"] = challenge(priors, fits["linked"])
    if probe:
        out["synthetic"] = stress(priors, fits["linked"])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive")
    p.add_argument("--stress", action="store_true", help="paired artificial changes, separate from human scores")
    p.add_argument("--challenge", action="store_true", help="compare selective and wholesale suspension")
    args = p.parse_args()
    print(json.dumps(study(Path(args.archive).read_bytes(), probe=args.stress, check=args.challenge),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
