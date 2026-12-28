"""Estimate the cost of a missed read and a harmful read separately.

A full-information replay on fixed choices, not an intervention on participants.
Only the first block's paired gain is an input, and both forecasts are paid for
and available then. Subsequent action decisions use no shadow profile scores.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.special import expit

from . import block_value as b, layers as l, twostep as ts

READ, RESUME, CHECK = .001, .00025, .00010
W, N = b.BLOCK, b.STEPS
MODELS = l.MODELS
FAMILY = 10


def cohorts(raw):
    """Keep all 300 target trials in chronological order for the fixed task."""
    _, changing, _, slow = l.early(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files = ts.verified_members(z, ts.ENTRY, ts.CONTENT)
        arms = []
        for group, n in zip(ts.GROUPS, ts.COUNTS):
            ids = sorted({p for k, p, _ in files if k == group}, key=int)
            if len(ids) != n:
                raise ValueError("unexpected fixed-task sample")
            arm = []
            for p in ids:
                history = ts.decode(z.read(files[group, p, "1"]))[-N:]
                data = z.read(files[group, p, "2"])
                size = data.count(b" :trial-")
                if size not in (300, 310):
                    raise ValueError("unexpected second session")
                arm.append((history, ts.decode(data, size)[:300]))
            arms.append(arm)
    return changing[:, 0], {"lisbon": arms[1]+arms[2], "ny": arms[0],
                            "slow": list(zip(slow[:, 0], slow[:, 1]))}


def signals(history, current):
    """Compact past summaries. No participant identifier or access to future choices."""
    if history.shape != (N, 3) or current.shape not in ((N, 3), (2*N, 3)):
        raise ValueError("unexpected observation window")
    old = b.moments(history)
    reliability = np.abs(b.moments(history[:75])-b.moments(history[75:]))
    rows = []
    for t in range(W, len(current), W):
        actual = b.moments(current[:t])
        recent = b.moments(current[t-W:t])
        drift = abs(actual-old)
        same = (recent-old)*(actual-old)
        age = W/t
        rows.append(np.r_[age, np.log1p(t/W), abs(old), reliability, drift, same,
                          old*actual, abs(recent-actual)])
    return np.stack(rows)


def replay(prior, pairs, models=MODELS):
    """All learning is chronological. The archive changes a prior, not the events."""
    vocab = {k: [] for k in models}
    info = []
    for history, now in pairs:
        info.append(signals(history, now))
        source, target = l.designs(history, models), l.designs(now, models)
        for k in models:
            profiles = b.profiles(prior[k], source[k], history[:, 0])
            p = ts.forecast(target[k], now[:, 0], profiles)
            loss = ts.score(p[0], now[:, 0]).reshape(-1, W).mean(1)
            # Process the risk budgets in groups of six. No forecast reset.
            gross = np.concatenate([b.protected(p[:, j:j+N], now[j:j+N, 0])[1][:, 3]
                                    for j in range(0, len(now), N)])
            vocab[k].append((loss, gross))
    return np.stack(info), {k: np.stack(v).transpose(1, 0, 2) for k, v in vocab.items()}


def inputs(info, first):
    if first.shape != (len(info),):
        raise ValueError("one paid probe per person")
    probe = np.broadcast_to(first[:, None], info.shape[:2])
    return np.concatenate((info, probe[..., None]), axis=-1)


def targets(gross, restart=RESUME):
    """For prior OFF then ON, return missed upside and realized downside."""
    d = gross[..., None]-READ-np.array([restart, 0.])
    return np.stack((np.maximum(d, 0.), np.maximum(-d, 0.)), axis=-1)


def fit(info, gross, *, probe=None, restart=RESUME):
    """Fit two costs for each previous access state with shared hidden units.

    The hidden representation and training inputs are shared across both states.
    All four nonnegative outputs have a common scale. No held-out calibration.
    """
    if info.shape[:2] != gross[:, 1:].shape or not np.isfinite(gross).all():
        raise ValueError("unaligned examples")
    x = inputs(info, gross[:, 0] if probe is None else probe).reshape(-1, info.shape[-1]+1)
    y = targets(gross[:, 1:], restart).reshape(-1, 4)
    mu, sd = x.mean(0), np.maximum(x.std(0), 1.e-7)
    x = np.clip((x-mu)/sd, -3., 3.)
    scale = max(1.e-6, np.sqrt((y*y).mean()))
    target = y/scale
    models = []
    for seed in (2901, 2902, 2903, 2904):
        rng = np.random.default_rng(seed)
        w = [rng.normal(0., 1./np.sqrt(x.shape[1]), (x.shape[1], 8)), np.zeros(8),
             rng.normal(0., .1, (8, 4)), np.log(np.expm1(target.mean(0)+1.e-4))]
        m, v = [[np.zeros_like(a) for a in w] for _ in range(2)]
        for step in range(1, 81):
            h = np.tanh(x @ w[0]+w[1])
            z = h @ w[2]+w[3]
            residual = (np.logaddexp(0., z)-target)*expit(z)/len(x)
            back = (residual @ w[2].T)*(1.-h*h)
            grad = (x.T @ back+.01*w[0], back.sum(0),
                    h.T @ residual+.01*w[2], residual.sum(0))
            for j, g in enumerate(grad):
                m[j] = .9*m[j]+.1*g
                v[j] = .999*v[j]+.001*g*g
                w[j] -= .01*(m[j]/(1.-.9**step))/(np.sqrt(v[j]/(1.-.999**step))+1.e-8)
        models.append(w)
    # A direct signed linear forecast shares the same legal inputs.
    d = gross[:, 1:].ravel()-READ
    ridge = np.linalg.solve(x.T @ x+len(x)*.2*np.eye(x.shape[1]), x.T @ (d-d.mean()))
    return mu, sd, scale, models, (d.mean(), ridge)


def estimate(info, first, fitted):
    mu, sd, scale, nets, (intercept, coef) = fitted
    z = np.clip((inputs(info, first)-mu)/sd, -3., 3.)
    pred = np.mean([np.logaddexp(0., np.tanh(z @ u+v) @ w+bias)
                    for u, v, w, bias in nets], axis=0)
    return scale*pred.reshape(*z.shape[:2], 2, 2), z @ coef+intercept


def decide(scores, *, forbid_restart=False, loss_weight=1.):
    """Previous action is the only endogenous input. Ties go to OFF."""
    if (scores.ndim != 4 or scores.shape[-2:] != (2, 2)
            or not np.isfinite(scores).all() or np.any(scores < 0)):
        raise ValueError("expected finite, nonnegative costs")
    n, count = scores.shape[:2]
    take = np.ones((n, count+1), bool)
    for j in range(count):
        last = take[:, j]
        cost = scores[np.arange(n), j, last.astype(int)]
        take[:, j+1] = (cost[:, 0] > loss_weight*cost[:, 1]) & (last | (not forbid_restart))
    return take


def signed(value):
    d = value[..., None]-np.array([RESUME, 0.])
    return np.stack((np.maximum(d, 0.), np.maximum(-d, 0.)), axis=-1)


def payoff(g, a, metered=True, *, read=READ, resume=RESUME, check=CHECK):
    if a.shape != g.shape or a.dtype != np.bool_ or not np.isfinite(g).all():
        raise ValueError("need aligned gross outcomes and binary decisions")
    again = np.zeros_like(a)
    again[:, 1:] = ~a[:, :-1] & a[:, 1:]
    return a*(g-read)-again*resume-metered*check*(np.arange(a.shape[1]) > 0)


def mistakes(g, a, costs):
    """Decompose one-block regret against the same preceding access state."""
    prev, now = a[:, :-1], a[:, 1:]
    if not a[:, 0].all():
        raise ValueError("missing paid probe")
    def select(values):
        return np.take_along_axis(values, prev[..., None, None].astype(int), axis=2)[:, :, 0]
    actual, pred = select(targets(g[:, 1:])), select(costs)
    names = {(True, False): "suspend", (False, True): "restore",
             (True, True): "continue", (False, False): "remain_off"}
    out = {}
    for (last, on), name in names.items():
        mask = (prev == last) & (now == on)
        x, z = actual[..., int(on)][mask], pred[..., int(on)][mask]
        out[name] = dict(count=len(x), errors=int((x > 0).sum()),
                         cost=float(x.sum()/a.size), predicted=float(z.sum()/a.size))
    return out


def choose_cut(train):
    """Choose a single cutoff on development persons, including never and always."""
    total = np.r_[0., np.cumsum((train-READ).mean(0))]
    return int(total.argmax())


def policies(train, fit_result, x, probe):
    cost, linear = estimate(x, probe, fit_result)
    days = x.shape[1]+1
    pos = np.arange(days)
    def fixed(k):
        return np.broadcast_to(pos < k, (len(x), days))
    time = np.broadcast_to((train[:, 1:days]-READ).mean(0), linear.shape)
    return cost, {"dynamic": (decide(cost), True),
                  "lockout": (decide(cost, forbid_restart=True), True),
                  "cautious": (decide(cost, loss_weight=2.), True),
                  "linear": (decide(signed(linear)), True),
                  "clock": (decide(signed(time)), False),
                  "cut": (fixed(choose_cut(train[:, :days])), False),
                  "first50": (fixed(2), False), "always": (fixed(days), False),
                  "common": (fixed(0), False)}


def tail(x):
    return float(np.sort(x)[:int(np.ceil(len(x)/4))].mean())


def evaluate(development, sample, *, models=MODELS):
    train_x, train = development
    x, data = sample
    losses, by_model, fixed, selection = {}, {}, {}, {}
    for k in models:
        shared, g = data[k]
        fit_result = fit(train_x, train[k][1])
        costs, policies_k = policies(train[k][1], fit_result, x, g[:, 0])
        net = {key: payoff(g, a, m) for key, (a, m) in policies_k.items()}
        losses[k] = shared-net["dynamic"]
        cut = choose_cut(train[k][1][:, :g.shape[1]])
        fixed[k] = shared-net["cut"]
        dev_on = np.arange(g.shape[1]) < cut
        selection[k] = float((train[k][0][:, :g.shape[1]]
                              -dev_on*(train[k][1][:, :g.shape[1]]-READ)).mean())
        by_model[k] = dict(loss=float(losses[k].mean()), base=float(shared.mean()),
                           cut=int(cut*W), cut_loss=float(fixed[k].mean()))
        if k == "linked":
            linked, linked_p, estimated, gross = net, policies_k, costs, g
    if "linked" not in models:
        raise ValueError("missing reference architecture")
    avg = {k: v.mean(1) for k, v in linked.items()}
    d = avg["dynamic"]
    arms = {k: dict(net=float(gain.mean()), tail=tail(gain),
                    positive=int((gain > 0).sum()),
                    contrast=b.contrast(d-gain, FAMILY)) for k, gain in avg.items()}
    for k in models:
        by_model[k]["contrast"] = b.contrast((losses[k]-losses["linked"]).mean(1), FAMILY)
        by_model[k]["cut_contrast"] = b.contrast((fixed[k]-losses["linked"]).mean(1), FAMILY)
    winner = min(selection, key=selection.get)
    a = linked_p["dynamic"][0]
    delta = linked["dynamic"]-linked["first50"]
    diagnostics = {}
    for key, sl in (("first", slice(0, 6)), ("late", slice(6, None))):
        if delta[:, sl].size:
            diagnostics[key] = b.contrast(delta[:, sl].mean(1), FAMILY)
    extra = {}
    for label, prices in (("free", (0., 0., 0.)), ("no_meter", (READ, RESUME, 0.)),
                          ("double", (2*READ, 2*RESUME, 2*CHECK))):
        extra[label] = float((payoff(gross, a, read=prices[0], resume=prices[1], check=prices[2])
                              -payoff(gross, linked_p["first50"][0], False, read=prices[0],
                                      resume=prices[1], check=prices[2])).mean())
    return dict(fixed_winner=winner, n=len(x), trials=int(gross.size*W), models=by_model, policies=arms,
                moves=mistakes(gross, a, estimated), by_block=a.sum(0).tolist(),
                versus_first50=diagnostics, repriced=extra,
                versus_first50_wins=int((delta.mean(1) > 0).sum()),
                versus_first50_worst=float(delta.mean(1).min()))


def study(raw):
    shared, samples = cohorts(raw)
    priors = l.common_coefficients(shared)
    frames = {k: replay(priors, v) for k, v in samples.items()}
    return {k: evaluate(frames["lisbon" if k == "ny" else "ny"], v) for k, v in frames.items()}


# Stage two. Keep the per-choice price but make only one decision per 50 trials.
STEP = 2*W
PRICE = np.array([0., READ, READ])


def next_visit(raw):
    """S2 -> S3. No S3 choices set any weights or cutoffs."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        fixed = ts.verified_members(z, ts.ENTRY, ts.CONTENT)
        slow = ts.verified_members(z, b.PATTERN, b.SLOW)
        def read(keys, label, count, length):
            people = sorted({k[-2] for k in keys if k[:-2] == label}, key=int)
            if len(people) != count:
                raise ValueError("unexpected cohort")
            group = []
            for p in people:
                old = z.read(keys[label+(p, "2")])
                n = old.count(b" :trial-")
                if n not in ({150} if length == 150 else {300, 310}):
                    raise ValueError("history length")
                past = ts.decode(old, n)[:length][-N:]
                group.append((past, ts.decode(z.read(keys[label+(p, "3")]), length)))
            return group
        arms = [read(fixed, (k,), n, 300) for k, n in zip(ts.GROUPS, ts.COUNTS)]
        return {"ny": arms[0], "lisbon": arms[1]+arms[2], "slow": read(slow, (), 20, N)}


def dose_frame(priors, pairs, models=MODELS, *, pool=None):
    """Calculate paid archive effects at two strengths under equal information."""
    frames = {k: [] for k in models}
    past = []
    for old, current in pairs:
        past.append(signals(old, current)[1::2])
        h, x = l.designs(old, models), l.designs(current, models)
        y = current[:, 0]
        forecasts = {}
        for k in models:
            center = priors[k]
            full = ts.r.ridge(h[k], old[:, 0], center, 10.)
            forecasts[k] = ts.forecast(x[k], y, np.stack([center, (center+full)/2, full]))
        if pool is not None:
            forecasts.update(pool(np.stack(list(forecasts.values())), y))
        for k, p in forecasts.items():
            baseline = ts.score(p[0], y).reshape(-1, STEP).mean(1)
            z = np.concatenate([b.protected(np.vstack([p[:, j:j+N], p[0, j:j+N]]),
                                             y[j:j+N])[1][:, :3]
                                for j in range(0, len(y), N)])
            frames.setdefault(k, []).append((baseline, z.reshape(-1, 2, 3).mean(1)))
    return np.stack(past), {k: tuple(np.stack(r) for r in zip(*v)) for k, v in frames.items()}


def dose_gain(g, a, metered=True):
    if (a.shape != g.shape[:-1] or g.shape[-1] != 3 or not np.isin(a, [0, 1, 2]).all()
            or not np.issubdtype(a.dtype, np.integer)):
        raise ValueError("bad access plan")
    gross = b.pick(g, a)
    return payoff(gross, a > 0, metered, resume=RESUME/2, check=CHECK/2)


def fixed_plan(g):
    """Single strength and cutoff selected without seeing the evaluation people."""
    score = (g-PRICE).mean(0).cumsum(0)
    end, strength = np.unravel_index(score.argmax(), score.shape)
    return (end+1)*(strength > 0), int(strength)


def follow(scores, pilot, *, reopen=True):
    """Choose from estimated one-block returns conditional on the preceding action.

    An action must not see later summaries. Only the next *observed* decision
    incorporates the next completed block.
    """
    if (scores.ndim != 4 or scores.shape[2:] != (2, 2)
            or not np.isfinite(scores).all() or pilot not in (1, 2)):
        raise ValueError("invalid marginal values")
    n, count = scores.shape[:2]
    path = np.full((n, count+1), pilot, dtype=int)
    for j in range(count):
        was = (path[:, j] > 0).astype(int)
        val = scores[np.arange(n), j, was]
        chosen = np.column_stack((np.zeros(n), val)).argmax(-1)
        path[:, j+1] = chosen if reopen else chosen*was
    return path


def dose_plans(x, g, z, probe, pilot):
    """Access and intensity from the same paid probe, including the second head."""
    estimates = []
    for level in (1, 2):
        model = fit(x, g[..., level], probe=g[:, 0, pilot], restart=RESUME/2)
        costs, _ = estimate(z, probe, model)
        estimates.append(costs[..., 0]-costs[..., 1])
    net = np.stack(estimates, axis=-1)
    n, count = net.shape[:2]
    t = np.arange(count+1)
    stop, strength = fixed_plan(g[:, :count+1])
    avg = (g[:, 1:count+1, 1:]-READ).mean(0)
    clock = np.broadcast_to(avg[None, :, None, :]-np.array([RESUME/2, 0.])[None, :, None],
                            net.shape)
    def cutoff(j, d):
        return np.broadcast_to(d*(t < j), (n, count+1))
    return {"dynamic": (follow(net, pilot), True),
            "lockout": (follow(net, pilot, reopen=False), True),
            "clock": (follow(clock, pilot), False),
            "cut": (cutoff(stop, strength), False),
            "same50": (cutoff(1, pilot), False),
            "original50": (cutoff(1, 1), False),
            "always": (cutoff(count+1, pilot), False),
            "common": (cutoff(0, 0), False)}


def visit_report(train, test, models=MODELS):
    x, source = train
    z, target = test
    losses, fixed_losses, selection, out = {}, {}, {}, {}
    for k in models:
        pre, g = source[k]
        public, current = target[k]
        count = public.shape[1]
        pilot = 1+int(g[:, 0, 1:].mean(0).argmax())
        stop, strength = fixed_plan(g[:, :count])
        dev_path = np.broadcast_to(strength*(np.arange(count) < stop), (len(g), count))
        selection[k] = float((pre[:, :count]-dose_gain(g[:, :count], dev_path, False)).mean())
        plans = dose_plans(x, g, z, current[:, 0, pilot], pilot)
        net = {name: dose_gain(current, a, bill) for name, (a, bill) in plans.items()}
        losses[k] = (public-net["dynamic"]).mean(1)
        fixed_losses[k] = (public-net["cut"]).mean(1)
        out[k] = dict(loss=float(losses[k].mean()), fixed=float(fixed_losses[k].mean()),
                      pilot=pilot, strength=strength, stop=int(stop*STEP))
        if k == "linked":
            actions = plans["dynamic"][0]
            scores = {name: gains.mean(1) for name, gains in net.items()}
            read = actions > 0
            again = ~read[:, :-1] & read[:, 1:]
            drop = read[:, :-1] & ~read[:, 1:]
            realized = b.pick(current, actions)[:, 1:]-READ-RESUME/2*again
            alt = np.max(current[:, 1:, 1:]-READ, axis=2)
            usage = dict(counts=np.bincount(actions.ravel(), minlength=3).tolist(),
                         resumed=int(again.sum()), harmed=int((again & (realized < 0.)).sum()),
                         suspended=int(drop.sum()), missed=int((drop & (alt > 0.)).sum()))
    winner = min(selection, key=selection.get)
    dynamic = scores["dynamic"]
    for k in models:
        out[k]["delta"] = b.contrast(losses[k]-losses["linked"], FAMILY)
    policy = {k: dict(net=float(v.mean()), tail=tail(v), advantage=b.contrast(dynamic-v, FAMILY),
                      wins=int((dynamic > v).sum())) for k, v in scores.items()}
    return dict(n=len(z), usage=usage, models=out, policies=policy, fixed_winner=winner,
                vs_fixed=b.contrast(fixed_losses[winner]-losses["linked"], FAMILY))


def second(raw):
    shared, early = cohorts(raw)
    prior = l.common_coefficients(shared)
    training = {k: dose_frame(prior, early[k]) for k in ("ny", "lisbon")}
    return {k: visit_report(training["lisbon" if k == "ny" else "ny"], dose_frame(prior, pairs))
            for k, pairs in next_visit(raw).items()}


def exchange(g, a, strata, draws=9999):
    """Permute complete policies inside original strata. Preserve total bills.

    This is an association check conditional on observed choices, not a
    deployable allocation or inference about intervention effects on people.
    """
    n = len(a)
    if (a.shape != g.shape[:-1] or strata.shape != (n,) or
            not np.all(a[:, 0] == a[0, 0]) or not a[0, 0]):
        raise ValueError("need aligned plans with one common initial dose")
    # Rows are targets, columns are schedules. No history or forecast moves.
    matrix = np.column_stack([dose_gain(g, np.broadcast_to(plan, a.shape)).mean(1)
                              for plan in a])
    same = strata[:, None] == strata
    stat = ts.pairing(np.where(same, -matrix, np.nan), strata, draws=draws)
    own = matrix.diagonal()
    shuffled = (matrix*same).sum(1)/same.sum(1)
    first = np.zeros_like(a)
    first[:, 0] = a[:, 0]
    cost = -dose_gain(np.zeros_like(g), a).mean(1)
    np.testing.assert_allclose(cost.mean(), ((same @ cost)/same.sum(1)).mean(), atol=1e-12)
    half = dose_gain(g, first, False).mean(1)
    return dict(own=float(own.mean()), pooled=float(shuffled.mean()), cost=float(cost.mean()),
                placement=float((own-shuffled).mean()), extension=float((shuffled-half).mean()),
                total=float((own-half).mean()), wins=int((own > shuffled).sum()),
                pairs=int(same.sum()), hits=stat["hits"], p=stat["p"], adjusted=min(1., 3*stat["p"]))


def schedule_test(raw):
    train, early = cohorts(raw)
    prior = l.common_coefficients(train)
    dev = {k: dose_frame(prior, early[k], ("linked",)) for k in ("lisbon", "ny")}
    out = {}
    for k, pairs in next_visit(raw).items():
        x, source = dev["lisbon" if k == "ny" else "ny"]
        z, target = dose_frame(prior, pairs, ("linked",))
        g, current = source["linked"][1], target["linked"][1]
        pilot = 1+int(g[:, 0, 1:].mean(0).argmax())
        a = dose_plans(x, g, z, current[:, 0, pilot], pilot)["dynamic"][0]
        group = np.repeat([0, 1], [17, 23]) if k == "lisbon" else np.zeros(len(a))
        out[k] = exchange(current, a, group)
    return out


def histories(n, seed, *, train=False):
    """Synthetic habits and state rewards. The signed cue precedes each block.

    The environment changes the sign of an existing tendency; no forecast or
    model score enters the generator. State transitions and reward draws are
    independent of the cue's measurement error.
    """
    r = np.random.default_rng(seed)
    bias = r.choice([-1., 1.], n)*r.uniform(.3, 1.25, n)
    repeat = r.uniform(.35, 1.45, n)
    alignment = r.choice([-1., 1.], n)
    change = r.uniform(.15, .50, n) if train else r.uniform(.10, .60, n)
    still = np.ones((n, 6), bool)
    for j in range(1, 6):
        still[:, j] = still[:, j-1] ^ (r.random(n) < change)
    u = r.random((n, 5))
    def generate(state):
        last = trace = np.zeros(n)
        rows = []
        for t in range(state.shape[1]*STEP):
            sign = np.where(state[:, t//STEP], 1., -1.)
            p = expit(sign*(bias+repeat*last)+1.5*alignment*trace)
            a = np.where(r.random(n) < p, 1., -1.)
            s = a*alignment*np.where(r.random(n) < .8, 1., -1.)
            reward = np.where(r.random(n) < .5+.28*s*(-1)**(t//30), 1., -1.)
            rows.append(np.column_stack([a, s, reward]))
            trace = .8*trace+.2*s*reward
            last = a
        return np.stack(rows, axis=1)
    old, current = generate(np.ones((n, 3), bool)), generate(still)
    return list(zip(old, current)), np.where(still[:, 1:], 1., -1.), u

def add_cue(frame, state, noise, accuracy):
    x, outcomes = frame
    if state.shape != x.shape[:2] or noise.shape != state.shape or not 0. <= accuracy <= 1.:
        raise ValueError("unaligned context")
    cue = np.where(noise < accuracy, state, -state)
    return (np.concatenate((x, cue[..., None]), axis=-1), outcomes), cue


def cue_study():
    """Paired synthetic paths. Only cue reliability changes at evaluation."""
    source = histories(42, 29031, train=True)[0]
    prior = l.common_coefficients(np.stack([a for a, _ in source]))
    train, st, err = histories(128, 29032, train=True)
    sample, mode, coin = histories(96, 29033)
    dev = dose_frame(prior, train)
    data = dose_frame(prior, sample)
    fit_cue, _ = add_cue(dev, st, err, .85)
    record = {"no_cue": visit_report(dev, data)}
    source_g = dev[1]["linked"][1]
    pilot = 1+int(source_g[:, 0, 1:].mean(0).argmax())
    g = data[1]["linked"][1]
    for label, quality in (("matched", .85), ("uninformative", .5), ("reversed", .15)):
        evaluated, cue = add_cue(data, mode, coin, quality)
        r = visit_report(fit_cue, evaluated)
        a, _ = dose_plans(fit_cue[0], source_g, evaluated[0], g[:, 0, pilot], pilot)["dynamic"]
        # Strong simple control with the same cue and decision fee.
        rule = np.column_stack([np.full(len(cue), pilot), pilot*(cue > 0)])
        alt = dose_gain(g, rule).mean(1)
        r["cue_rule"] = float(alt.mean())
        r["vs_rule"] = b.contrast(dose_gain(g, a).mean(1)-alt, 3)
        record[label] = r
    return record


def recalibration(pred, g, a, *, all_actions=False):
    """Previous-visit calibration on other people only, with sparse-cell shrinkage.

    A multiplier is estimated for each chosen action conditional on prior use.
    A participant contributes nothing to the factors applied to that person.
    """
    if (pred.shape != (len(g), g.shape[1]-1, 2, 2) or g.shape != a.shape
            or not np.isfinite(pred).all() or (pred < 0.).any()
            or len(g) < 2 or not a[:, 0].all()):
        raise ValueError("need aligned participants and observed moments")
    prev, current = a[:, :-1], a[:, 1:]
    z = np.arange(2)
    selected = ((prev[..., None, None] == z[:, None]) &
                (current[..., None, None] == z[None, :]))
    if all_actions:
        selected = np.ones_like(selected)
    def leave_out(y):
        totals = (selected*y).sum(1)
        return np.stack([totals[np.arange(len(g)) != i].sum(0) for i in range(len(g))])
    ratio = (.025+leave_out(targets(g[:, 1:])))/(.025+leave_out(pred))
    return np.clip(ratio, 1/3, 3.)


def fourth_pairs(raw):
    """Fixed and slow groups for third-to-fourth visit replay."""
    _, old, new, _ = ts.load(raw)
    _, old_ny, new_ny, _ = ts.load(raw, reverse=True)
    old_slow, new_slow = b.slow(raw)
    return {"lisbon": list(zip(old[:, -N:], new)),
            "ny": list(zip(old_ny[:, -N:], new_ny)),
            "slow": list(zip(old_slow, new_slow))}


def cost_transfer(raw, *, all_actions=False):
    """Replay S2 error calibration into visits 3 and 4. No target outcomes in fit."""
    prior_rows, early = cohorts(raw)
    prior = l.common_coefficients(prior_rows)
    mechanisms = ("linked", "state_window")
    history = {k: replay(prior, pairs, mechanisms) for k, pairs in early.items()}
    fourth = fourth_pairs(raw)
    reports = {}
    for visit, groups in (("third", next_visit(raw)), ("fourth", fourth)):
        reports[visit] = {}
        for name, pairs in groups.items():
            x, development = history["lisbon" if name == "ny" else "ny"]
            z, first = history[name]
            w, evaluated = replay(prior, pairs, mechanisms)
            rows = {}
            for model in mechanisms:
                f = fit(x, development[model][1])
                past = first[model][1]
                pre, _ = estimate(z, past[:, 0], f)
                scale = recalibration(pre, past, decide(pre), all_actions=all_actions)
                _, g = evaluated[model]
                future, _ = estimate(w, g[:, 0], f)
                base = decide(future)
                calibrated = future*scale[:, None]
                a = decide(calibrated)
                net = payoff(g, a).mean(1)
                old_net = payoff(g, base).mean(1)
                stop = np.broadcast_to(np.arange(g.shape[1]) < 2, g.shape)
                truth = targets(g[:, 1:])
                def calibration_error(p):
                    # Four potentially available heads, not only those selected.
                    return float(np.abs((p-truth).mean((0, 1))).mean())
                rows[model] = dict(net=float(net.mean()), raw=float(old_net.mean()),
                                   scale=scale.mean(0).tolist(),
                                   calibration=[calibration_error(j) for j in (future, calibrated)],
                                   versus_raw=b.contrast(net-old_net, 12),
                                   versus50=b.contrast(net-payoff(g, stop, False).mean(1), 12),
                                   versus_all=b.contrast(net-(g-READ).mean(1), 12),
                                   net_tail=tail(net), original_tail=tail(old_net),
                                   changes=int((a != base).sum()), wins=int((net > old_net).sum()),
                                   active=[int(base.sum()), int(a.sum())])
            reports[visit][name] = rows
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path, nargs="?")
    option = ap.add_mutually_exclusive_group()
    option.add_argument("--cue-study", action="store_true", help="synthetic cue reliability test")
    option.add_argument("--all-actions", action="store_true", help="calibrate both potential actions offline")
    option.add_argument("--recalibrate", action="store_true", help="previous-visit cost calibration")
    option.add_argument("--exchange", action="store_true", help="swap entire read schedules")
    option.add_argument("--next-visit", action="store_true", help="test strength and timing at visit 3")
    args = ap.parse_args()
    if args.cue_study:
        result = cue_study()
    else:
        if args.archive is None:
            ap.error("an archive is required for the human studies")
        raw = args.archive.read_bytes()
        if args.recalibrate or args.all_actions:
            result = cost_transfer(raw, all_actions=args.all_actions)
        elif args.exchange:
            result = schedule_test(raw)
        else:
            result = second(raw) if args.next_visit else study(raw)
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
