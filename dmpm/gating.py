"""Estimate whether to keep reading, then mix memory strengths before each choice."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from . import access as a, incremental as v

T, W, FOLDS, FAMILY = 150, 25, 4, 40
ALPHA = .20
PRIMARY = ("gate", "guard")
CONTROL = ("public", "always", "stop50", "fixed", "network")
NAMES = ("public", "always", "personal", "strong", "weak")
SEEDS = (3201, 3202)
STEPS = 48


def protect(p, y):
    """Recover the actual row forecasts of the historical block safety contract."""
    if p.shape != (T, 4) or y.shape != (T,) or not np.isin(y, (0, 1)).all():
        raise ValueError("need four channels and 150 binary labels")
    if not ((p > 0) & (p < 1)).all():
        raise ValueError("probabilities must be strictly interior")
    public, full = p[:, 0].reshape(-1, W), p[:, 1].reshape(-1, W)
    actual = y.reshape(-1, W)
    safe = np.empty_like(public, dtype=float)
    balance = np.full(len(public), v.b.LIMIT)
    for j in range(W):
        ratio = np.exp(-.5*balance)
        b = public[:, j]
        q = np.clip(full[:, j], ratio*b, 1.-ratio*(1.-b))
        safe[:, j] = q
        balance += np.where(actual[:, j], np.log(q/b), np.log((1.-q)/(1.-b)))
        if balance.min() < -1.e-10:
            raise ArithmeticError("historical safety budget exceeded")
        balance = np.maximum(balance, 0.)
    return np.column_stack((public.ravel(), safe.ravel(), p[:, 1:]))


def prefix(x):
    return np.concatenate((np.zeros_like(x[:, :1]), np.cumsum(x[:, :-1], axis=1)), axis=1)


def condition_frame(old, now, common):
    """Use the same four observable cells as access.frame."""
    if old.shape != (T, 3) or now.shape != (T, 3) or np.shape(common) != (4,):
        raise ValueError("unaligned condition records")
    n, w = a.counts(old)
    profile = (w+8*common)/(n+8)
    cell = a.cell(now)
    y = now[:, 2].copy()
    active = np.eye(4)[cell]
    def history(z):
        return prefix(z[None])[0, np.arange(T), cell]
    seen = history(active)
    wins = history(active*y[:, None])
    raw = np.column_stack([(wins+k*prior[cell])/(seen+k)
                           for k, prior in ((12, common), (12, profile),
                                            (24, profile), (6, profile))])
    return protect(raw, y), y, cell


def action_frames(priors, old, now, models):
    """No current action, state or reward is provided to the mixer."""
    if old.shape != (T, 3) or now.shape != (T, 3):
        raise ValueError("unaligned action records")
    h, x = v.l.designs(old, models), v.l.designs(now, models)
    y = (now[:, 0]+1.)/2
    k = 2*(now[:, 2] > 0).astype(int)+(now[:, 0]*now[:, 1] > 0)
    context = np.r_[0, k[:-1]]
    for name in models:
        center = priors[name]
        delta = v.b.profiles(center, h[name], old[:, 0])[3]-center
        grid = center+np.array([0., 1., 2., .5])[:, None]*delta
        p = v.ts.forecast(x[name], now[:, 0], grid).T
        yield name, (protect(p, y), y, context)


def panel(frames):
    p, y, c = (np.stack(q) for q in zip(*frames))
    if (p.shape != (len(y), T, 5) or y.shape != c.shape or y.shape[1:] != (T,)
            or not np.isin(c, (0, 1, 2, 3)).all() or not np.isin(y, (0, 1)).all()
            or not ((p > 0) & (p < 1)).all()):
        raise ValueError("invalid memory panel")
    return p, y, c


def evidence(data):
    """Archive candidates are available on a paid path. Strict prefix features."""
    p, y, c = data
    prob = np.where(y[..., None] > 0, p, 1.-p)
    score = np.log(prob[:, :, 1:]/prob[:, :, :1])
    total = prefix(score)
    recent = total.copy()
    recent[:, W:] -= total[:, :-W]
    one_hot = np.eye(4)[c]
    local = (prefix(score[:, :, None, :]*one_hot[..., None])*one_hot[..., None]).sum(2)
    count = (prefix(one_hot)*one_hot).sum(2, keepdims=True)
    age = np.broadcast_to(np.arange(T)[None, :, None]/T, count.shape)
    x = np.concatenate((one_hot, age, np.log1p(count), np.abs(p-.5),
                        np.abs(p[:, :, 1:]-p[:, :, :1]), total, recent, local), axis=2)
    # The paid probe ends at row W. No result from the continuation enters this gate.
    probe = np.column_stack((np.abs(p[:, :W, 0]-.5).mean(1), total[:, W],
                             score[:, :W].std(1), x[:, :W, 11:15].mean(1)))
    return x[:, W:], prob[:, W:], probe


def mixer(x, prob, z, *, constant=False):
    """Supervised forecast mixture with gradients of the realized log score."""
    if (x.shape[:2] != prob.shape[:2] or prob.shape[-1] not in (5, 7)
            or x.shape[2] != z.shape[2] or not np.isfinite(x).all()
            or not np.isfinite(z).all() or not ((prob > 0) & (prob < 1)).all()):
        raise ValueError("misaligned mixer sample")
    x = x.reshape(-1, x.shape[-1])
    channels = prob.shape[-1]
    y = prob.reshape(-1, channels)
    center, scale = x.mean(0), np.maximum(x.std(0), 1.e-7)
    def norm(q):
        if constant:
            return np.zeros(q.shape[:-1]+(1,))
        return np.clip((q-center)/scale, -3., 3.)
    x, z = norm(x), norm(z)
    result = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        params = [rng.normal(0., 1./np.sqrt(x.shape[-1]), (x.shape[-1], 8)),
                  np.zeros(8), rng.normal(0., .05, (8, channels)), np.zeros(channels)]
        m, u = [[np.zeros_like(w) for w in params] for _ in range(2)]
        for t in range(1, STEPS+1):
            w, b, r, d = params
            h = np.tanh(x @ w+b)
            mix = softmax(h @ r+d, axis=1)
            # Partial negative log likelihood wrt logits, never a winning-expert label.
            e = mix*(1.-y/np.sum(mix*y, axis=1, keepdims=True))/len(y)
            back = (e @ r.T)*(1.-h*h)
            grad = (x.T @ back+.00015*w, back.sum(0), h.T @ e+.00035*r, e.sum(0))
            for j, g in enumerate(grad):
                m[j] = .9*m[j]+.1*g
                u[j] = .999*u[j]+.001*g*g
                params[j] -= .02*(m[j]/(1.-.9**t))/(np.sqrt(u[j]/(1.-.999**t))+1.e-8)
        result.append(softmax(np.tanh(z @ w+b) @ r+d, axis=2))
    return np.mean(result, axis=0)


def mixture(outcome_prob, prior):
    """Probability assigned to the observed response, with pre-response weights."""
    prior = np.asarray(prior, float)
    if (outcome_prob.ndim != 3 or prior.shape != (outcome_prob.shape[2],)
            or not (prior > 0).all() or abs(prior.sum()-1.) > 1.e-12
            or not ((outcome_prob > 0) & (outcome_prob < 1)).all()):
        raise ValueError("invalid sequence or prior")
    w = softmax(np.log(prior)+prefix(np.log(outcome_prob)), axis=2)
    return np.sum(w*outcome_prob, axis=2), w


def fixed_menu(data):
    """Choose a duration and strength on development people only."""
    p, y, _ = data
    loss = -np.log(np.where(y[..., None], p, 1.-p))
    menu = {(0, 0): loss[:, :, 0].mean(1)}
    for j in range(1, 5):
        for end in range(W, T+1, W):
            menu[j, end] = (loss[:, :end, j].sum(1)+end*a.READ+
                            loss[:, end:, 0].sum(1))/T
    return menu


def fitted(train, test):
    x, old, probe = evidence(train)
    z, pay, visible = evidence(test)
    if len(x) < FOLDS:
        raise ValueError("not enough development people")
    # Each development person is held out from the network that labels their gate.
    labels = np.empty(len(x))
    for j in range(FOLDS):
        take = np.arange(len(x)) % FOLDS == j
        mix = mixer(x[~take], old[~take], x[take])
        value = np.sum(mix*old[take], axis=2)
        labels[take] = np.log(value/old[take, :, 0]).mean(1)-a.READ-a.CHECK
    estimates = [a.ridge(probe[:, :n], labels, visible[:, :n]) for n in (None, 1)]
    weights = mixer(x, old, z)
    static = mixer(x, old, z, constant=True)
    return pay, weights, static, estimates


def evaluate(train, test):
    pay, mix, const, (pred, conf) = fitted(train, test)
    p, y, c = test
    pilot = -np.log(np.where(y[:, :W], p[:, :W, 1], 1.-p[:, :W, 1])).sum(1)
    yes = np.sum(mix*pay, axis=2)
    guard, trust = mixture(np.stack((pay[:, :, 1], yes), axis=2), [1.-ALPHA, ALPHA])
    seq, _ = mixture(pay, np.full(5, .2))
    static = np.sum(const*pay, axis=2)
    dev = fixed_menu(train)
    choice = min(dev, key=lambda k: dev[k].mean())
    menu = fixed_menu(test)
    losses = dict(public=menu[0, 0], always=menu[1, T], stop50=menu[1, 2*W],
                  fixed=menu[choice], raw=menu[2, T])
    # Reprice the very same predictions, without reselecting a policy on test.
    components = {}
    for name, path, keep, bill in [
            ("network", yes, True, 0), ("guard", guard, True, 0),
            ("static", static, True, 0), ("sequence", seq, True, 0),
            ("gate", yes, pred > 0, 1), ("confidence", yes, conf > 0, 1)]:
        keep = np.broadcast_to(keep, (len(p),))
        scores = np.where(keep[:, None], path, pay[:, :, 0])
        pure = (pilot-np.log(scores).sum(1))/T
        read = a.READ*(W+(T-W)*keep)/T
        work = a.CHECK*(bill*W+(T-W)*keep)/T
        losses[name] = pure+read+work
        components[name] = dict(pure=float(pure.mean()), read=float(read.mean()),
                                work=float(work.mean()))
    bound = -np.log1p(-ALPHA)/T+a.CHECK*(1.-W/T)
    if np.any(losses["guard"]-losses["always"] > bound+1.e-12):
        raise ArithmeticError("pathwise protection failed")
    reality = np.log(yes/pay[:, :, 0]).mean(1)-a.READ-a.CHECK
    stop, resume = (pred <= 0) & (reality > 0), (pred > 0) & (reality < 0)
    def average(mask):
        return float(reality[mask].mean()) if mask.any() else None
    by_cell = []
    for j in range(4):
        where = c[:, W:] == j
        by_cell.append(dict(n=int(where.sum()),
                            weights=mix[where].mean(0).tolist() if where.any() else None))
    # Full-information diagnostics only. Never passed to the decision rule.
    info = dict(fixed=[NAMES[choice[0]], choice[1]], costs=components, bound=float(bound),
                continued=int((pred > 0).sum()), eligible=len(p), trial_weights=by_cell,
                confidence_reads=int((conf > 0).sum()), predicted=float(pred.mean()),
                realized=float(reality.mean()), read_value=average(pred > 0),
                skip_value=average(pred <= 0), false_stop=int(stop.sum()),
                false_read=int(resume.sum()), profitable=int((reality > 0).sum()),
                missed=float(reality[stop].sum()/len(p)*(1.-W/T)),
                wasted=float(-reality[resume].sum()/len(p)*(1.-W/T)),
                last_network_share=float(trust[:, -1, 1].mean()),
                weight_sd_within=mix.std(1).mean(0).tolist())
    return losses, info


def contrast(delta, visits, *, family=FAMILY):
    if visits <= 0 or delta.ndim != 1 or len(delta) % visits:
        raise ValueError("unpaired visits")
    people = delta.reshape(-1, visits).mean(1)
    return dict(interval=v.b.contrast(people, family), people=len(people),
                wins=int((people > 1.e-12).sum()), losses=int((people < -1.e-12).sum()),
                tail=v.tail(people), worst=float(people.min()),
                visits=delta.reshape(-1, visits).mean(0).tolist())


def report(models, visits):
    target = "linked" if "linked" in models else "condition"
    anchor, extra = models[target]
    costs = extra["costs"]
    checks, diagnostic = {}, {}
    for plan in PRIMARY:
        for name in CONTROL:
            checks[plan+"_"+name] = contrast(anchor[name]-anchor[plan], visits)
        for name in ("static", "sequence", "confidence", "raw"):
            diagnostic[plan+"_"+name] = contrast(anchor[name]-anchor[plan], visits)
        for model, (other, _) in models.items():
            if model != target:
                for rule in ("fixed", plan):
                    checks[plan+"_"+model+"_"+rule] = contrast(other[rule]-anchor[plan], visits)
    return dict(comparisons=checks, diagnostic=diagnostic, decision=extra,
                losses={m: {k: float(z.mean()) for k, z in score.items()}
                        for m, (score, _) in models.items()},
                chosen={m: info["fixed"] for m, (_, info) in models.items()},
                vs_always_at_zero_and_double_check={
                    plan: [float((anchor["always"]-anchor[plan]).mean()+s*costs[plan]["work"])
                           for s in (1., -1.)] for plan in PRIMARY})


def action_samples(archive):
    _, early = v.cohorts(archive)
    shared = np.stack([h for h, _ in early["ny"]])
    dev = [(h, x[:T]) for h, x in early["lisbon"]]
    _, people, _ = v.ts.load_changing(archive)
    test = [(person[j, -T:], person[j+1, :T]) for person in people for j in range(2)]
    if (len(shared), len(dev), len(test)) != (27, 40, 84):
        raise ValueError("unexpected groups")
    priors = v.l.common_coefficients(shared)
    return dev, test, priors


def actions(archive):
    dev, test, priors = action_samples(archive)
    def build(pairs):
        rows = {k: [] for k in v.MODELS}
        for old, now in pairs:
            for k, entry in action_frames(priors, old, now, v.MODELS):
                rows[k].append(entry)
        return {k: panel(f) for k, f in rows.items()}
    train, target = build(dev), build(test)
    return report({k: evaluate(train[k], target[k]) for k in v.MODELS}, 2)


def external(archive, mat, *, lag=False):
    common, old = a.development(archive)
    people = a.external(a.table(mat), lag=lag)
    def build(pairs):
        return panel([condition_frame(h, x, common) for h, x in pairs])
    return report({"condition": evaluate(build(old), build(people))}, 4)


def study(archive, mat):
    out = dict(external=external(archive, mat), actions=actions(archive))
    if sum(len(r["comparisons"]) for r in out.values()) != FAMILY:
        raise ArithmeticError("incomplete primary family")
    out["lag"] = external(archive, mat, lag=True)
    return out



# Separate exploratory family. In this experiment strength, not access, varies.
STRENGTHS = (0., .5, 1., 2., 3., 4., 6.)
STRESS_FAMILY = 50


def expanded_inputs(p, y, c, *, contextual=True):
    if (p.shape != (len(y), T, len(STRENGTHS)) or c.shape != y.shape
            or not ((p > 0) & (p < 1)).all() or not np.isin(c, np.arange(5)).all()
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("bad expanded panel")
    prob = np.where(y[..., None], p, 1.-p)
    score = np.log(prob[:, :, 1:]/prob[:, :, :1])
    total = prefix(score)
    recent = total.copy()
    recent[:, W:] -= total[:, :-W]
    age = np.broadcast_to(np.arange(T)[None, :, None]/T, p[:, :, :1].shape)
    features = [age, np.abs(p-.5), np.abs(p[:, :, 1:]-p[:, :, :1]), total, recent]
    if contextual:
        one = np.eye(5)[c]
        local = (prefix(score[:, :, None, :]*one[..., None])*one[..., None]).sum(2)
        support = (prefix(one)*one).sum(2, keepdims=True)
        features.extend([one, local, np.log1p(support)])
    return np.concatenate(features, axis=2), prob


def widened(pairs, prior, name):
    """Calculate the original and expanded predictors on precisely the same rows."""
    wide, original = [], []
    grid = np.asarray(STRENGTHS)[:, None]
    for old, now in pairs:
        if name == "condition":
            base, y, cell = condition_frame(old, now, prior)
            n, wins = a.counts(old)
            personal = (wins+8*prior)/(n+8)
            seen = np.zeros(4)
            success = np.zeros(4)
            out = []
            for j, k in enumerate(cell):
                alpha = 12*grid[1:, 0]
                out.append(np.r_[base[j, 0], (success[k]+alpha*personal[k])/(seen[k]+alpha)])
                seen[k] += 1
                success[k] += y[j]
            p = np.stack(out)
        else:
            h = v.l.designs(old, (name,))[name]
            x = v.l.designs(now, (name,))[name]
            delta = v.b.profiles(prior, h, old[:, 0])[3]-prior
            p = v.ts.forecast(x, now[:, 0], prior+grid*delta).T
            y = (now[:, 0]+1.)/2
            base = protect(p[:, [0, 2, 3, 1]], y)
            cell = np.r_[4, 2*(now[:-1, 2] > 0).astype(int)+(now[:-1, 0]*now[:-1, 1] > 0)]
        original.append((base, y, np.where(cell == 4, 0, cell)))
        wide.append((p, y, cell))
    return tuple(np.stack(q) for q in zip(*wide)), tuple(np.stack(q) for q in zip(*original))


def expanded(dev, test, *, include_ablations):
    train, original_dev = dev
    target, original = test
    x, train_pay = expanded_inputs(*train)
    z, pay = expanded_inputs(*target)
    cost = a.READ*(np.arange(len(STRENGTHS)) > 0)
    choices = -np.log(train_pay).mean((0, 1))+cost
    j = int(np.argmin(choices))
    anchor = pay[:, :, j]
    scores = dict(anchor=-np.log(anchor).mean(1)+cost[j])
    detail = dict(strength=STRENGTHS[j], development=choices.tolist())
    mixed = mixer(x, train_pay, z)
    active = np.sum(mixed*pay, axis=2)
    pair = np.stack([anchor, active], axis=2)
    limit = -np.log1p(-ALPHA)/T+a.CHECK+a.READ-cost[j]
    guard, _ = mixture(pair, [1.-ALPHA, ALPHA])
    for k, p in (("network", active), ("guard", guard)):
        scores[k] = -np.log(p).mean(1)+a.READ+a.CHECK
    if np.any(scores["guard"]-scores["anchor"] > limit+1.e-12):
        raise ArithmeticError("expanded bound failed")
    if not include_ablations:
        return scores, detail
    for percent in (5, 10, 40):
        mass = percent/100
        alt, _ = mixture(pair, [1.-mass, mass])
        scores["mass"+str(percent)] = -np.log(alt).mean(1)+a.READ+a.CHECK
    old = fixed_menu(original_dev)
    opt = min(old, key=lambda k: old[k].mean())
    scores["fixed"] = fixed_menu(original)[opt]
    base, y, _ = original
    # Only the probe changes. Keep all original continuation predictions.
    old_x, old_pay, _ = evidence(original_dev)
    test_x, test_pay, _ = evidence(original)
    after = np.sum(mixer(old_x, old_pay, test_x)*test_pay, axis=2)
    start = np.where(y[:, :W], base[:, :W, opt[0]], 1.-base[:, :W, opt[0]])
    scores["replace_probe"] = (-(np.log(start).sum(1)+np.log(after).sum(1))/T+
                               ((opt[0] > 0)*a.READ*W+(a.READ+a.CHECK)*(T-W))/T)
    constant = np.sum(mixer(x, train_pay, z, constant=True)*pay, axis=2)
    coarse = mixer(expanded_inputs(*train, contextual=False)[0], train_pay,
                   expanded_inputs(*target, contextual=False)[0])
    seq, _ = mixture(pay, np.full(len(STRENGTHS), 1./len(STRENGTHS)))
    for k, p in (("static", constant), ("sequence", seq),
                 ("coarse", np.sum(coarse*pay, axis=2))):
        scores[k] = -np.log(p).mean(1)+a.READ+a.CHECK
    detail.update(bound=float(limit), weight=mixed.mean((0, 1)).tolist(),
                  old_fixed=[NAMES[opt[0]], opt[1]])
    return scores, detail


def stress_case(train, test, priors, visits):
    name = "linked" if "linked" in priors else "condition"
    rivals, settings, full = {}, {}, {}
    for k, prior in priors.items():
        loss, settings[k] = expanded(widened(train, prior, k), widened(test, prior, k),
                                     include_ablations=k == name)
        if k == name:
            own = loss
        else:
            rivals[k] = loss["anchor"]
            full[k] = loss
    baselines = {k: own[k] for k in ("fixed", "anchor", "static", "coarse", "sequence")}
    baselines.update(rivals)
    comparisons = {key+"_"+k: contrast(p-own[key], visits, family=STRESS_FAMILY)
                   for key in ("network", "guard") for k, p in baselines.items()}
    # Follow-up checks, outside the predeclared family of 50 tests.
    matched = {key+"_"+k: contrast(other[key]-own[key], visits, family=20)
               for key in ("network", "guard") for k, other in full.items()}
    sensitivity = {key: contrast(own["anchor"]-own[key], visits, family=12)
                   for key in ("mass5", "mass10", "guard", "mass40")}
    return dict(comparisons=comparisons, settings=settings, matched=matched, risk=sensitivity,
                losses={k: float(p.mean()) for k, p in {**own, **rivals}.items()})


def stress(archive, mat):
    common, old = a.development(archive)
    ext = stress_case(old, a.external(a.table(mat)), {"condition": common}, 4)
    train, test, prior = action_samples(archive)
    slow = list(zip(*v.b.slow(archive)))
    if len(slow) != 20:
        raise ValueError("unexpected slow task size")
    out = dict(external=ext, actions=stress_case(train, test, prior, 2),
               paced=stress_case(train, slow, prior, 1))
    if sum(len(d["comparisons"]) for d in out.values()) != STRESS_FAMILY:
        raise ArithmeticError("incomplete stress comparisons")
    return out


# An irreversible stop decision restores the distinction between mixing and reading.
STOP_FAMILY = 18


def paid_path(dev, target):
    """Every outcome here is on a continuously paid path, including the probe."""
    x, train = expanded_inputs(*dev)
    z, pay = expanded_inputs(*target)
    costs = a.READ*(np.arange(train.shape[2]) > 0)
    anchor = int((-np.log(train).mean((0, 1))+costs).argmin())
    mix = mixer(x, train, z)
    predicted = (mix*pay).sum(2)
    shared = pay[:, :, 0]
    protected, _ = mixture(np.stack((pay[:, :, anchor], predicted), axis=2), [1.-ALPHA, ALPHA])
    gain = np.log(protected/shared)-a.READ-a.CHECK
    return np.stack((gain, np.abs(protected-shared), np.abs(shared-.5)), axis=2)


def heldout_path(train):
    if len(train[0]) < 2*FOLDS:
        raise ValueError("insufficient development sample")
    result = np.empty((len(train[0]), T, 3))
    for j in range(FOLDS):
        mask = np.arange(len(result)) % FOLDS == j
        result[mask] = paid_path(tuple(x[~mask] for x in train), tuple(x[mask] for x in train))
    return result


def past_only(path):
    """Summary at the end of an already paid block."""
    if (path.ndim != 3 or path.shape[2] != 3 or not W <= path.shape[1] < T
            or path.shape[1] % W or not np.isfinite(path).all()):
        raise ValueError("need one to five complete blocks")
    out = []
    for seen in (path, path[:, -W:]):
        g = seen[:, :, 0]
        out.extend((g.mean(1), g.std(1), (g < 0).mean(1), seen[:, :, 1].mean(1),
                    seen[:, :, 2].mean(1)))
    return np.column_stack(out)


def stopping_times(history, target):
    """Estimate the value of staying on until the end using legal prefixes only."""
    if (history.shape[1:] != (T, 3) or target.shape[1:] != (T, 3)
            or len(history) < 2*FOLDS or not np.isfinite(history).all()):
        raise ValueError("invalid stopping paths")
    folds = np.arange(len(history)) % FOLDS
    ends = {k: np.full(len(target), T, int) for k in ("past", "value", "unanimous")}
    for end in range(W, T, W):
        x = past_only(history[:, :end])
        y = history[:, end:, 0].mean(1)
        for key, rows in ends.items():
            live = rows == T
            if not live.any():
                continue
            z = past_only(target[live, :end])
            if key == "past":
                value = z[:, 0]
            else:
                value = a.ridge(x, y, z)
                if key == "unanimous":
                    for fold in range(FOLDS):
                        keep = folds != fold
                        value = np.maximum(value, a.ridge(x[keep], y[keep], z))
            rows[np.flatnonzero(live)[value <= 0]] = end
    return ends


def stop_report(history, target, visits):
    ends = stopping_times(history, target)
    g = target[:, :, 0]
    if not np.isfinite(g).all():
        raise ValueError("missing evaluation outcomes")
    answer = {}
    for key, end in ends.items():
        kept = np.arange(T)[None, :] < end[:, None]
        check = np.minimum(end, T-W)*a.CHECK/T
        saved = np.where(kept, 0., -g).mean(1)
        delta = saved-check
        fifty = (np.where(kept, g, 0.).sum(1)-g[:, :2*W].sum(1))/T-check
        answer[key] = dict(
            duration=np.bincount(end//W, minlength=7)[1:].tolist(),
            stopped=int((end < T).sum()), total=len(end),
            skipped_blocks=int(((T-end)//W).sum()),
            avoided=float(np.maximum(saved, 0).mean()),
            missed=float(np.maximum(-saved, 0).mean()),
            charge=float(check.mean()), errors=int((saved < -1.e-12).sum()),
            always=contrast(delta, visits, family=STOP_FAMILY),
            fifty=contrast(fifty, visits, family=STOP_FAMILY))
    return answer


def stopping(archive, mat):
    common, old = a.development(archive)
    human = a.external(a.table(mat))
    ref = widened(old, common, "condition")[0]
    target = widened(human, common, "condition")[0]
    ext = stop_report(heldout_path(ref), paid_path(ref, target), 4)
    train, test, priors = action_samples(archive)
    def inputs(pairs):
        return widened(pairs, priors["linked"], "linked")[0]
    dev = inputs(train)
    history = heldout_path(dev)
    slow = list(zip(*v.b.slow(archive)))
    return dict(external=ext, actions=stop_report(history, paid_path(dev, inputs(test)), 2),
                paced=stop_report(history, paid_path(dev, inputs(slow)), 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stress", action="store_true")
    mode.add_argument("--stopping", action="store_true")
    args = parser.parse_args()
    run = stopping if args.stopping else (stress if args.stress else study)
    print(json.dumps(run(args.archive.read_bytes(), args.table.read_bytes()),
                     sort_keys=True, allow_nan=False))
