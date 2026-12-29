"""Reversible archive use. Offline branches share outcomes, never unpaid evidence."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import gating as g
from .access import CHECK, READ, RESUME

W, T = g.W, g.T
B = T//W
N = 2**(B-1)  # plans 32..63 include the paid probe, decisions at nodes 1..31
FAMILY = 50
POLICIES = ("net", "sticky", "myopic")
TARGETS = POLICIES[:2]


@dataclass
class Tree:
    info: np.ndarray
    gain: np.ndarray
    public: np.ndarray


def observed(grid, node):
    """Inputs if buying at node. Unread past rows have zero archive score."""
    if not 0 <= node < N:
        raise ValueError("bad decision node")
    p, y, context = grid
    paid = np.repeat([b == "1" for b in bin(2*node+1)[2:]], W)
    n = len(paid)
    data = p.copy()
    visible = np.zeros(T, bool)
    visible[:n] = paid
    data[:, ~visible] = data[:, ~visible, :1]
    x, _ = g.expanded_inputs(data, y, context)
    return x[:, n-W:n]


def build(dev, grid):
    """Cache all possible assignments offline. Each node is a distinct prefix."""
    train, targets = g.expanded_inputs(*dev)
    p, y, cells = grid
    if p.shape[1:] != (T, 7) or not len(p) or train.shape[1] != T:
        raise ValueError("need complete tasks")
    _, pay = g.expanded_inputs(p, y, cells)
    cost = READ*(np.arange(7) != 0)
    anchor = int((-np.log(targets).mean((0, 1))+cost).argmin())
    query = np.concatenate([observed(grid, j) for j in range(N)], axis=1)
    weights = g.mixer(train, targets, query).reshape(len(p), N, W, 7)
    public = pay[:, :, 0]
    public_loss = -np.log(public)
    gain, odds, features = [], [], []
    income, disagreement = [], []
    prior = np.log(g.ALPHA/(1.-g.ALPHA))
    for node in range(N):
        block = node.bit_length()
        start = W*block
        rows = slice(start, start+W)
        if not node:
            before = np.full(len(p), prior)
        elif node % 2:
            before = odds[node//2][1]
        else:
            before = odds[node//2][0]
        base = pay[:, rows, anchor]
        mix = (pay[:, rows]*weights[:, node]).sum(2)
        step = np.log(mix/base)
        track = before[:, None]+np.cumsum(step, axis=1)
        logit = np.column_stack((before, track[:, :-1]))
        prob = base+expit(logit)*(mix-base)
        odds.append((before, track[:, -1]))
        charged = READ+CHECK+(RESUME if node and node % 2 == 0 else 0.)
        logdiff = np.log(prob/public[:, rows])
        gain.append(logdiff.mean(1)-charged)
        income.append(logdiff)
        disagreement.append(np.abs(prob-public[:, rows]))
        if node == 0:
            continue
        # Trace only paid predecessors. Public context and outcomes remain visible.
        bits = bin(node)[2:]
        past = [node >> (block-j) for j, bit in enumerate(bits) if bit == "1"]
        total = np.concatenate([income[j] for j in past], axis=1)
        last = income[past[-1]]
        window = slice(start-W, start)
        current = public_loss[:, window]
        frequency = np.eye(5)[cells[:, :start]].mean(1)
        change = np.eye(5)[cells[:, window]].mean(1)-frequency
        features.append(np.column_stack((
            np.full(len(p), node % 2), np.full(len(p), len(past)/block),
            np.full(len(p), len(bits)-len(bits.rstrip("0"))),
            expit(before), total.mean(1), total.std(1), (total > 0).mean(1),
            last.mean(1), disagreement[past[-1]].mean(1),
            current.mean(1), current.std(1), public_loss[:, :start].mean(1),
            np.abs(public[:, window]-.5).mean(1), np.abs(change).sum(1),
            frequency[:, :4], change[:, :4])))
    info = np.stack([np.zeros_like(features[0])]+features, axis=1)
    return Tree(info, np.stack(gain, axis=1), public_loss.mean(1))


def heldout(dev):
    """Re-select the anchor and learn the mixer without each development fold."""
    n = len(dev[0])
    if n < 2*g.FOLDS:
        raise ValueError("too few development people")
    folds = np.arange(n) % g.FOLDS
    result = None
    for fold in range(g.FOLDS):
        at = folds == fold
        f = build(tuple(v[~at] for v in dev), tuple(v[at] for v in dev))
        if result is None:
            result = Tree(np.empty((n,)+f.info.shape[1:]), np.empty((n, N)), np.empty(n))
        result.info[at], result.gain[at], result.public[at] = f.info, f.gain, f.public
    return result


def value_net(x, y, z):
    """Pairs of nonnegative conditional regret estimates, sharing eight units."""
    if (x.ndim != 2 or y.ndim != 2 or y.shape[1] not in (1, 3)
            or len(y) != len(x) or z.shape[-1] != x.shape[-1]
            or not all(np.isfinite(t).all() for t in (x, y, z))):
        raise ValueError("bad training features or values")
    center, sd = x.mean(0), x.std(0).clip(1.e-7)
    x, z = [np.clip((t-center)/sd, -3., 3.) for t in (x, z)]
    pairs = y.shape[1]
    target = np.stack((y.clip(min=0), (-y).clip(min=0)), axis=2).reshape(len(x), pairs*2)
    scale = np.sqrt((target**2).mean(0).reshape(pairs, 2).mean(1)).clip(1.e-7).repeat(2)
    target /= scale
    output = []
    for seed in (3301, 3302):
        rng = np.random.default_rng(seed)
        params = [rng.normal(0., 1./np.sqrt(x.shape[1]), (x.shape[1], 8)), np.zeros(8),
                  rng.normal(0., .05, (8, 2*pairs)), np.log(np.expm1(target.mean(0)+1.e-5))]
        m, s = [[np.zeros_like(w) for w in params] for _ in range(2)]
        for step in range(1, 49):
            w, b, r, d = params
            h = np.tanh(x@w+b)
            a = h@r+d
            error = (np.logaddexp(0., a)-target)*expit(a)/len(x)
            dx = (error@r.T)*(1.-h*h)
            grads = (x.T@dx+.02*w, dx.sum(0), h.T@error+.02*r, error.sum(0))
            for j, grad in enumerate(grads):
                m[j] = .9*m[j]+.1*grad
                s[j] = .999*s[j]+.001*grad**2
                params[j] -= .015*(m[j]/(1.-.9**step))/(np.sqrt(s[j]/(1.-.999**step))+1.e-8)
        output.append(scale*np.logaddexp(0., np.tanh(z@w+b)@r+d))
    return np.mean(output, axis=0).reshape(*z.shape[:-1], pairs, 2)


def decide(estimates, nodes):
    positive, negative = estimates[..., 0], estimates[..., 1]
    on = positive > negative
    p, n = positive[..., 1], negative[..., 1]
    on[..., 1] = np.where(nodes % 2, 2*p >= n, p > 2*n)
    return on


def learn(dev, info):
    """Back up future decisions on development paths. Test rewards are not inputs."""
    if (dev.info.shape[1] != N or dev.info.shape[:2] != dev.gain.shape
            or info.shape[1:] != dev.info.shape[1:] or len(dev.info) < 2*g.FOLDS):
        raise ValueError("invalid decision trees")
    result = np.zeros((len(info), N, 3, 2))
    future = np.zeros((len(dev.info), 2*N, 3))
    folds = np.arange(len(dev.info)) % g.FOLDS
    for level in range(B-1, 0, -1):
        nodes = np.arange(2**(level-1), 2**level)
        x = dev.info[:, nodes]
        off = future[:, nodes*2]
        on = future[:, nodes*2+1]+dev.gain[:, nodes, None]
        delta = on-off
        delta[:, :, 2] = dev.gain[:, nodes]  # myopic head
        def predict(take, z):
            return value_net(x[take].reshape(-1, x.shape[-1]), delta[take].reshape(-1, 3), z)
        result[:, nodes] = predict(slice(None), info[:, nodes])
        if level > 1:
            # Split by people, never treat each counterfactual prefix as a new person.
            chosen = np.empty(delta.shape, bool)
            for fold in range(g.FOLDS):
                hold = folds == fold
                chosen[hold] = decide(predict(~hold, x[hold]), nodes)
            future[:, nodes] = np.where(chosen, on, off)-CHECK
    return result


def schedules(gain):
    """Gain of each of 32 fixed complete plans including reading and restart fees."""
    if gain.ndim != 2 or gain.shape[1] != N or not np.isfinite(gain).all():
        raise ValueError("invalid offline payoffs")
    ret = np.zeros((len(gain), 2*N))
    ret[:, 1] = gain[:, 0]
    for node in range(1, N):
        ret[:, 2*node] = ret[:, node]
        ret[:, 2*node+1] = ret[:, node]+gain[:, node]
    return ret[:, N:]/B


def payoff(plan):
    text = format(plan+N, "b")
    return text.count("1"), text.count("01")


def follow(rule, *, permanent=False):
    """Map legal choices to a plan without using its later payoff."""
    people = np.arange(len(rule))
    nodes = np.ones(len(people), int)
    active = np.ones(len(people), bool)
    fees = np.zeros(len(people))
    for _ in range(B-1):
        fees += active*CHECK/B
        take = active & rule[people, nodes]
        nodes = nodes*2+take
        if permanent:
            active &= take
    return nodes-N, fees


def diagnostic(tree, rule, heads, plan, fees, menu):
    """Score both branches after decisions. Never used to learn a test policy."""
    n = len(rule)
    value = np.zeros((n, 2*N))
    advantage = np.zeros((n, N))
    for j in reversed(range(1, N)):
        no = value[:, 2*j]
        yes = tree.gain[:, j]+value[:, 2*j+1]
        value[:, j] = np.where(rule[:, j], yes, no)-CHECK
        advantage[:, j] = yes-no
    i = np.arange(n)
    result = menu[i, plan]-fees
    if not np.allclose((value[:, 1]+tree.gain[:, 0])/B, result, atol=1.e-12, rtol=0.):
        raise ArithmeticError("forward plan and backward valuation differ")
    bins = {k: [] for k in ("continue", "pause", "wait", "resume")}
    calibration = []
    j = np.ones(n, int)
    for _ in range(1, B):
        read = rule[i, j]
        delta = advantage[i, j]
        pred = heads[i, j, 0]-heads[i, j, 1]
        calibration.append(np.column_stack((pred, delta)))
        for label, past, now in (("continue", 1, 1), ("pause", 1, 0),
                                 ("wait", 0, 0), ("resume", 0, 1)):
            chosen = (j % 2 == past) & (read == now)
            bins[label].extend(((2*now-1)*delta[chosen]/B).tolist())
        j = 2*j+read
    errors = {}
    for k, vals in bins.items():
        v = np.array(vals)
        errors[k] = dict(count=len(v), wrong=int((v < -1.e-12).sum()),
                         rate=float((v < -1.e-12).mean()) if len(v) else None,
                         missed=float(-np.minimum(v, 0.).sum()/n))
    pred, true = np.vstack(calibration).T
    # Probe then force one off block. Compare suffix returns on that SAME history.
    # Fixed alternatives have no decision charge. The network pays all four checks.
    forced = (tree.gain[:, 0]+value[:, 2])/B
    fixed = {k: float((forced-menu[:, h]).mean())
             for k, h in (("early", 15), ("late", 7), ("never", 0))}
    fixed.update(now=int(rule[:, 2].sum()), n=n,
                 helpful_now=int((advantage[:, 2] > 1.e-12).sum()),
                 harmed_now=int((rule[:, 2] & (advantage[:, 2] < -1.e-12)).sum()),
                 missed_now=int((~rule[:, 2] & (advantage[:, 2] > 1.e-12)).sum()))
    # A retrospective timing comparison, not a feasible policy with future budget.
    groups = np.array([payoff(h) for h in range(N)])
    eligible = (groups[plan, None] == groups[None, :]).all(2)
    same = np.where(eligible, menu, 0.).sum(1)/eligible.sum(1)
    return dict(errors=errors, forced=fixed, reads=int(groups[plan, 0].sum()),
                restarts=int(groups[plan, 1].sum()), possible=n*B,
                switchable=int((eligible.sum(1) > 1).sum()),
                timing=float((result-same).mean()), timing_before_fee=float((result+fees-same).mean()),
                predicted=float(pred.mean()), realized=float(true.mean()))


def evaluate(dev, test, visits=None):
    """Public inputs alone suffice to traverse a gap between two reads."""
    estimated = learn(dev, test.info)
    rule = decide(estimated, np.arange(N))
    menu, train = schedules(test.gain), schedules(dev.gain)
    best = int(train.mean(0).argmax())
    paths = dict(always=menu[:, -1], stop50=menu[:, N//2], fixed=menu[:, best])
    i = np.arange(len(test.info))
    info = {}
    for j, name in enumerate(POLICIES):
        plan, fees = follow(rule[:, :, j])
        paths[name] = menu[i, plan]-fees
        if name in TARGETS:
            info[name] = diagnostic(test, rule[:, :, j], estimated[:, :, j],
                                    plan, fees, menu)
    plan, fees = follow(rule[:, :, 0], permanent=True)
    paths["permanent"] = menu[i, plan]-fees
    return {k: test.public-v for k, v in paths.items()}, info, bin(N+best)[2:]


def compare(models, visits):
    name = "linked" if "linked" in models else "condition"
    focal, notes, _ = models[name]
    checks = {}
    for key in TARGETS:
        for control in ("always", "stop50", "fixed", "permanent", "myopic"):
            checks[key+"_"+control] = g.contrast(focal[control]-focal[key], visits, family=FAMILY)
        for other, (loss, _, _) in models.items():
            if other != name:
                checks[key+"_"+other] = g.contrast(loss[key]-focal[key], visits, family=FAMILY)
    return dict(comparisons=checks, focus=notes, fixed={k: r[2] for k, r in models.items()},
                losses={k: {name: float(q.mean()) for name, q in r[0].items()}
                        for k, r in models.items()})


def domain(old, tests, priors, *, score=evaluate, summary=compare):
    """Fit once per base for all target samples, splitting people before evaluation."""
    out = {k: {} for k in tests}
    for name, prior in priors.items():
        train = g.widened(old, prior, name)[0]
        dev = heldout(train)
        for key, (pairs, visits) in tests.items():
            test = build(train, g.widened(pairs, prior, name)[0])
            out[key][name] = score(dev, test, visits)
    return {k: summary(v, tests[k][1]) for k, v in out.items()}


def study(archive, mat):
    common, old = g.a.development(archive)
    rows = g.a.table(mat)
    result = domain(old, {"external": (g.a.external(rows), 4),
                          "lag": (g.a.external(rows, lag=True), 4)}, {"condition": common})
    dev, actions, priors = g.action_samples(archive)
    slow = list(zip(*g.v.b.slow(archive)))
    if len(slow) != 20:
        raise ValueError("bad paced group")
    result.update(domain(dev, {"actions": (actions, 2), "paced": (slow, 1)}, priors))
    if sum(len(case["comparisons"]) for k, case in result.items() if k != "lag") != FAMILY:
        raise ArithmeticError("incomplete comparison family")
    return result


# Separate post hoc study, with a common budget and a guaranteed next-block return.
SECOND = 33
SLOTS = np.array([1, 3, 7, 15])
GAPS = np.array([15, 23, 27, 29])  # 101111, 110111, 111011, 111101
BASES = ("linked", "Q", "window")


def coordinate_features(rows):
    """Project state evidence back onto actions, using only earlier transitions."""
    if rows.shape != (T, 3) or not np.isin(rows, (-1, 1)).all():
        raise ValueError("expected a complete action history")
    old = g.v.l.designs(rows, (*BASES, "state_window"))
    a, state, reward = rows.T
    other = g.v.b.designs(np.column_stack((state, a, reward)))
    pos = np.arange(T)
    start = np.maximum(0, pos-16)
    trail = np.r_[0., np.cumsum(a*state)]
    direction = ((trail[pos]-trail[start])/(pos-start+2.))[:, None]
    for name in BASES:
        memory = (old[name][:, 7:]+direction*other[name][:, 7:])/2.
        old["dual_"+name] = np.column_stack((old[name][:, :7], memory))
    return old


def action_grid(pairs, prior, name):
    """The feature map is the only change to the seven-channel action predictors."""
    outputs = []
    for old, now, h, x in pairs:
        delta = g.v.b.profiles(prior, h[name], old[:, 0])[3]-prior
        p = g.v.ts.forecast(x[name], now[:, 0], prior+np.array(g.STRENGTHS)[:, None]*delta)
        c = np.r_[4, 2*(now[:-1, 2] > 0).astype(int)+(now[:-1, 0]*now[:-1, 1] > 0)]
        outputs.append((p.T, (now[:, 0]+1.)/2, c))
    return tuple(np.stack(q) for q in zip(*outputs))


def choose_gap(dev, info):
    """Take a gap now or wait. Last compulsory slot is automatic and free."""
    values = schedules(dev.gain)
    # Benefits are per task, scaled to block units for the recursion.
    benefit = (values[:, GAPS]-values[:, -1, None])*B
    future = np.zeros((len(values), 2))
    fold = np.arange(len(values)) % g.FOLDS
    flags = np.empty((len(info), 4, 2), bool)
    for j in reversed(range(4)):
        x = dev.info[:, SLOTS[j]]
        z = info[:, SLOTS[j]]
        # Heads 0 and 1 learn optional and compulsory timing. Third is immediate.
        now = benefit[:, j]
        y = np.column_stack((now[:, None]-future, now))
        def take(train, test):
            estimates = value_net(x[train], y[train], test)
            use = estimates[:, :2, 0] > estimates[:, :2, 1]
            if j == 3:
                use[:, 1] = True
            return use
        flags[:, j] = take(slice(None), z)
        if j:
            active = np.empty_like(future, bool)
            for k in range(g.FOLDS):
                active[fold == k] = take(fold != k, x[fold == k])
            future = np.where(active, now[:, None], future)-CHECK
            if j == 3:
                future[:, 1] = now
    return flags


def gap_paths(flags):
    if (flags.ndim != 3 or flags.shape[1:] != (4, 2) or flags.dtype != np.bool_
            or not flags[:, -1, 1].all()):
        raise ValueError("missing compulsory fallback")
    first = np.where(flags.any(1), flags.argmax(1), 4)
    ids = np.r_[GAPS, N-1][first]
    counts = np.minimum(first+1, np.array([4, 3]))
    return ids, counts*CHECK/B


def one_gap(dev, test):
    flags = choose_gap(dev, test.info)
    paths, charges = gap_paths(flags)
    values = schedules(test.gain)
    best = int(schedules(dev.gain)[:, GAPS].mean(0).argmax())
    gross = values[np.arange(len(paths))[:, None], paths]
    gains = gross-charges
    scores = dict(always=values[:, -1], optional=gains[:, 0], mandatory=gains[:, 1],
                  uniform=values[:, GAPS].mean(1), fixed=values[:, GAPS[best]])
    info = dict(chosen_block=best+2)
    for j, key in enumerate(("optional", "mandatory")):
        delta = gross[:, j]-scores["always"]
        info[key] = dict(counts=[int((paths[:, j] == k).sum()) for k in (*GAPS, N-1)],
                         harmed=int((delta < -1.e-12).sum()),
                         lost=float(np.maximum(-delta, 0.).mean()),
                         avoided=float(np.maximum(delta, 0.).mean()),
                         check=float(charges[:, j].mean()),
                         timing=float((gross[:, j]-scores["uniform"]).mean()))
    return {k: test.public-y for k, y in scores.items()}, info


def extra_report(data, name, visits):
    own, details = data[name]
    pairs = dict(optional_full=own["always"]-own["optional"],
                 mandatory_uniform=own["uniform"]-own["mandatory"],
                 mandatory_fixed=own["fixed"]-own["mandatory"])
    if name == "linked":
        for control in ("linked", "dual_Q", "dual_window", "state_window"):
            for policy in ("always", "optional", "mandatory"):
                pairs[policy+"_"+control] = data[control][0][policy]-data["dual_linked"][0][policy]
    return dict(losses={k: {p: float(x.mean()) for p, x in v[0].items()} for k, v in data.items()},
                focus=details, by_model={k: v[1] for k, v in data.items()},
                comparisons={k: g.contrast(d, visits, family=SECOND) for k, d in pairs.items()})


def extra(archive, mat):
    common, old = g.a.development(archive)
    train = g.widened(old, common, "condition")[0]
    target = g.widened(g.a.external(g.a.table(mat)), common, "condition")[0]
    ext = one_gap(heldout(train), build(train, target))
    _, early = g.v.cohorts(archive)
    shared = np.stack([h for h, _ in early["ny"]])
    shared_x = [coordinate_features(row) for row in shared]
    def prepare(pairs):
        return [(h, z, coordinate_features(h), coordinate_features(z)) for h, z in pairs]
    dev = prepare([(h, z[:T]) for h, z in early["lisbon"]])
    _, people, _ = g.v.ts.load_changing(archive)
    actions = prepare([(p[j, -T:], p[j+1, :T]) for p in people for j in range(2)])
    slow = prepare(list(zip(*g.v.b.slow(archive))))
    if tuple(map(len, (shared, dev, actions, slow))) != (27, 40, 84, 20):
        raise ValueError("unexpected action panel")
    main, paced = {}, {}
    for name in ("linked", "dual_linked", "dual_Q", "dual_window", "state_window"):
        prior = g.v.ts.r.ridge(np.stack([x[name] for x in shared_x]), shared[:, :, 0],
                               np.zeros(shared_x[0][name].shape[1]), 3.)
        train = action_grid(dev, prior, name)
        learner = heldout(train)
        for pairs, output in ((actions, main), (slow, paced)):
            output[name] = one_gap(learner, build(train, action_grid(pairs, prior, name)))
    out = dict(external=extra_report({"condition": ext}, "condition", 4),
               actions=extra_report(main, "linked", 2), paced=extra_report(paced, "linked", 1))
    if sum(len(d["comparisons"]) for d in out.values()) != SECOND:
        raise ArithmeticError("incomplete extension comparisons")
    return out


# A one-step intervention followed by the same full-read fallback in both arms.
THIRD = 30


def local_values(tree):
    future = np.zeros((len(tree.gain), 2*N))
    delta = np.zeros_like(tree.gain)
    for node in reversed(range(1, N)):
        future[:, node] = tree.gain[:, node]+future[:, node*2+1]
        delta[:, node] = future[:, node]-future[:, node*2]
    return delta


def replan(dev, info):
    """Default to reading in case of disagreement. No test outcomes used."""
    delta = local_values(dev)
    fold = np.arange(len(delta)) % g.FOLDS
    rule = np.zeros((len(info), N, 2), bool)
    for level in range(1, B):
        nodes = np.arange(2**(level-1), 2**level)
        x, z = dev.info[:, nodes], info[:, nodes]
        def buy(take):
            p = value_net(x[take].reshape(-1, x.shape[-1]),
                          delta[take][:, nodes].reshape(-1, 1), z)[:, :, 0]
            return p[:, :, 0] >= p[:, :, 1]
        full = buy(slice(None))
        rule[:, nodes, 0] = full
        rule[:, nodes, 1] = np.logical_or.reduce([full]+[buy(fold != k) for k in range(g.FOLDS)])
    return rule


def assignment(benefits, read, visits):
    """Reassign entire response vectors across people within a cohort.

    Hold visit, decision time, preceding status and the number of reads
    fixed. The uniform permutation includes the identity. Its SD describes
    reassignments of these people, not sampling error or a clinical null.
    """
    if (benefits.ndim != 2 or read.shape != benefits.shape or read.dtype != np.bool_
            or not isinstance(visits, int) or visits <= 0 or benefits.shape[1] < 1
            or len(read) % visits or len(read) < 2*visits or not np.isfinite(benefits).all()):
        raise ValueError("need two or more complete, person-major records")
    n = len(read)//visits
    values = benefits.reshape(n, -1)
    moves = read.reshape(n, -1)
    # Entry i,j is the value for person i under j's binary decisions.
    utility = values @ moves.T/values.shape[1]
    observed = float(utility.trace()/n)
    mean = float(utility.mean())
    residual = utility-utility.mean(0)-utility.mean(1, keepdims=True)+mean
    sd = float(np.linalg.norm(residual)/(n*np.sqrt(n-1)))
    return dict(people=n, per_person=values.shape[1], value=observed,
                random_value=mean, targeting=observed-mean, random_sd=sd,
                versus_all=observed-float(values.mean()))


FOURTH = 18
HISTORIES = {"active": [3, 7, 15, 31], "paused": [2, 6, 14, 30]}


def reliability(prediction, observed):
    """Nonnegative development-only slope. No variation means no individual tilt."""
    if (prediction.shape != observed.shape or not np.isfinite(prediction).all()
            or not np.isfinite(observed).all()):
        raise ValueError("need matching finite residuals")
    total = np.sum(prediction**2)
    return float(np.clip(np.sum(prediction*observed)/total, 0., 1.)) if total else 0.


def residual_scores(dev, info):
    """Group means by exact prefix, with individual deviations shrunk by level."""
    local = local_values(dev)
    ids = np.arange(len(local)) % g.FOLDS
    if len(local) < 2*g.FOLDS:
        raise ValueError("need people in each development fold")
    scores = np.zeros((len(info), N, 3))
    slopes = []
    for level in range(1, B):
        at = np.arange(2**(level-1), 2**level)
        x, y = dev.info[:, at], local[:, at]

        def fit(inside, z):
            center = y[inside].mean(0)
            targets = (y[inside]-center).reshape(-1, 1)
            pair = value_net(x[inside].reshape(-1, x.shape[-1]), targets, z)[:, :, 0]
            return center, pair[:, :, 0]-pair[:, :, 1]

        pred, actual = np.empty_like(y), np.empty_like(y)
        for k in range(g.FOLDS):
            held = ids == k
            mu, pred[held] = fit(~held, x[held])
            actual[held] = y[held]-mu
        beta = reliability(pred, actual)
        center, shift = fit(slice(None), info[:, at])
        scores[:, at, 0] = center
        scores[:, at, 1] = center+shift
        scores[:, at, 2] = center+beta*shift
        slopes.append(beta)
    return scores, slopes


def half_weights(scores):
    """Exact half capacity in each column. A tie at the boundary splits mass."""
    if scores.ndim != 2 or len(scores) < 2 or not np.isfinite(scores).all():
        raise ValueError("need finite scores and two or more people")
    n = len(scores)
    threshold = np.sort(scores, axis=0)[n//2]
    ahead = scores > threshold
    equal = scores == threshold
    return ahead+equal*((n/2-ahead.sum(0))/equal.sum(0))


def ranked_half(local, score, visits):
    """A simultaneous batch diagnostic only. It never feeds sequential actions."""
    if (local.shape != score.shape or local.ndim != 2 or local.shape[1] != N
            or visits <= 0 or len(local) % visits or not np.isfinite(local).all()):
        raise ValueError("incomplete opportunities")
    n = len(local)//visits
    outcome = {}
    for key, cols in HISTORIES.items():
        p = half_weights(score[:, cols].reshape(n, -1))
        b = local[:, cols].reshape(n, -1)/B
        outcome[key] = dict(targeting=float(((p-.5)*b).mean()),
                            versus_all=float(((p-1.)*b).mean()),
                            tied=int(np.sum((p > 0) & (p < 1))), count=int(p.size))
    return outcome


def matched_weights(raw, shrink):
    """Uniform fill or trim without replacement, conditional on each raw set.

    Return marginal inclusion probabilities. Each draw spends exactly the
    shrink quota in every column. Only its expected loss is needed here.
    """
    if (raw.ndim != 2 or raw.shape != shrink.shape or not raw.size
            or raw.dtype != np.bool_ or shrink.dtype != np.bool_):
        raise ValueError("need matching nonempty boolean decisions")
    m, k = raw.sum(0), shrink.sum(0)
    # Empty pools have no entries in np.where. Keep their denominators safe.
    keep = np.minimum(m, k)/np.maximum(m, 1)
    add = np.maximum(k-m, 0)/np.maximum(len(raw)-m, 1)
    return np.where(raw, keep, add)


def matched_restore(local, raw, shrink, visits):
    """Decompose raw minus shrink regret on common one-step opportunities.

    Freeze the raw decisions, then randomly match shrink's count within each
    visit and exact prefix. Positive targeting means shrink beats that match.
    A forced change to all or none has no choice of recipients. Report only
    descriptive person averages because the quotas couple people. Drop each
    person with all visits, recomputing quotas with fitted scores frozen.
    Count strict sign reversals only, treating +/- 1e-12 as zero.
    """
    if (local.ndim != 2 or local.shape[1] != N
            or any(x.shape != local.shape or x.dtype.kind not in "iuf"
                   or not np.isfinite(x).all() for x in (local, raw, shrink))
            or isinstance(visits, bool) or not isinstance(visits, (int, np.integer))
            or visits <= 0):
        raise ValueError("need finite benefits, scores and a positive visit count")
    n, remainder = divmod(len(local), int(visits))
    if n < 2 or remainder:
        raise ValueError("need two or more complete person-major records")

    def average(x):
        return float(x.mean(1).mean())

    out = {}
    for kind, cols in HISTORIES.items():
        # Keep the same >= 0 tie rule as the actual residual policies.
        b, a, s = [x[:, cols].reshape(n, -1) for x in (local, raw, shrink)]
        b = b/B
        a, s = a >= 0., s >= 0.
        p = matched_weights(a, s)
        k = s.sum(0)
        diff = k-a.sum(0)
        forced = (diff != 0) & ((k == 0) | (k == n))
        best = np.maximum(b, 0.)
        gain = (s-p)*b
        targeting = average(gain)
        people = np.arange(n)
        deleted = np.empty(n)
        no_choice = 0
        for i in people:
            keep = people != i
            q = matched_weights(a[keep], s[keep])
            deleted[i] = average((s[keep]-q)*b[keep])
            no_choice += int(not ((q > 0.) & (q < 1.)).any())
        flips = np.sign(targeting)*deleted < -1.e-12
        sensitivity = dict(min_targeting=float(deleted.min()), max_targeting=float(deleted.max()),
                           sign_flips=int(flips.sum()) if abs(targeting) > 1.e-12 else 0,
                           zero=int((np.abs(deleted) <= 1.e-12).sum()), no_choice=no_choice)
        out[kind] = dict(
            people=n, per_person=b.shape[1], total=int(b.size),
            raw_reads=int(a.sum()), shrink_reads=int(s.sum()),
            added=int(np.maximum(diff, 0).sum()), trimmed=int(np.maximum(-diff, 0).sum()),
            added_strata=int((diff > 0).sum()), trimmed_strata=int((diff < 0).sum()),
            unchanged_strata=int((diff == 0).sum()), forced_strata=int(forced.sum()),
            randomized_strata=int(((diff != 0) & ~forced).sum()),
            raw_regret=average(best-a*b), matched_regret=average(best-p*b),
            shrink_regret=average(best-s*b), total_gain=average((s.astype(float)-a)*b),
            coverage=average((p-a)*b), targeting=targeting, leave_one_out=sensitivity,
            added_targeting=average(gain*(diff > 0)), trimmed_targeting=average(gain*(diff < 0)),
            unchanged_targeting=average(gain*(diff == 0)))
    return out


def residual_case(dev, test, visits):
    values = schedules(test.gain)
    scores, slopes = residual_scores(dev, test.info)
    local = local_values(test)
    default = replan(dev, test.info)[:, :, 1]
    losses = {"always": test.public-values[:, -1]}
    detail = dict(slopes=slopes)
    for j, name in enumerate(("group", "raw", "shrink", "default")):
        rule = default if name == "default" else scores[:, :, j] >= 0.
        plan, fees = follow(rule)
        if name == "group":
            fees = 0.  # a single deterministic schedule fixed before the test
        losses[name] = test.public-values[np.arange(len(values)), plan]+fees
        usage = np.array([payoff(i) for i in plan])
        detail[name] = dict(reads=int(usage[:, 0].sum()), restarts=int(usage[:, 1].sum()),
                            changed=int((plan != N-1).sum()), tasks=len(plan))
        if name in ("raw", "shrink"):
            detail[name]["half"] = ranked_half(local, scores[:, :, j], visits)
            detail[name]["common"] = common_errors(local, rule)
            # A first pause on the last block cannot generate a later recovery.
            detail[name]["only_final_skipped"] = int((plan == N-2).sum())
    detail["matched"] = matched_restore(local, scores[:, :, 1], scores[:, :, 2], visits)
    return losses, detail


def residual_report(models, visits):
    focus = "linked" if "linked" in models else "condition"
    base = models[focus][0]
    contrasts = {k: base[k]-base["shrink"] for k in ("always", "group", "raw", "default")}
    for k, (loss, _) in models.items():
        if k != focus:
            contrasts[k] = loss["shrink"]-base["shrink"]
    return dict(by_model={k: x[1] for k, x in models.items()},
                comparisons={"shrink_"+k: g.contrast(x, visits, family=FOURTH)
                             for k, x in contrasts.items()},
                losses={k: {j: float(v.mean()) for j, v in x[0].items()}
                        for k, x in models.items()})


def common_errors(local, rule, visits=None):
    """Challenge a decision after an artificial gap, even if it never pauses."""
    out = {}
    for kind, cols in HISTORIES.items():
        read = rule[:, cols]
        benefit = local[:, cols]/B
        mistaken = read & (benefit < -1.e-12)
        missed = (~read) & (benefit > 1.e-12)
        out[kind] = dict(total=int(read.size), reads=int(read.sum()),
                         wrong_read=int(mistaken.sum()), wrong_skip=int(missed.sum()),
                         read_cost=float(np.where(mistaken, -benefit, 0.).mean()),
                         skip_cost=float(np.where(missed, benefit, 0.).mean()),
                         always_regret=float(np.maximum(-benefit, 0.).mean()))
        if visits is not None:
            out[kind]["assignment"] = assignment(benefit, read, visits)
    return out


def fallback_case(dev, test, visits=None):
    menu, actual = schedules(test.gain), local_values(test)
    original = decide(learn(dev, test.info), np.arange(N))
    new = replan(dev, test.info)
    gains, audit = {}, {}
    for name, rule in zip(("net", "sticky", "step", "default"),
                          (original[:, :, 0], original[:, :, 1], new[:, :, 0], new[:, :, 1])):
        plan, fees = follow(rule)
        gains[name] = menu[np.arange(len(plan)), plan]-fees
        info = common_errors(actual, rule, visits)
        groups = np.array([payoff(p) for p in plan])
        info.update(reads=int(groups[:, 0].sum()), restarts=int(groups[:, 1].sum()),
                    full=int((plan == N-1).sum()), tasks=len(plan))
        audit[name] = info
    gains["always"] = menu[:, -1]
    return {k: test.public-v for k, v in gains.items()}, audit


def fallback_report(models, visits):
    name = "linked" if "linked" in models else "condition"
    base, info = models[name]
    pairs = {}
    for plan in ("step", "default"):
        for k in ("always", "net", "sticky"):
            pairs[plan+"_"+k] = base[k]-base[plan]
        for k, (scores, _) in models.items():
            if k != name:
                pairs[plan+"_"+k] = scores[plan]-base[plan]
    return dict(focus=info,
                comparisons={k: g.contrast(x, visits, family=THIRD) for k, x in pairs.items()},
                losses={k: {j: float(p.mean()) for j, p in v.items()} for k, (v, _) in models.items()},
                default_cost5=float(base["default"].mean()+4*(B-1)*CHECK/B))


def gated_comparison(archive, mat, score, summary, family):
    common, old = g.a.development(archive)
    ext = domain(old, {"external": (g.a.external(g.a.table(mat)), 4)}, {"condition": common},
                 score=score, summary=summary)
    train, actions, prior = g.action_samples(archive)
    slow = list(zip(*g.v.b.slow(archive)))
    ext.update(domain(train, {"actions": (actions, 2), "paced": (slow, 1)},
                      {k: prior[k] for k in ("linked", "Q", "window", "state_window")},
                      score=score, summary=summary))
    if sum(len(case["comparisons"]) for case in ext.values()) != family:
        raise ArithmeticError("incomplete comparisons")
    return ext


def fallback(archive, mat):
    return gated_comparison(archive, mat, fallback_case, fallback_report, THIRD)


def residual(archive, mat):
    return gated_comparison(archive, mat, residual_case, residual_report, FOURTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--one-gap", action="store_true")
    mode.add_argument("--fallback", action="store_true")
    mode.add_argument("--residual", action="store_true")
    args = parser.parse_args()
    if args.one_gap:
        run = extra
    elif args.fallback:
        run = fallback
    elif args.residual:
        run = residual
    else:
        run = study
    print(json.dumps(run(args.archive.read_bytes(), args.table.read_bytes()),
                     sort_keys=True, allow_nan=False))
