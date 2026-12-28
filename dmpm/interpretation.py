"""Does the interpretation of a report make a later memory update valuable?

Synthetic, matched states only. No labels are supplied to the reader, update
rule or policy at inference. Run python -B -m dmpm.interpretation.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import product
from math import isfinite, log

import numpy as np

from .memory import sigmoid
from .plasticity import Episode, Rule, State, replay
from .value_net import _fit

FEE = .002  # Brier units per committed edit
SEEDS = (17, 43, 101, 211, 607)
RULE = Rule()


@dataclass(frozen=True)
class Case:
    """All features are available before deciding whether to edit memory."""
    strength: float
    bridge: float
    overlap: int
    reliability: float
    report: int
    old: int = 1

    def __post_init__(self):
        if not 0 < self.strength < 1 or not 0 <= self.bridge <= 1:
            raise ValueError("invalid strength")
        if type(self.overlap) is not int or not 0 <= self.overlap <= 3:
            raise ValueError("bad overlap")
        if not .5 < self.reliability < 1 or self.report not in (-1, 1) or self.old not in (-1, 1):
            raise ValueError("invalid source or direction")

    def history(self):
        old = Episode("p", "old", 0, 0, ("probe", "a", "b", "c"), self.old, self.strength)
        link = Episode("p", "link", 0, 0, tuple("abcxyz"), 0., self.bridge)
        return old, link

    def message(self, value):
        cues = ("message",) + tuple("abc"[:self.overlap] + "xyz"[self.overlap:])
        return Episode("p", "report", 1, 1, cues, value)


@dataclass(frozen=True)
class Decision:
    case: Case
    relation: float
    activation: float
    prior: float
    belief: float
    after: float  # isolated old weight if the edit is permitted

    def probe(self, write: bool) -> float:
        """Diagnostic cue reads only the original trace, without elapsed-time decay."""
        c = self.case
        return .5*(1+c.old*(self.after if write else c.strength))

    def features(self):
        c = self.case
        return (c.strength, c.bridge, c.overlap/3, self.relation, self.activation,
                c.reliability, c.report*c.old, c.old*(2*self.belief-1),
                self.after-c.strength)


def interpret(c: Case, bias=.75) -> Decision:
    """Read a single immutable prefix. The derived belief feeds the proposed edit."""
    if not 0 <= bias <= 1:
        raise ValueError("bad multiplier")
    state = State("p").observe(c.history())
    # Relation and activation do not depend on the unseen outcome.
    z = next(x for x in state.changes(c.message(0.)) if x.key == "old")
    m = c.old*c.strength*z.relevance
    odds = log((1+m)/(1-m))
    evidence = c.report*log(c.reliability/(1-c.reliability))
    belief = sigmoid(odds + (1+bias*c.report*m)*evidence)
    # The reader's interpretation, not the future correct label, enters memory.
    change = next(x for x in state.changes(c.message(2*belief-1), RULE) if x.key == "old")
    return Decision(c, z.relevance, z.activation, (1+m)/2, belief, change.after)


def truth(d: Decision, coupling: float) -> tuple[float, float]:
    """P(old positive | report), P(new positive | report) in a binary world.

    Old truth U has mean u. E[V|U] = coupling * relation * U for new truth V.
    The observed report is a noisy copy of V. Only the evaluator sees coupling.
    """
    if not -1 <= coupling <= 1:
        raise ValueError("invalid coupling")
    c = d.case
    u, r, y = c.old*c.strength, coupling*d.relation, c.report*(2*c.reliability-1)
    den = 1+u*r*y
    return .5*(1+(u+r*y)/den), .5*(1+(u*r+y)/den)


def gain(d: Decision, coupling=1., fee=FEE) -> float:
    """Conditional reduction in Brier loss for an isolated later probe."""
    if not isfinite(fee) or fee < 0:
        raise ValueError("invalid fee")
    target, _ = truth(d, coupling)
    return (d.probe(False)-target)**2 - (d.probe(True)-target)**2 - fee


def grid(train=False, bias=.75):
    strengths = (.125, .375, .625, .875) if train else (.2, .4, .6, .8)
    bridges = (0., .25, .5, .75, 1.) if train else (0., .125, .375, .625, .875)
    sources = (.6, .7, .8, .9) if train else (.55, .65, .75, .85, .95)
    # Paired conditional probes, equally weighted. No population prevalence claim.
    return [interpret(Case(*row), bias) for row in product(
        strengths, bridges, range(4), sources, (-1, 1))]


def allocate(scores, allowed, budget):
    """Fixed number of edits. Average over boundary ties without label access."""
    scores = np.asarray(scores, float)
    allowed = np.asarray(allowed)
    if (scores.ndim != 1 or allowed.shape != scores.shape or allowed.dtype != bool
            or not np.isfinite(scores).all() or type(budget) is not int
            or not 0 <= budget <= allowed.sum()):
        raise ValueError("invalid support or budget")
    if budget == 0:
        return np.zeros_like(scores)
    cutoff = np.sort(scores[allowed])[-budget]
    above, tied = allowed & (scores > cutoff), allowed & (scores == cutoff)
    return above.astype(float) + tied*((budget-above.sum())/tied.sum())


def fit_scores(train, test, broad):
    """Equal-size training. Swap one report per prefix, never add extra cases."""
    x = np.array([d.features() for d in train])
    z = np.array([d.features() for d in test])
    y = 20*np.array([gain(d) for d in train])
    if len(train) % 4 or any(a.case.report != -1 or b.case.report != 1
                             or a.case.history() != b.case.history()
                             or a.case.overlap != b.case.overlap
                             or a.case.reliability != b.case.reliability
                             for a, b in zip(train[::2], train[1::2])):
        raise ValueError("expected matched negative/positive pairs")
    ix = np.arange(0, len(x), 2)
    if broad:
        ix[np.random.default_rng(283).permutation(len(ix))[:len(ix)//2]] += 1
    raw = x[ix]
    center, scale = raw.mean(0), raw.std(0)
    scale[scale < 1.e-10] = 1.
    dx, dz = (raw-center)/scale, (z-center)/scale
    design = np.column_stack([np.ones(len(dx)), dx])
    ridge = np.diag([0.]+[1.]*dx.shape[1])
    beta = np.linalg.solve(design.T@design+ridge, design.T@y[ix])
    linear = (beta[0]+dz@beta[1:])/20
    nets = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        init = [rng.normal(0, .32, (dx.shape[1], 12)), np.zeros(12),
                rng.normal(0, .06, 12), np.zeros(1)]
        (a, b, c, d), _ = _fit(dx, np.ones(len(dx)), y[ix], params=init, steps=240)
        nets.append((np.tanh(dz@a+b)@c+d)/20)
    return linear, np.array(nets)


def policies(train, test):
    conflict = np.array([d.case.report != d.case.old for d in test])
    allow = np.ones(len(test), bool)
    scores = {"lottery": (np.zeros(len(test)), allow),
              "agreement": (np.array([(d.after-d.case.strength)*d.case.report*d.case.old
                                       for d in test]), allow)}
    seeds = {}
    for broad, name in ((False, "narrow"), (True, "balanced")):
        linear, nets = fit_scores(train, test, broad)
        seeds[name] = nets
        for lab, permitted in (("open", allow), ("restricted", conflict)):
            scores[name+"_"+lab] = (nets.mean(0), permitted)
        scores[name+"_linear"] = (linear, allow)
    return scores, seeds


def audit(test, policies_, seeds, coupling, budget):
    values = np.array([gain(d, coupling) for d in test])
    allow = np.ones(len(test), bool)
    rows = {}
    for key, (pred, available) in {**policies_, "oracle": (values, allow)}.items():
        take = allocate(pred, available, budget)
        positive = take * (pred > 0)
        rows[key] = {"net": float(take@values/len(test)),
                     "harm_share": float(take@(values < 0)/budget),
                     "agree_count": float(take@np.array([d.case.report == d.case.old
                                                         for d in test]))}
        if key not in ("lottery", "agreement"):
            rows[key].update(selected_error=float(take@(pred-values)/budget),
                             optional_net=float(positive@values/len(test)),
                             optional_count=float(positive.sum()))
    bounds = {}
    for name, runs in seeds.items():
        net = [float(allocate(s, allow, budget)@values/len(test)) for s in runs]
        bounds[name] = [min(net), max(net)]
    return {"forced": rows, "seed_ranges_open": bounds,
            "always_edit": float(values.mean()), "never_edit": 0.}


def diagnose(test):
    unbiased = grid(bias=0.)
    if [d.case for d in test] != [d.case for d in unbiased]:
        raise ValueError("unmatched probes")
    shift = np.array([d.after-d.case.strength for d in test])
    groups = np.sign(shift)
    joint = np.array([d.probe(True)-z.probe(True) for d,z in zip(test, unbiased)])
    altered = [abs(d.belief-z.belief) for d,z in zip(test, unbiased)]
    return {"strength_down_same_up": [int(sum(groups == s)) for s in (-1, 0, 1)],
            "mean_abs_belief_shift": float(np.mean(altered)),
            "mean_abs_probe_shift": float(np.abs(joint).mean()),
            "strength_sign_changes": sum(bool(np.sign(z.after-z.case.strength) != g)
                                         for z,g in zip(unbiased, groups)),
            "max_abs_unbiased_error": max(abs(z.belief-truth(z, 1.)[1]) for z in unbiased),
            "editing_hurts_before_fee": sum(gain(d, fee=0.) < 0 for d in test)}


def architecture(test):
    """Check replay, and deliberately omit the state version in a message cache."""
    stale, diffs, edited = {}, [], []
    for d in test:
        c = d.case
        msg = c.message(2*d.belief-1)
        frozen = State("p").observe(c.history())
        online = frozen.observe((msg,))
        if replay("p", (*c.history(), msg), 1) != online:
            raise AssertionError("different histories")
        weight = next(x.strength for x in online.traces if x.event.key == "old")
        if weight != d.after:
            raise AssertionError("proposed and committed strengths differ")
        # Reuse the weakest history's belief for the same message and prior graph.
        key = (c.bridge, c.overlap, c.reliability, c.report, c.old)
        cached = stale.setdefault(key, d.belief)
        diffs.append(abs(d.belief-cached))
        bad = frozen.observe((c.message(2*cached-1),))
        edited.append(abs(next(x.strength for x in bad.traces
                               if x.event.key == "old")-d.after))
    return {"replayed": len(test), "stale_beliefs": sum(x > 1e-12 for x in diffs),
            "stale_weights": sum(x > 1e-12 for x in edited),
            "max_belief_error": max(diffs), "max_weight_error": max(edited)}


def redesign():
    """Exploratory rule change on a separate grid. No fitted value network here.

    Each of eight historical checks compares a report to the independently
    verified old fact. A duplicate-root stress test deliberately treats one
    check as eight. Neither rule knows the current outcome or true coupling.
    """
    cases = [interpret(Case(*p)) for p in product(
        (.15, .35, .55, .75, .95), (.1, .35, .65, .9), range(4),
        (.57, .67, .77, .87), (-1, 1))]
    results = {}
    for name, past, now, duplicate in (
            ("stable", 1., 1., False), ("reversed", -1., -1., False),
            ("independent", 0., 0., False), ("drift", 1., -1., False),
            ("duplicate", 1., 1., True), ("duplicate_null", 0., 0., True)):
        sums = np.zeros(7)
        for d in cases:
            c = d.case
            target = truth(d, now)[0]
            p = (1+past*d.relation*(2*c.reliability-1))/2
            # Integrate possible old histories. Binomial tails K>=7 and K<=1.
            high = p if duplicate else p**8+8*p**7*(1-p)
            low = 1-p if duplicate else (1-p)**8+8*p*(1-p)**7
            plus, minus = directed(d, 1), directed(d, -1)
            old = d.probe(False)
            def net(probe):
                if probe == old:
                    return 0.
                return (old-target)**2-(probe-target)**2-FEE
            prop, aligned, opposite = net(d.probe(True)), net(plus), net(minus)
            sums += [prop, aligned, (high+low)*prop, (high+low)*aligned,
                     high*aligned+low*opposite, (high+low)*(plus != old),
                     float((plus-old)*(d.probe(True)-old) < 0)]
        results[name] = dict(zip(("original", "directed", "gated_original",
                                  "gated_directed", "gated_signed", "edit_rate",
                                  "direction_change_share"), (sums/len(cases)).tolist()))
    return {"cells": len(cases), "prior_checks": 8, "results": results}


def directed(d, direction):
    """Keep the proposed size, use signed new evidence to orient the edit."""
    if direction not in (-1, 1):
        raise ValueError("expected a sign")
    c = d.case
    displacement = abs(d.after-c.strength)
    weight = min(1., max(0., c.strength+direction*c.old*c.report*displacement))
    return .5*(1+c.old*weight)


def study():
    train, test = grid(True), grid()
    scores, seeds = policies(train, test)
    n = len(test)//8
    return {"redesign": redesign(), "train_per_model": len(train)//2, "test_cells": len(test), "edit_budget": n,
            "code": architecture(test), "interpretation": diagnose(test),
            "examples": [asdict(interpret(Case(w, b, k, .8, x))) for w,b,k,x in
                         ((.8, 0., 0, -1), (.8, 0., 2, -1), (.8, .875, 2, -1),
                          (.2, .875, 2, -1), (.8, .875, 2, 1))],
            "worlds": {world: audit(test, scores, seeds, coupling, n)
                       for world,coupling in (("stable", 1.), ("independent", 0.),
                                              ("reversed", -1.))}}


def panel():
    """Values for the interactive overview, indexed by strength, link, report."""
    test = grid()
    scores, _ = policies(grid(True), test)
    prediction, _ = scores["balanced_open"]
    for d, estimate in zip(test, prediction, strict=True):
        c = d.case
        if c.reliability == .85 and c.overlap == 2:
            edit = 2*directed(d, 1)-1
            values = [d.prior, d.belief, d.after, edit, estimate,
                      *(gain(d, k) for k in (1., 0., -1.))]
            yield [round(float(v), 8) for v in values]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", action="store_true", help="Emit the 40 overview rows")
    args = parser.parse_args()
    print(json.dumps(list(panel()) if args.panel else study(), indent=2, allow_nan=False))
