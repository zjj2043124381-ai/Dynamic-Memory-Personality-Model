"""Prefix-by-prefix audit and aggregate estimands for R80 synthetic paths."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import exp, fsum, isclose
from statistics import fmean

from dmpm.activation_cost import encode
from . import model as m


def replay(wire, model, arm):
    """Use raw roots and direct prefix sums, never online memory or run()."""
    if arm not in m.ARMS:
        raise ValueError("unknown arm")
    history, available, trace = [], {}, []
    moves = 0
    for t, (notices, request) in enumerate(wire):
        for note in notices:
            if note.slot not in range(t) or note.slot in available:
                raise ValueError("notice order")
            available[note.slot] = note
        a, b, c, d = request.refs
        bits = [z.value[0] for z in request.refs]
        if bits[0] == bits[1] or not (a.success ^ b.success):
            raise ValueError("same proposals")
        independent = c.root not in (a.root, b.root)
        side = (1 if bits[2] == bits[1] else -1) if independent else 0
        tag = int(b.success)
        cell = (3 if request.high else 0)+1+side
        history.append((independent, tag))
        evidence = 0
        if arm == "expert":
            base = ((.03, .12, .97) if request.high else (.18, .35, .60))[side+1]
            odds = base/(1-base)
            rate = .76 if independent else .58
        elif arm == "success":
            odds, rate = 1., .75
        elif arm == "sparse":
            odds = exp(model["sparse"][cell])
            rate = 1/(1+exp(-model["sparse"][7 if independent else 6]))
        else:
            odds = exp(model["base"][cell])
            samples = []
            for slot, n in available.items():
                category, mark = history[slot]
                if arm == "blind" or category != independent:
                    continue
                if arm == "logs" and not n.logged or arm == "probes" and not n.probe:
                    continue
                evidence += 1
                chance = n.propensity*7/8+1/8
                if arm in ("unweighted", "probes"):
                    chance = 1.
                if arm == "logs":
                    chance = n.propensity
                k = 3 if arm == "copies" and not independent else 1
                samples.extend([(slot, int(n.alternative_right == mark), 1/chance)]*k)
            rate = .5
            if evidence >= 2:
                latest = max(s[0] for s in samples)
                def average(alpha, shrink):
                    w = [coeff*alpha**(latest-slot) for slot, _, coeff in samples]
                    total = fsum(w)
                    ess = total*total/fsum(v*v for v in w)
                    signed = fsum((s[1]-.5)*v for s, v in zip(samples, w, strict=True))
                    return signed/total*ess/(shrink+ess)*alpha**(t-1-latest)
                quick, flat = average(.8, 2), average(1., 4)
                rate += quick if arm == "fast" else flat if arm == "slow" else .45*flat+.55*quick
        if arm == "veto":
            sample = [n.alternative_right == history[j][1] for j, n in available.items() if n.probe]
            if len(sample) < 2 or (fmean(sample)-.5)*(rate-.5) <= 0:
                rate = .5
        likelihood = rate/(1-rate) if tag else (1-rate)/rate
        adjusted = odds*likelihood
        chosen, swapped = adjusted > 1, odds > likelihood
        if arm == "bounded":
            if moves >= 2 or .38/.62 < adjusted < .62/.38:
                chosen = odds > 1
            if moves >= 2 or .38/.62 < odds/likelihood < .62/.38:
                swapped = odds > 1
            moves += chosen != (odds > 1)
        trace.append((adjusted/(1+adjusted), chosen, swapped, evidence))
    return trace


def verify(wire, labels, model, arm, values):
    for t, (s, z) in enumerate(zip(wire, labels, strict=True)):
        due = [j for j in range(t) if labels[j].checked and j+labels[j].delay == t]
        if [n.slot for n in s.ready] != due:
            raise ArithmeticError("premature, missing or duplicated notices")
        for n in s.ready:
            truth = labels[n.slot]
            if (truth.alternative_right, truth.logged, truth.paid) != (n.alternative_right, n.logged, n.probe):
                raise ArithmeticError("incorrect exposure or audit")
    back = replay(wire, model, arm)
    if len(back) != len(values) or any(a[1:] != b[1:] or not isclose(a[0], b[0], abs_tol=2e-12, rel_tol=0)
                                         for a, b in zip(back, values, strict=True)):
        raise ArithmeticError("prefix replay failed")
    return len(back)


def _risk(xs):
    ordered = sorted(xs, reverse=True)
    n = len(xs)
    return dict(n=n, mean=fmean(xs), harmed=sum(x > 0 for x in xs), improved=sum(x < 0 for x in xs),
                worst=ordered[0], upper5=fsum(x*min(20, n-20*k) for k, x in
                enumerate(ordered[:(n+19)//20]))/n)


class Totals:
    """Resolution, conditional incremental value and realized dose."""
    def __init__(self):
        self.values = Counter()
        self.bins = [Counter() for _ in range(10)]
        self.stages = defaultdict(Counter)

    def update(self, values, ref, labels, wire):
        wrong = 0
        for t, (a, z, b, frame) in enumerate(zip(values, labels, ref, wire, strict=True)):
            y, p = int(z.alternative_right), a.probability
            error = int(a.use != y)
            wrong += error
            switch = a.use != b.use
            predicted = .5*(2*p-1)*(int(a.use)-int(b.use))
            realized = .5*(int(b.use != y)-error)
            self.values.update(n=1, wrong=error, probability_brier=(p-y)**2,
                               current_swap=int(a.inverted_mark != a.use),
                               oracle_regret=(abs(z.probability-.5) if a.use != (z.probability > .5) else 0.),
                               switches=int(switch), correct_override=int(switch and not error),
                               wrong_override=int(switch and error), predicted_gain=predicted,
                               realized_gain=realized)
            self.bins[min(9, int(10*p))].update(n=1, p=p, y=y)
            c = frame.request.refs
            keys = ("first" if t < m.T//2 else "second",
                    "independent" if c[2].root == 2 else "copied",
                    "strong" if frame.request.high else "ordinary",
                    "immature" if a.evidence < 2 else "mature")
            for k in keys:
                self.stages[k].update(n=1, wrong=error, switches=int(switch), realized_gain=realized)
        return wrong

    def report(self):
        v = self.values
        n = v["n"]
        return dict(slots=n, accesses=4*n, payload_bytes=64*n, brier=.0625+.5*v["wrong"]/n,
                    confidence_brier=v["probability_brier"]/n, wrong=v["wrong"],
                    ece10=fsum(abs(b["p"]-b["y"]) for b in self.bins)/n,
                    calibration=[[b["n"], b["p"], b["y"]] for b in self.bins],
                    instant_tag_flips=v["current_swap"], conditional_regret=v["oracle_regret"]/n,
                    overrides=v["switches"], corrections=v["correct_override"],
                    regressions=v["wrong_override"], predicted_increment=v["predicted_gain"]/n,
                    actual_increment=v["realized_gain"]/n,
                    by_condition={name: dict(c) for name, c in self.stages.items()})


def _matched(left, right):
    return _risk([x-y for x, y in zip(left, right, strict=True)])


def off_policy(wire, labels, paths):
    """Audit the *fixed* mark follower versus a mark-blind static rule.

    Exclude the final 8 slots before inspection. Only those slots with a
    guarantee that any solicited feedback could have matured are eligible.
    The audit uses truth to establish targets and bounds, never to train.
    """
    total = Counter()
    for t in range(m.T-8):
        z = labels[t]
        base = int(paths["blind"][t].use)
        tag = int(paths["success"][t].use)
        sign = .5*(tag-base)
        reward = sign*(2*z.alternative_right-1)
        prior = sign*(2*paths["sparse"][t].probability-1)
        pi = .78 if wire[t].request.refs[2].root == 2 and (
            wire[t].request.refs[2].value == wire[t].request.refs[1].value) else .16
        total.update(slots=1, target=reward, prediction=prior, logged=int(z.logged),
                     observed=z.logged*reward, missing=(not z.logged)*abs(sign))
        for name, flag, chance in (("log", z.logged, pi), ("probe", z.paid, 1/8),
                                   ("joint", z.checked, 1/8+7*pi/8)):
            total[name+"_ht"] += flag*reward/chance
            total[name+"_aug"] += prior+flag*(reward-prior)/chance
    return total


def estimands(totals):
    n = totals["slots"]
    avg = totals["observed"]/totals["logged"] if totals["logged"] else None
    return dict(slots=n, logged=totals["logged"], raw_log_mean=avg,
                log_bounds=[(totals["observed"]+sign*totals["missing"])/n for sign in (-1, 1)],
                **{k: v/n for k, v in totals.items()
                   if k in ("target", "prediction") or k.endswith(("_ht", "_aug"))})


def _scene(seeds, profiles, scenario, params):
    totals = {flag: {a: Totals() for a in m.ARMS} for flag in (False, True)}
    paired = defaultdict(list)
    changed = defaultdict(Counter)
    same_moves = defaultdict(list)
    sampling = Counter()
    valuation = (Counter(), Counter())
    audit_checks = 0
    trace = sha256()
    for seed in seeds:
        for person in range(profiles):
            losses = defaultdict(list)
            exact_uniform = defaultdict(list)
            for edited in (False, True):
                wire, labels = m.archive(seed, person, scenario, edited)
                if sum(z.paid for z in labels) != m.CHECKS:
                    raise ArithmeticError("unmatched exploration")
                paths = {a: m.run(wire, params, a) for a in m.ARMS}
                valuation[edited].update(off_policy(wire, labels, paths))
                if sum(u.use != v.use for u, v in zip(paths["bounded"], paths["blind"], strict=True)) > 2:
                    raise ArithmeticError("per-profile budget exceeded")
                if not edited:
                    base, original, truth = paths, wire, labels
                    for t, (z, entry) in enumerate(zip(labels, wire, strict=True)):
                        agrees = z.alternative_right == entry.request.refs[1].success
                        sampling.update(events=1, good=int(agrees), logged=int(z.logged),
                                        audited=int(z.paid), both=int(z.logged and z.paid),
                                        log_good=int(z.logged and agrees), audit_good=int(z.paid and agrees),
                                        pending=int(z.checked and t+z.delay >= m.T),
                                        mature=int(z.checked and t+z.delay < m.T))
                else:
                    for t, (z, entry) in enumerate(zip(labels, wire, strict=True)):
                        prior = original[t]
                        if (entry.ready != prior.ready or entry.request.high != prior.request.high or
                            z.alternative_right != truth[t].alternative_right):
                            raise ArithmeticError("unpaired path")
                        for i, (u, v) in enumerate(zip(entry.request.refs, prior.request.refs, strict=True)):
                            if u[:2] != v[:2] or (u.success != v.success) != (z.flipped and i < 2):
                                raise ArithmeticError("invalid label edit")
                for arm, trajectory in paths.items():
                    if person == 0:
                        audit_checks += verify(wire, labels, params, arm, trajectory)
                    trace.update(encode([[round(v.probability, 10), *v[1:]] for v in trajectory]))
                    exposure = totals[edited][arm].update(trajectory, paths["blind"], labels, wire)
                    losses[arm].append(exposure)
                    # Retrospective pairing only: conditional on how many
                    # decisions a policy changed, choose slots uniformly
                    # without replacement and reverse those blind decisions.
                    ref = paths["blind"]
                    count = sum(a.use != b.use for a, b in zip(trajectory, ref, strict=True))
                    original_errors = sum(b.use != z.alternative_right for b, z in zip(ref, labels, strict=True))
                    expected = original_errors*m.T+count*(m.T-2*original_errors)
                    exact_uniform[arm].append((m.T*exposure-expected)/(2*m.T**2))
                    if edited:
                        for a, b, z in zip(base[arm], trajectory, labels, strict=True):
                            changed[arm].update(edited=int(z.flipped), unedited=int(not z.flipped),
                                                immediate=int(z.flipped and a.use != b.use),
                                                propagated=int(not z.flipped and a.use != b.use))
            for arm, values in losses.items():
                paired[arm].append(.0625+.5*sum(values)/(2*m.T))
                same_moves[arm].append(fmean(exact_uniform[arm]))
    if changed["blind"]["immediate"] or changed["blind"]["propagated"]:
        raise ArithmeticError("unintended tag access")
    fee = m.CHECKS*m.PRICE/m.T
    gaps = {a: _matched(paired["dual"], v) for a, v in paired.items() if a != "dual"}
    gates = {a: dict(mean=g["mean"] < 0, harm=g["harmed"] <= g["improved"], tail=g["upper5"] <= 0)
             for a, g in gaps.items()}
    # Counterfactual no-audit strategy pays nothing. The equal-fee version
    # remains in the main table even for policies that ignore every notice.
    savings = [b-a for a, b in zip(paired["dual"], paired["logs"], strict=True)]
    return dict(profiles=len(paired["dual"]), sampling=dict(sampling), replay_checks=audit_checks,
                digest=trace.hexdigest(), dual_minus=gaps, gates=gates,
                minus_uniform_at_realized_count={a: _risk(g) for a, g in same_moves.items()},
                bounded_minus_blind=_matched(paired["bounded"], paired["blind"]),
                veto_minus_blind=_matched(paired["veto"], paired["blind"]),
                valuation_clean=estimands(valuation[0]), valuation_perturbed=estimands(valuation[1]),
                fee_per_query=fee, break_even_price=fmean(savings)*m.T/m.CHECKS,
                dual_paid_minus_free_logs=_risk([fee-x for x in savings]),
                versus_silent={a: _risk([x+fee-.25 for x in v]) for a, v in paired.items()},
                perturbation={a: dict(c) for a, c in changed.items()},
                clean={a: t.report() for a, t in totals[False].items()},
                perturbed={a: t.report() for a, t in totals[True].items()})


def report(seeds=m.DEV, profiles=6):
    seeds = tuple(seeds)
    if (type(profiles) is not int or profiles <= 0 or not seeds
            or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds)
            or not (set(seeds) <= set(m.DEV) or set(seeds) <= set(m.FORMAL))):
        raise ValueError("invalid evaluation split")
    params = m.fit()
    results = {s: _scene(seeds, profiles, s, params) for s in m.SCENES}
    return dict(status="PARTIAL", release="BLOCKED", seeds=list(seeds), fit=list(m.FIT),
                profiles_per_seed=profiles, synthetic_only=True, model=params, scenes=results,
                all_gates=all(all(flags.values()) for s in results.values() for flags in s["gates"].values()))
