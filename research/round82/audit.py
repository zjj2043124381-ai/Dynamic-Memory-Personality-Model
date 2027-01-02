"""Explicit estimands for R82. True payoffs are used only for auditing.

The target path is fixed before the evaluation log and blind audit are
revealed. This is partial observation of decisions, not adaptive treatment
assignment with downstream outcome effects. All values in micro-Brier.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum, sqrt
from statistics import fmean

from dmpm.activation_cost import encode
from . import engine as e


def estimates(profile, path):
    """Gain against free inaction. Subtract known fees outside IPW terms.

    Every target has a public decision flag. When no change was made its
    incremental payoff is zero. Log draws and audit are never shown to the
    serving model. The synthetic truth also recovers the sign of harm.
    """
    n = len(path)
    sums = Counter()
    for b, (block, a) in enumerate(zip(profile.blocks, path, strict=True)):
        unique = len(set(block.logged))
        sums.update(repeated=len(block.logged)-unique, distinct=unique,
                    overlap=int(block.probe in block.logged), fees=e.ACTIVE+e.AUDIT,
                    pending_audits=int(12*b+11+25 > 12*n-1))
        if a.target is None:
            continue
        j = a.target
        sums.update(fees=e.USE, interventions=1)
        value = e.DOSE if block.outcomes[j] else -e.DOSE
        pred = e.DOSE*(2*a.forecast-1)
        m = block.logged.count(j)
        seen, sampled = int(m > 0), int(block.probe == j)
        join = max(seen, sampled)
        chance = block.nominal[j]
        phi = profile.probability
        inside, nominal, union = e.access(phi, chance)
        _, exact, oracle_union = e.access(phi, block.actual[j])
        # All three single-event quantities are computed before any
        # truncation. A zero-probability stratum invalidates log-only totals.
        sums.update(logged_switch=seen, audited_switch=sampled, covered_switch=join,
                    target=value, forecast=pred, observation=seen*value,
                    unseen=(1-seen)*e.DOSE, selected_ht=seen*value/inside,
                    wrong_population=seen*value/inside,
                    uniform_audit=sampled*e.SLOTS*value,
                    audit_aug=pred+sampled*e.SLOTS*(value-pred),
                    declared_union=join*value/union,
                    declared_aug=pred+join*(value-pred)/union,
                    exact_union=join*value/oracle_union,
                    misuse=int(value < 0)*e.DOSE)
        # Complete the missing residuals only. Condition on realized logs,
        # even if selection used the hidden response. Audit is independent.
        contribution = value if seen else pred+sampled*e.SLOTS*(value-pred)
        sums["revealed"] += join*value
        sums["hidden"] += (1-join)*e.DOSE
        sums["residual_audit"] += contribution
        if 12*b+11+25 <= 12*n-1:
            sums.update(settled_truth=value, settled_estimate=contribution, settled_fees=e.USE)
        elif seen:
            sums["known_late"] += value
        else:
            sums["unknown_late"] += e.DOSE
        sums["zero_fill_audit"] += value if seen else sampled*e.SLOTS*value
        if phi:
            sums.update(log_ht=seen*value/nominal, oracle_log=seen*value/exact,
                        draw_hh=m*value/(phi*e.DRAWS*chance),
                        misspecified_person=seen*value/(.5*inside),
                        misspecified_draw=seen*value/(phi*chance),
                        duplicate_count=m*value/nominal)
    sums["zero_support"] = int(profile.probability == 0)
    sums["settled_fees"] += (n-sums["pending_audits"])*(e.AUDIT+e.ACTIVE)
    return sums


POP = ("target", "forecast", "wrong_population",
       "uniform_audit", "audit_aug", "declared_union", "declared_aug",
       "exact_union", "residual_audit", "zero_fill_audit")
LOG = ("log_ht", "oracle_log", "draw_hh", "misspecified_draw", "duplicate_count", "misspecified_person")


def policy_value(rows):
    """Per-decision net value and separate screened-frame target."""
    sums = Counter()
    invited = Counter()
    screened = 0
    for enrollment, values in rows:
        sums.update(values)
        if enrollment:
            invited.update(values)
            screened += 1
    denom = e.BLOCKS*e.SLOTS*len(rows)
    conditional_n = e.BLOCKS*e.SLOTS*screened
    output = {k: (sums[k]-sums["fees"])/denom for k in POP}
    for k in LOG:
        output[k] = None if sums["zero_support"] else (sums[k]-sums["fees"])/denom
    settled_n = denom-sums["pending_audits"]*e.SLOTS
    early = sums["settled_estimate"]+sums["known_late"]-sums["fees"]
    def endpoints(visible, width):
        tables = [risk([v["fees"]-v[visible]+sgn*v[width] for _, v in rows]) for sgn in (-1, 1)]
        return {name: [edge[name] for edge in tables] for name in ("harmed", "paired5", "worst")}
    return dict(values=output, admitted=screened, profiles=len(rows),
                identified_log=endpoints("observation", "unseen"),
                identified_union=endpoints("revealed", "hidden"),
                settled_target=(sums["settled_truth"]-sums["settled_fees"])/settled_n,
                settled_estimate=(sums["settled_estimate"]-sums["settled_fees"])/settled_n,
                unresolved_envelope=[(early+t*sums["unknown_late"])/denom for t in (-1, 1)],
                actual_conditional=(invited["target"]-invited["fees"])/conditional_n if screened else None,
                declared_conditional=(invited["selected_ht"]-invited["fees"])/conditional_n if screened else None,
                bounds=[(sums["observation"]+s*sums["unseen"]-sums["fees"])/denom for s in (-1, 1)],
                zero_support=sums["zero_support"], misuse_per_slot=sums["misuse"]/denom,
                counts={k: sums[k] for k in ("interventions", "repeated", "distinct", "overlap",
                        "logged_switch", "audited_switch", "covered_switch", "pending_audits", "fees")})


def sampling_stability(seeds):
    """Descriptive variability of each seed-level estimate. No iid event SE."""
    out = {}
    for key in POP+LOG:
        diffs = []
        for row in seeds:
            estimates = row["values"]
            if estimates[key] is not None:
                diffs.append((estimates[key], estimates["target"]))
        if diffs:
            out[key] = dict(seeds=len(diffs), error=fmean(x-y for x, y in diffs),
                            rmse=sqrt(fmean((x-y)**2 for x, y in diffs)),
                            wrong_sign=sum((x > 0) != (y > 0) for x, y in diffs))
    return out


def risk(xs):
    """Per-profile totals in micro-Brier first, then normalize per target."""
    n = len(xs)
    ordered = sorted(xs, reverse=True)
    size = e.BLOCKS*e.SLOTS
    return dict(profiles=n, mean=fmean(xs)/size, harmed=sum(x > 0 for x in xs),
                helped=sum(x < 0 for x in xs), worst=ordered[0]/size,
                paired5=fsum(x*min(20, n-20*i) for i, x in enumerate(ordered[:(n+19)//20]))/(n*size))


def summarize(ledgers):
    counts = Counter()
    for x in ledgers:
        counts.update(x)
    summary = risk([x["total"] for x in ledgers])
    return dict(risk=summary, max_prefix=max(x["worst_prefix"] for x in ledgers),
                max_reserve=max(x["reserved"] for x in ledgers),
                count={k: counts[k] for k in ("right", "wrong", "orders", "resolved", "fee_only", "distress",
                       "no_later_slots", "no_favorable_slot", "fully_repayable",
                       "certificate_repayable", "fresh_certificate_repayable", "recovered", "transient_recovery")})


def one_scene(seeds, profiles, scene):
    from .replay import check
    observations, by_seed = [], []
    ledgers, active = defaultdict(list), defaultdict(list)
    digest = sha256()
    confirmed = 0
    timing, volume = [], []
    for seed in seeds:
        sample = []
        for person in range(profiles):
            p = e.fixture(seed, person, scene)
            for arm in e.ARMS:
                actions = e.play(p, arm)
                ledger = e.loss(p, actions)
                digest.update(encode([[r.slot, r.target, r.arrived, r.pending] for r in actions]))
                ledgers[arm].append(ledger)
                if person < 2:
                    confirmed += check(p, arm, actions, ledger)
                active[arm].append([r.target for r in actions])
                if arm == "adaptive":
                    agg = estimates(p, actions)
                    if agg["target"]-agg["fees"] != -ledger["total"]:
                        raise ArithmeticError("value and loss disagree")
                    sample.append((p.enrolled, agg))
                    # Exact expected benchmark for the same realized moves,
                    # never given to an online decision or to off-policy fits.
                    x = [e.DOSE*(2*sum(w.outcomes)-e.SLOTS) for w in p.blocks]
                    use = sum(a.target is not None for a in actions)
                    signed = sum(v for v, a in zip(x, actions, strict=True) if a.target is not None)
                    timing.append(signed/e.SLOTS-agg["target"])
                    volume.append(use*sum(x)/(e.SLOTS*e.BLOCKS)-agg["target"])
        by_seed.append(policy_value(sample))
        observations.extend(sample)
    def compare(a, b):
        return risk([x["total"]-y["total"] for x, y in zip(a, b, strict=True)])
    ref = ledgers["adaptive"]
    profile_risk = {a: summarize(v) for a, v in ledgers.items()}
    gaps = {arm: compare(ref, rows) for arm, rows in ledgers.items() if arm != "adaptive"}
    gates = {}
    for arm, pair in gaps.items():
        primary, comparator = (profile_risk[k]["risk"] for k in ("adaptive", arm))
        gates[arm] = dict(mean=pair["mean"] < 0, harm=primary["harmed"] <= comparator["harmed"],
                          tail=primary["paired5"] <= comparator["paired5"], paired=pair["paired5"] <= 0)
    return dict(arms=profile_risk, adaptive_minus=gaps, gates=gates,
                fingerprint=digest.hexdigest(), replay_blocks=confirmed,
                minus_random_same_blocks=risk(timing), minus_random_same_volume=risk(volume),
                estimates=policy_value(observations), stability=sampling_stability(by_seed),
                groups={g: dict(estimates=policy_value(observations[i::2]),
                                arms={a: summarize(u[i::2]) for a, u in ledgers.items()})
                        for i, g in enumerate(("strong", "weak"))},
                action_disagreement={a: sum(x != y for lhs, rhs in zip(active["adaptive"], v, strict=True)
                                           for x, y in zip(lhs, rhs, strict=True))
                                     for a, v in active.items() if a != "adaptive"})


def report(seeds=e.DEV, profiles=16):
    seeds = tuple(seeds)
    if (not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds)
            or not (set(seeds) <= set(e.DEV) or set(seeds) <= set(e.FORMAL))
            or type(profiles) is not int or profiles < 2 or profiles % 2):
        raise ValueError("invalid split")
    results = {s: one_scene(seeds, profiles, s) for s in e.SCENES}
    from .replay import exact
    return dict(synthetic=True, seeds=list(seeds), profiles_per_seed=profiles, exact=exact(),
                blocks=e.BLOCKS, targets=e.SLOTS, status="PARTIAL", release="BLOCKED",
                strict_process_cost=False, results=results, all_gates=all(
                    all(flag.values()) for r in results.values() for flag in r["gates"].values()))
