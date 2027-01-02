"""R79 evaluation. First-move matched. Formal simulation is explicitly opt-in."""
from collections import Counter, defaultdict
from hashlib import sha256
from functools import lru_cache
from math import comb
from math import fsum
from statistics import fmean
from . import options as o, replay


@lru_cache(maxsize=2048)
def occupancy(n, k, starts):
    """Marginal inclusion counts over feasible schedules with fixed starts.

    The first action is mandatory. prefix[(paid, runs, last)] counts
    paths ending at the current step. A positive endpoint admits any
    number of extensions to its active run, then each future run and
    preceding zero gap has minimum length one. The trailing gap may be
    empty. Independent stars-and-bars counts give the suffix weight.
    """
    o.require(1 <= starts <= k <= n and starts <= n-k+1)
    total = comb(k-1, starts-1)*comb(n-k, starts-1)
    seen = [total]
    prefix = {(1, 1, True):1}
    for i in range(1, n):
        extended = Counter()
        here = 0
        for (used, runs, last), ways in prefix.items():
            if i-used < n-k:
                extended[used, runs, False] += ways
            if used < k and (last or runs < starts):
                r = runs+int(not last)
                extended[used+1, r, True] += ways
                more = starts-r
                here += ways*comb(k-used-1, more)*comb(n-k-(i-used), more)
        seen.append(here)
        prefix = extended
    o.require(sum(seen) == total*k and
              sum(m for (a,b,_),m in prefix.items() if a == k and b == starts) == total)
    return tuple(seen), total


def equal(raw, acts):
    """Two retrospective uniform placebos on the same person and dose.

    Conditional on k extra reads out of m remaining opportunities, the
    expected number of new starts is k(m-k)/m. Conditioning also on starts
    preserves fees exactly on every feasible path. Neither is online.
    """
    if len(raw) < 2:
        return raw[0]-300 if raw else 0., raw[0]-300 if raw else 0.
    m = len(raw)-1
    k = sum(a.enabled for a in acts)-1
    restarts = sum(a.start for a in acts)-1
    gross = raw[0]+k*sum(raw[1:])/m
    fixed_fee = 300+200*k
    counts, total = occupancy(m+1, k+1, 1+restarts)
    same = sum(x*w for x,w in zip(raw, counts, strict=True))/total
    return gross-fixed_fee-100*k*(m-k)/m, same-fixed_fee-100*restarts


def _tail(values):
    order = sorted(values)
    n = len(order)
    return -fsum(x*min(20, n-20*i) for i,x in enumerate(order[:(n+19)//20]))/n


def _summary(gaps):
    return (dict(n=len(gaps), improvement=fmean(gaps), harm=sum(x < -1.e-10 for x in gaps),
                 paired_tail5=_tail(gaps), worst=-min(gaps)) if gaps else dict(n=0))


def _residual(cases, model, penalty, width):
    data = defaultdict(Counter)
    values, prices = defaultdict(list), defaultdict(list)
    cohorts, short = defaultdict(list), defaultdict(list)
    counts = Counter()
    calibration = defaultdict(Counter)
    distribution = defaultdict(Counter)
    expected_bins = defaultdict(lambda:[0.]*11)
    observed_bins = defaultdict(lambda:[0]*11)
    curve = sha256()
    for case in cases:
        choices = {a:tuple(o.run(case, model, a, penalty)) for a in o.ARMS}
        raw, visible = replay.check(model, case, choices, penalty)
        curve.update(repr((case, tuple(choices.values()))).encode())
        n = case.total
        counts.update(people=1, queries=n, opportunities=len(raw), short=int(case.short),
                      eligible=int(bool(raw)), no_opportunity=int(not raw),
                      repeated=len(raw)-len({e.source for e in case.inputs}))
        active = choices["value"]
        # Copying an alias into the same belief table adds apparent support.
        naive = tuple(o.run(case, model, "value", penalty, dedupe=False))
        replay.check(model, case, {"value":naive}, penalty, dedupe=False)
        result = {a:o.total(case, seq)/n for a, seq in choices.items()}
        result["repeat_vote"] = o.total(case, naive)/n
        retro, fixed_price = equal(raw, active)
        result["same_count"], result["price_matched"] = retro/n, fixed_price/n
        result["base"] = 0.
        for key, v in result.items():
            gap = result["value"]-v
            values[key].append(gap)
            if case.short:
                short[key].append(gap)
        cohorts[case.regime].append(result["value"]-result["first_stop"])
        for name, seq in choices.items():
            data[name].update(moves=sum(a.enabled for a in seq), starts=sum(a.start for a in seq),
                              unsupported=sum(not a.supported for a in seq[1:]),
                              recoveries=sum(a.start for a in seq[1:]),
                              stops=sum(a.enabled and not b.enabled for a, b in zip(seq, seq[1:])))
            prices[name].append((o.total(case, seq, 0)/n, result[name], o.total(case, seq, 4)/n))

        actual = 0
        for i in range(1, len(active)):
            step, last = active[i], active[i-1].enabled
            if last:
                actual += raw[i-1]-o.FEE-o.START*active[i-1].start
            counts.update(decisions=1, settled_debt=int(step.settled_debt>0),
                          fee_only_debt=int(not step.settled_debt and step.debt>0),
                          pending_false_deficit=int(actual>=0 and step.debt>0),
                          pending_missed_deficit=int(actual<0 and not step.debt))
            if not step.supported:
                continue
            mode = "continue" if last else "recover"
            for h in o.HORIZONS:
                target = replay.label(raw, i, h, last)
                fit = model[0][visible[i][0], last, h]
                for action, (dist, y) in enumerate(zip(fit, target, strict=True)):
                    key = f"{mode}_{h}_" + ("use", "stop", "wait")[action]
                    avg, risk, severity, hist = dist
                    stats = distribution[key]
                    support = sum(hist)
                    for b, count in enumerate(hist):
                        expected_bins[key][b] += count/support
                    observed_bins[key][sum(y >= bound for bound in o.BINS)] += 1
                    stats.update(n=1, predicted=avg, realized=y, harm=int(y<0),
                                 expected_harm=risk, severity=max(0,-y), estimated_severity=severity,
                                 squared_error=(avg-y)**2, brier_harm=(risk-int(y<0))**2)
                if h == 4 and step.settled_debt > 0:
                    # Only payments attached to actually reported labels.
                    amount = step.settled_debt
                    band = "small" if amount <= 8000 else "medium" if amount <= 32000 else "large"
                    point = calibration[f"{mode}_{band}"]
                    point.update(n=1, eligible=int(step.enabled), helped=int(target[0]>0),
                                 repaid=int(target[0]>=amount),
                                 positive_not_repaid=int(0<target[0]<amount),
                                 mean_offer_mass=fit[0][0], realized_mass=target[0])
                if h == 4 and step.debt > 0:
                    counts.update(in_debt=1, helped_not_repaid=int(0 < target[0] < step.debt),
                                  repaid=int(target[0] >= step.debt), hurt=int(target[0] < 0),
                                  failed_despite_predicted_repair=int(fit[0][0]>=step.debt>target[0]),
                                  forecast_positive_below_debt=int(0 < fit[0][0] < step.debt))
    return dict(counts=dict(counts), trajectory=curve.hexdigest(),
                simultaneous=_bands(values, width) if width else None,
                settled={k:dict(v) for k, v in calibration.items()},
                operations={k:dict(v) for k, v in data.items()},
                paired={k:_summary(v) for k, v in values.items() if k != "value"},
                short={k:_summary(v) for k, v in short.items() if k != "value"},
                gain_over_first={k:_summary(v) for k, v in cohorts.items()},
                prices={k:[fmean(col) for col in zip(*v)] for k,v in prices.items()},
                boundaries=list(o.BINS), distributions={k:dict(v, forecast=expected_bins[k],
                   observed=observed_bins[k]) for k, v in distribution.items()})


def _bands(values, width):
    """Common additive one-sided bands resampling whole simulation seeds.

    Within-seed paths share signs and response uniforms. Two development
    seeds cannot support inference. No clustering claim for human data.
    """
    from random import Random
    o.require(bool(values) and width > 0)
    n = len(next(iter(values.values())))//width
    o.require(all(n*width == len(v) for v in values.values()))
    if n < 10:
        return dict(blocked=True, seeds=n)
    groups = {name: [fmean(v[i:i+width]) for i in range(0, len(v), width)]
              for name, v in values.items() if name != "value"}
    averages = {name:fmean(x) for name, x in groups.items()}
    gen = Random(79079)
    deviations = []
    for j in range(2000):
        index = gen.choices(range(n), k=n)
        deviations.append(max(fmean(g[i] for i in index)-averages[a] for a, g in groups.items()))
    offset = max(0., sorted(deviations)[1899])
    return dict(seeds=n, blocked=False, level=.95, common_width=offset,
                lower={name:x-offset for name, x in averages.items()})


def experiment(train, calibration, test, *, cluster_width=None):
    model = o.fit(train)
    replay.check_fit(train, model)
    penalty = o.calibrate(model, calibration)
    return dict(status="PARTIAL", release="BLOCKED", process_cost="BLOCKED", penalty=penalty,
                fitted_states=len(model[1])//2, unit="micro-Brier",
                train=len(train), calibration=len(calibration), **_residual(test, model, penalty, cluster_width))


def report(*, fresh=False):
    o.require(type(fresh) is bool)
    def all_cases(seeds):
        return tuple(c for seed in seeds for c in o.panel(seed))
    selected = o.FRESH if fresh else o.CHECK
    result = experiment(all_cases(o.TRAIN), all_cases(o.CAL), all_cases(selected), cluster_width=72)
    result.update(seeds=list(selected), scope="paired synthetic streams only")
    return result
