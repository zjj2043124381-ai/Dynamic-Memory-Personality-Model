"""R54 supplementary diagnostics. Keep person paths in memory only."""
from collections import Counter, defaultdict
from math import fsum, isfinite
from statistics import fmean

from dmpm import reset_memory as m


def minimax(b, h):
    """Equalize worst Brier regret for y=0 (low anchor) and y=1 (high)."""
    low, high = sorted((b, h))
    return high - (high**2-low**2)/2


def win_interval(p, b, h, fee=m.FEE):
    """Bounds for a single outcome probability to beat both anchors in expectation.

    An internal endpoint is strict. Use the two inequalities directly at 0 or 1.
    This exploratory criterion differs from the registered worst-outcome cap.
    """
    if not all(0 <= v <= 1 for v in (p, b, h)) or not isfinite(fee) or fee < 0:
        raise ValueError('invalid probability or fee')
    lower, upper = 0., 1.
    for anchor in (b, h):
        step = p-anchor
        if not step:
            return None
        threshold = (p+anchor)/2+fee/(2*step)
        if step > 0:
            lower = max(lower, threshold)
        else:
            upper = min(upper, threshold)
    return (lower, upper) if lower < upper-1e-14 else None


def gain(b, s, label):
    """Observed upside relative to base. A missing target still incurs a fee."""
    return (0. if label is None else 2*m.DOSE*s*(label-b)-m.DOSE**2)-m.FEE


def bucket(values):
    def mean(x):
        return fmean(x) if x else None

    known = [(g, e, b, y) for g, e, b, y in values if y is not None]
    n = len(known)
    positive = [g for g, *_ in known if g > 0]
    negative = [-g for g, *_ in known if g < 0]
    return dict(total=len(values), observed=n, helpful=len(positive),
                helped_by=mean(positive), harmed_by=mean(negative),
                per_observed=mean([g for g, *_ in known]),
                forecast=mean([e for _, e, *_ in known]),
                mean_base=mean([b for _, _, b, _ in known]),
                positive_rate=mean([y for *_, y in known]),
                total_gain_charging_unseen=fsum(g for g, *_ in values))


def analyze(rows, model):
    from .evaluate import feasible, mean, summaries

    count = Counter()
    entry = defaultdict(list)
    gain_by = defaultdict(lambda: defaultdict(list))
    repair_distances = []
    scores = Counter()
    val, path, signed = defaultdict(list), defaultdict(list), defaultdict(list)
    repair_only, repair_all, base, half, dyn = [], [], [], [], []
    follow_fee, follow_raw, follow_gaps = [], [], []
    by_length = defaultdict(list)
    for block, row in rows:
        traces = {k: m.stream(row, k, model)
                  for k in ('dynamic', 'persist', 'reset', 'base', 'half')}
        n = sum(v is not None for v in row[1:])
        entry[str(n)].append(row[0])
        scores[block] += int(n > 0)
        total = Counter()
        for t, (p, s) in enumerate(traces['dynamic']):
            b, h = (traces[k][t][0] for k in ('base', 'half'))
            r = traces['persist'][t][1]
            y = None if row[t+1] is None else int(row[t+1] >= .5)
            if s and (s != r or not m.safe(b, h, s)):
                raise ValueError('unmatched path')
            unsafe = not s and m.risk(b, h, 0) >= m.CAP
            midpoint = minimax(b, h)
            can = max(m.risk(midpoint, b), m.risk(midpoint, h)) < m.CAP
            if can != feasible(b, h):
                raise ValueError('inconsistent minimax interval')
            if unsafe:
                count['unsafe'] += 1
                count['repairable' if can else 'irreducible'] += 1
                count['without_label'] += int(y is None)
                count['free_infeasible'] += int(max(m.risk(midpoint, b, 0), m.risk(midpoint, h, 0)) >= m.CAP)
                if can:
                    count['bridge_both_positive_possible'] += int(win_interval(midpoint, b, h) is not None)
                    count['repair_missing_target'] += int(y is None)
                    count['repair_missing_input'] += int(row[t] is None)
                for k in (-1, 1):
                    if m.safe(b, h, k):
                        count['at_fixed_dose'] += 1
                        both = win_interval(b+k*m.DOSE, b, h) is not None
                        count['dose_both_positive_possible'] += int(both)
                        if t and row[t] is not None and traces['dynamic'][t-1][1] == k:
                            repair_distances.append(abs(b-h))
                            count['same_sign_reachable'] += 1
                            count['same_sign_both_positive_possible'] += int(both)
            for key, q, paid in [('base', b, False), ('half', h, False), ('dynamic', p, bool(s)),
                                 ('only', midpoint if unsafe and can else p, bool(s or (unsafe and can))),
                                 ('all', midpoint if unsafe else p, bool(s or unsafe))]:
                total[key] += (0. if y is None else (q-y)**2)+paid*m.FEE
            if not t:
                continue
            old = traces['dynamic'][t-1][1]
            if r and not s:
                # Persistence can still act after an old valuation exit.
                key = 'at_value_stop' if old else 'after_value_stop'
                path[key].append(gain(b, r, y))
            if s and y is not None:
                gain_by['up' if s > 0 else 'down'][block].append(gain(b, s, y))
            if s:
                total['moves'] += 1
                total['raw_gain'] += gain(b, s, y)+m.FEE
            if not old or row[t] is None or not m.safe(b, h, old):
                continue
            key = ('retain' if s else 'exit')+('_up' if old == 1 else '_down')
            expected = m.offers(model, b, m.features(row[:t+1]))[int(old == 1)]
            val[key].append((gain(b, old, y), expected, b, y))
            if s and m.safe(b, h, -s):
                # Counterfactual dose, clock, pupil and fee are identical.
                signed[key].append(None if y is None else gain(b, s, y)-gain(b, -s, y))
        if n:
            for key, arr in [('base', base), ('half', half), ('dynamic', dyn),
                             ('only', repair_only), ('all', repair_all)]:
                arr.append(total[key]/n)
            follow_fee.append(total['moves']/n)
            follow_raw.append(total['raw_gain']/n)
            d = (m.FEE*total['moves']-total['raw_gain'])/n
            follow_gaps.append(d)
            by_length[n].append(d)

    def contrast(a, b):
        gap = [x-y for x, y in zip(a, b, strict=True)]
        return dict(harmed=sum(d > 1e-14 for d in gap), improved=sum(d < -1e-14 for d in gap),
                    paired=summaries(gap))

    def report(values):
        return dict(charged=summaries(values),
                    versus={k: contrast(values, v) for k, v in
                            [('base', base), ('half', half), ('dynamic', dyn)]})

    site = {}
    for k, mapping in gain_by.items():
        all_net = fsum(fsum(g) for g in mapping.values())
        n = sum(map(len, mapping.values()))
        delete_one = [(all_net-fsum(g))/(n-len(g)) for g in mapping.values() if len(g)<n]
        site[k] = dict(systems=len(mapping), equal_system=fmean(map(fmean, mapping.values())),
                       omission_range=[min(delete_one), max(delete_one)] if delete_one else None)
    return dict(status='PARTIAL', release='BLOCKED', scope='supplementary, fixed STAR paths',
                eligible={k: bucket(v) for k, v in val.items()},
                entry_by_observations={k: dict(n=len(v), mean_baseline=fmean(v)) for k, v in entry.items()},
                largest_scored_system_share=max(scores.values())/sum(scores.values()),
                observed_continuation=site,
                same_sign_anchor_gaps=([min(repair_distances), max(repair_distances)]
                                       if repair_distances else None),
                against_opposite_sign={k: dict(n=len(v), scored=len(v)-v.count(None),
                                                mean_gain=mean([x for x in v if x is not None]))
                                       for k, v in signed.items()},
                missed_path={k: dict(n=len(v), total_gain=fsum(v)) for k, v in path.items()},
                versus_reset=dict(raw_gain=fmean(follow_raw), extra_price_weight=fmean(follow_fee),
                                  net_loss=fmean(follow_gaps),
                                  break_even_fee=fsum(follow_raw)/fsum(follow_fee) if any(follow_fee) else None,
                                  by_observed={str(k): dict(n=len(v), mean=fmean(v),
                                                            harmed=sum(x > 1e-14 for x in v))
                                               for k, v in by_length.items()}),
                fallback=dict(counts=dict(count), feasible_only=report(repair_only),
                              all_unsafe=report(repair_all)))
