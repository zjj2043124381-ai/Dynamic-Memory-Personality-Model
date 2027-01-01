"""Synthetic R54 counterexamples. No training, external labels, or actual cost claims.

Run python -B -m research.round54.probes from the repository root.
All thresholds, fees and trajectories below are toy inputs, not the model lock.
"""
from fractions import Fraction as F
from itertools import product
from math import sqrt
from statistics import fmean, median, pvariance

from .exit_audit import minimax


def path(bits, reset=None, *, exit_at=None):
    """Score one path with an optional permanent return to a no-reset shadow.

    Settlement compares after the current prediction matures, before any new
    payment. Charge compares right after paying the fee for the next prediction.
    Neither intervention deletes past observations from the shadow.
    """
    if exit_at not in (None, 'charge', 'settlement'):
        raise ValueError('unknown exit clock')
    if reset not in (None, 'fast', 'slow') or not bits or set(bits) - {'0', '1'}:
        raise ValueError('need a binary string and one valid reset arm')
    f = s = fast = slow = F(1, 2)
    hits, loss, shadow = [], F(0), F(0)
    for t, y in enumerate(map(int, bits), 1):
        p = (f+s)/2
        loss += (p-y)**2
        shadow += ((fast+slow)/2-y)**2
        f, s = (f+4*y)/5, (4*s+y)/5
        fast, slow = (fast+4*y)/5, (4*slow+y)/5
        if exit_at == 'settlement' and loss > shadow:
            f, s, reset = fast, slow, None
        if reset and t < len(bits) and abs(p-y) >= F(65, 100):
            hits.append(t)
            loss += F(3, 1000)
            if exit_at == 'charge' and loss > shadow:
                f, s, reset = fast, slow, None
            elif reset == 'fast':
                f = F(1, 2)
            else:
                s = F(1, 2)
    return loss, hits


def enumerate_resets():
    """Exhaust all length-eight traces, retaining complementary worst cases."""
    ref = {''.join(xs): path(''.join(xs))[0] for xs in product('01', repeat=8)}
    results = {}
    for arm in ('fast', 'slow'):
        gap = {xs: path(xs, arm)[0]-v for xs, v in ref.items()}
        vals = list(gap.values())
        stopped = [path(xs, arm, exit_at='charge')[0]-v for xs, v in ref.items()]
        settled = [path(xs, arm, exit_at='settlement')[0]-v for xs, v in ref.items()]
        trial = dict(wins=sum(v < 0 for v in settled), ties=settled.count(0),
                     losses=sum(v > 0 for v in settled), mean=fmean(settled),
                     max=float(max(settled)))
        worst = max(vals)
        results[arm] = dict(wins=sum(v < 0 for v in vals), ties=vals.count(0),
                            losses=sum(v > 0 for v in vals), mean=fmean(vals),
                            variance=float(pvariance(vals)), max=float(worst),
                            paid_but_unused=sum(v > 0 for v in stopped),
                            immediate_stop_excess=fmean(stopped), after_settlement=trial,
                            worst=[xs for xs in ref if gap[xs] == worst])
    return results


def directions():
    """Enumerate pair profits for CC, CW, WC, WW. C means a correct direction.

    Move one percentage point toward eta. Use a fee of one ten-thousandth.
    Bounds vary the two wrong indicators' joint mass over its entire interval.
    """
    def action(b, eta):
        step = 1 if eta > b else -1
        right = int(step > 0)
        wrong = 100-eta if right else eta

        def net(y):
            return (100*y-b)**2 - (100*y-b-step)**2 - 1

        return F(wrong, 100), (net(right), net(1-right))

    rows = [action(20, 32), action(80, 68), action(60, 72), action(40, 28)]
    pairs = {}
    for i, j in product((0, 2), (1, 3)):
        (q, left), (r, right) = rows[i], rows[j]
        gains = [x+y for x, y in product(left, right)]

        def loss_probability(both):
            masses = (1-q-r+both, r-both, q-both, both)
            return sum(p for g, p in zip(gains, masses, strict=True) if g < 0)

        limits = (max(0, q+r-1), min(q, r))
        pairs[f'{i+1}{j+1}'] = dict(net_1e4=gains, any_wrong=float(q+r-q*r),
                                    loss_independent=float(loss_probability(q*r)),
                                    bounds=sorted(float(loss_probability(z)) for z in limits))
    return pairs


def dual():
    """Inclusive toy cap with p=.2+.6*lambda. R54's actual cap is strict."""
    low, high, fee = .41, .5, .0001
    p = minimax(low, high)
    domains = {}
    for cap in (.04, .045, .05):
        left = (1-sqrt((1-high)**2+cap-fee)-.2)/.6
        right = (sqrt(low**2+cap-fee)-.2)/.6
        domains[str(cap)] = [left, right] if left <= right else None
    return dict(critical=(p-.2)/.6, minimum=p**2-low**2+fee, intervals=domains,
                reset_worst=(1-.2)**2-(1-high)**2+fee)


def rotations():
    """Analytic tariff example. Check each bill but median CPU per phase."""
    phases = {}
    for phase, wall, cpu, other_wall, other_cpu in (
            ('service', 0, 0, 0, 0), ('cold', 12, 8, 8, 6)):
        # Times in centiseconds. Write volume and peak are hundredths of a GiB.
        def bills(values, extra, peak, write):
            return [(w+extra)*(100+peak)+100*write for w in values]

        a = bills([81, 84, 86], wall, 25, 2)
        b = bills([95, 95, 100], other_wall, 10, 1)
        gaps = [x-y for x, y in zip(a, b, strict=True)]
        left = median([68, 70, 80])+cpu
        right = median([68, 71, 72])+other_cpu
        phases[phase] = dict(gaps_1e4=gaps, cpu_cs=[left, right],
                             bills_ok=sum(g <= 0 for g in gaps),
                             omit_write_ok=sum(g <= 200 for g in gaps),
                             passed=max(gaps) <= 0 and left <= right)
    return phases


def transfer():
    """Compare equal-person, equal-school and repetition-weighted toy estimands."""
    schools = [[(-.012, 100)]*3+[(.020, 5)], [(.012, 5)]*2]
    people = [d for school in schools for d, _ in school]
    events = [d for school in schools for d, n in school for _ in range(n)]

    def tail20(v):
        k, j = divmod(len(v), 5)
        desc = sorted(v, reverse=True)
        return (5*sum(desc[:k])+j*desc[k])/len(v)

    return dict(events=fmean(events), people=fmean(people),
                schools=fmean(fmean(d for d, _ in school) for school in schools),
                event_tail20=tail20(events), person_tail20=tail20(people))


if __name__ == '__main__':
    import json
    print(json.dumps(dict(status='PARTIAL', release='BLOCKED', synthetic=True,
                          reset=enumerate_resets(), directions=directions(), dual=dual(),
                          tariff=rotations(), transfer=transfer()), indent=2))
