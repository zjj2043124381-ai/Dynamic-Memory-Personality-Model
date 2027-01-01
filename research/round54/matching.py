"""Post hoc R54 selection checks. Run python -B -m research.round54.matching ../star.csv.

No forecast changes the observations. Use only linear expectations, never a
tail or harm probability computed on averaged predictions. System-specific
rates are fitted to the opened panel. These are random allocation controls,
not prospective validation, actual resource bills or changes to the lock.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from math import fsum
from pathlib import Path

from dmpm import stop_memory as engine
from dmpm.reset_memory import DOSE, FEE
from . import independent, shadow

HERE = Path(__file__).parent


@dataclass(frozen=True)
class Opportunity:
    system: int
    wave: int
    sign: int
    labels: int
    chosen: bool
    gross: float       # actual Brier reduction, zero if target absent

    def net(self):
        return (self.gross-FEE)/self.labels


def conditional(entries, scored, match_count=False):
    """Keep the real risk set at each wave. No trajectory is resampled here."""
    cells = defaultdict(list)
    for e in entries:
        cells[e.system, e.wave, e.sign, e.labels if match_count else None].append(e)
    selected = mixed = 0
    observed, expected, price, random_price = [], [], [], []
    for group in cells.values():
        k = sum(e.chosen for e in group)
        selected += k
        mixed += 0 < k < len(group)
        rate = k/len(group)
        observed.extend(e.net() for e in group if e.chosen)
        expected.extend(rate*e.net() for e in group)
        price.extend(FEE/e.labels for e in group if e.chosen)
        random_price.extend(rate*FEE/e.labels for e in group)
    return dict(eligible=len(entries), retained=selected, mixed=mixed,
                actual_gain=fsum(observed)/scored, uniform_gain=fsum(expected)/scored,
                advantage=(fsum(observed)-fsum(expected))/scored,
                actual_fee=fsum(price)/scored, uniform_fee=fsum(random_price)/scored)


def _marginals(n, m, k, h, survivors):
    """n eligible for first continuation, m also eligible for the second.

    Shadow takes k at the first continuation. Of those, survivors are eligible
    for the next continuation and h are chosen. No re-entry on any path.
    Return (first outside m, first within m, unconditional second within m).
    """
    if not (0 < n and 0 <= m <= n and 0 <= k <= n and
            0 <= h <= survivors <= min(m, k) and k-survivors <= n-m):
        raise ValueError('impossible nested counts')
    p = k/n
    q = h/survivors if survivors else 0.   # empty observed stratum stops
    # A common first rate can leave insufficient mass to match h at step two.
    corrected = min(p, h/m) if m else 0.
    # Uniform over all nested pairs: first reserve h of m for both steps,
    # then sample the remaining k-h out of n-h. Uses future eligibility.
    rest = (k-h)/(n-h) if h < n else 0.
    reserve = h/m if m else 0.
    return dict(observed_rates=(p, p, p*q), clipped_rebalance=(p, p, corrected),
                uniform_nested=(rest, reserve+(1-reserve)*rest, reserve))


def paths(pairs, scored, base, match_count=False):
    """Analytic recursion. Each pair is first opportunity and optional second."""
    groups = defaultdict(list)
    for a, b in pairs:
        if b is not None and (b.chosen and not a.chosen or
                (a.system, a.sign, a.labels) != (b.system, b.sign, b.labels)):
            raise ValueError('restart or stratum drift')
        groups[a.system, a.sign, a.labels if match_count else None].append((a, b))
    draws = defaultdict(list)
    empty = no_second = infeasible = 0
    shortfall = unsupported = 0.
    for group in groups.values():
        n = len(group)
        m = sum(b is not None for _, b in group)
        k = sum(a.chosen for a, _ in group)
        h = sum(b.chosen for _, b in group if b is not None)
        survivors = sum(a.chosen for a, b in group if b is not None)
        rates = _marginals(n, m, k, h, survivors)
        no_second += not m
        empty += m > 0 and not survivors
        if not survivors:
            unsupported += m*k/n
        infeasible += h*n > k*m
        shortfall += max(0., h-m*k/n)
        for a, b in group:
            draws['actual'].append((a, int(a.chosen)))
            if b is not None:
                draws['actual'].append((b, int(b.chosen)))
            for key, (outside, inside, later) in rates.items():
                draws[key].append((a, inside if b is not None else outside))
                if b is not None:
                    draws[key].append((b, later))
    result = {}
    for key, terms in draws.items():
        by_wave = [fsum(p for e, p in terms if e.wave == w) for w in (1, 2)]
        gain = fsum(e.net()*p for e, p in terms)/scored
        result[key] = dict(by_wave=by_wave, actions=fsum(by_wave),
                           action_fee_total=fsum(by_wave)*FEE,
                           fee_in_person_mean=fsum(p*FEE/e.labels for e, p in terms)/scored,
                           gain_over_base=gain, charged_mean=base-gain)
    return dict(groups=len(groups), no_second_support=no_second,
                empty_second_risk_sets=empty, missing_rate_expected_exposure=unsupported,
                infeasible_rebalances=infeasible, unmet_actions=shortfall, controls=result)


def support(gains):
    """Check all discounts d in [0,1] without a grid.

    Given net signed gains a,b, compare b > 0 to (b+d*a)/(1+d) > 0.
    The numerator is affine, so a difference exists exactly when the
    endpoint d=1 differs. At an exact zero the bit is off, not positive.
    """
    cuts = [abs(b/a) for a, b in gains if a*b < 0]
    return dict(pupils=len(gains), opposite_nonzero=len(cuts),
                minimum_crossing=min(cuts, default=None),
                half_disagreements=sum((b > 0) != (b+.5*a > 0) for a, b in gains),
                any_discount_disagreements=sum((b > 0) != (b+a > 0) for a, b in gains),
                min_abs_endpoint_margin=min((min(abs(b), abs(a+b)) for a, b in gains),
                                            default=None))


def study(rows, model, report):
    signals = {k: [] for k in ('both_observed', 'persist', 'dynamic')}
    entries = {k: [] for k in ('dynamic', 'agree', 'dual')}
    pairs = []
    scored = 0
    for group, row in rows:
        n = sum(x is not None for x in row[1:])
        scored += n > 0
        arms = {k: engine.stream(row, k, model) for k in (*entries, 'base', 'persist')}
        if not arms['dynamic'][0][1]:
            raise ValueError('all-start support required')
        # Only outcomes 1 and 2 have matured when forecasting grade 3.
        # On the unrestricted set replay the original sign hypothetically,
        # even if a later safety or value decision had already vetoed it.
        if None not in row[1:3]:
            d = arms['dynamic'][0][1]
            gains = tuple(2*DOSE*d*(int(row[j+1] >= .5)-arms['base'][j][0])
                          -(DOSE**2+FEE) for j in (0, 1))
            signals['both_observed'].append(gains)
            for arm in ('persist', 'dynamic'):
                if arms[arm][2][1] == d:
                    signals[arm].append(gains)
        virtual = shadow.stream(row, 'shadow', model)
        if (virtual[0][1] or abs(virtual[0][0]-arms['base'][0][0]) > 1e-14
                or virtual[1:] != arms['agree'][1:]):
            raise ValueError('shadow identity')
        available = []
        for t in (1, 2):
            y = row[t+1]
            b = arms['base'][t][0]
            for k in entries:
                sign = arms['persist' if k == 'dynamic' else 'dynamic'][t][1]
                if not sign:
                    continue
                if not n or row[t] is None:
                    raise ValueError('missing feedback')
                gross = 0. if y is None else 2*DOSE*sign*(int(y >= .5)-b)-DOSE**2
                e = Opportunity(group, t, sign, n, bool(arms[k][t][1]), gross)
                if arms[k][t-1][1]:
                    entries[k].append(e)
                if k == 'agree':
                    available.append(e)
        if available:
            if available[0].wave != 1:
                raise ValueError('unexpected re-entry')
            pairs.append((available[0], available[1] if len(available) == 2 else None))
    ref = report['arms']
    base = ref['base']['charged']['mean']
    one = {}
    by_wave = {}
    for k, terms in entries.items():
        one[k] = dict(observed_sets=conditional(terms, scored),
                      also_future_count=conditional(terms, scored, True))
        # Divide by the original number of scored pupils, not by recipients.
        # Each contribution is additive on the same scale as the full panel.
        by_wave[k] = {}
        for name, extra in [('observed_sets', False), ('also_future_count', True)]:
            parts = []
            for t in (1, 2):
                cell = conditional([e for e in terms if e.wave == t], scored, extra)
                parts.append({j: cell[j] for j in ('eligible', 'retained', 'mixed', 'advantage')})
            if any(abs(fsum(r[j] for r in parts)-one[k][name][j]) > 2e-12 for j in parts[0]):
                raise ValueError('non-additive selection contribution')
            by_wave[k][name] = parts
        diff = ref['reset']['charged']['mean']-ref[k]['charged']['mean']
        if abs(one[k]['observed_sets']['actual_gain']-diff) > 2e-12:
            raise ValueError('person-weighted identity mismatch')
    return dict(post_hoc=True, status='PARTIAL', release='BLOCKED', scored=scored,
                unit='Brier per scored pupil, positive gain favors action',
                two_feedback_support={k: support(v) for k, v in signals.items()},
                single_decision=one, by_continuation_wave=by_wave,
                shadow_path=paths(pairs, scored, base),
                shadow_path_also_future_count=paths(pairs, scored, base, True))


def run(star, create=False):
    _, rows = independent._load(star)
    model = json.loads((HERE/'lock.json').read_bytes())['models']['1']
    report = json.loads((HERE/'feedback.json').read_bytes())
    result = study(rows, dict(model, **report['calibration']), report)
    output = HERE/'matching.json'
    if create:
        with output.open('xb') as f:
            f.write(independent._json(result)+b'\n')
    else:
        independent._check(result, json.loads(output.read_bytes()), 'selection replay')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('star')
    parser.add_argument('--create', action='store_true')
    args = parser.parse_args()
    run(args.star, args.create)
    print('R54 conditional and full-path expectations verified. PARTIAL / BLOCKED.')
