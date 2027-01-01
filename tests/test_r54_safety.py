"""Synthetic counterexamples and development-lock checks. No pupil data required."""
from importlib.util import find_spec
import json
from pathlib import Path
from statistics import fmean
from unittest import TestCase, skipUnless

from dmpm import reset_memory as m


def reversing_model():
    # Anchors stay at .5. An upward rank trend changes the preferred correction.
    heads = [[[0., 0.], [.001, 0.]] for _ in range(15)]
    heads[8] = [[.001, 0.], [0., 0.]]
    return dict(recent=[0., 0.], slow=[0., 0.], heads=heads)


class DualSafety(TestCase):
    def test_two_labels_two_references_in_exact_integer_units(self):
        # 8,000 micro-Brier is an open boundary. Include out-of-range actions.
        self.assertEqual((m.DOSE, m.FEE, m.CAP), (.004, .000025, .008))
        for base in range(1001):
            for offset in (-16, -8, -4, 0, 4, 8, 16):
                half = base + offset
                if 0 <= half <= 1000:
                    for sign in (-1, 1):
                        p = base + 4*sign
                        worst = max((p-y)**2 - (a-y)**2
                                    for a in (base, half) for y in (0, 1000))
                        ok = 0 <= p <= 1000 and worst + 25 < 8000
                        self.assertEqual(m.safe(base/1000, half/1000, sign), ok,
                                         (base, half, sign))

    def test_exact_cap_rejected_and_no_clipping(self):
        # 2*.004*.994875 + .004**2 + .000025 = .008 exactly.
        b = .994875
        self.assertAlmostEqual(m.risk(b + .004, b), m.CAP)
        self.assertFalse(m.safe(b, b, 1))
        self.assertFalse(m.safe(1-b, 1-b, -1))
        self.assertTrue(m.safe(b - 1e-8, b - 1e-8, 1))
        self.assertFalse(m.safe(.998, .998, 1))
        self.assertFalse(m.safe(.002, .002, -1))

    def test_development_lock_accepts_every_initial_rank(self):
        path = Path(__file__).resolve().parents[1]/'research'/'round54'/'lock.json'
        model = json.loads(path.read_bytes())['models']['1']
        self.assertEqual(len(model['heads']), 15)
        for pair in model['heads']:
            self.assertEqual(sum(gain-loss > m.FEE for gain, loss in pair), 1)
        # A logistic rank branch has derivative bounded by |slope|/4.
        # Each squared loss has derivative at most twice the forecast derivative.
        # Thus any loss difference is Lipschitz with the larger branch slope.
        slope = max(abs(model[k][1]) for k in ('recent', 'slow'))
        intervals = 20000
        margin = slope / (2*intervals)
        for i in range(intervals+1):
            rank = i/intervals - .5
            x = (rank, rank, rank, rank, 0)
            b, h = m.anchors(model, x)
            for p in (b-m.DOSE, b+m.DOSE):
                self.assertTrue(margin/4 < p < 1-margin/4)
                self.assertLess(max(m.risk(p, b), m.risk(p, h)) + margin, m.CAP-1e-14)

    def test_no_restart_or_sign_reversal_after_stop(self):
        model = reversing_model()
        for row, fresh, persist in (
                ([.2, .8, .5, .1], [1, -1, 1], [1, 1, 1]),
                ([.2, None, .5, .1], [1, 0, -1], [1, 0, 0])):
            for arm, expected in [('dynamic', [1, 0, 0]), ('reset', [1, 0, 0]),
                                  ('fresh', fresh), ('persist', persist)]:
                trace = m.stream(row, arm, model)
                self.assertEqual([s for p, s in trace], expected)
                self.assertEqual(trace, m.stream(row[:-1]+[.9], arm, model))

    def test_nonpositive_or_unsafe_direction_cannot_substitute(self):
        model = reversing_model()
        x = m.features([.5])
        model['heads'][7] = [[m.FEE, 0.], [0., 0.]]
        self.assertEqual(m.choice(model, .5, .5, x), 0)
        model['heads'][7] = [[.001, 0.], [0., 0.]]
        self.assertTrue(m.safe(.5, .51, 1))
        self.assertFalse(m.safe(.5, .51, -1))
        self.assertEqual(m.choice(model, .5, .51, x), 0)

    def test_sign_frequency_can_reverse_expected_payoff(self):
        # Frequencies concern latent conditional rates, not observed label hits.
        rates = [.501, .501, .501, .470]
        model = reversing_model()
        # Evaluate both signs on the same mixture by integrating label-specific
        # payoffs. Compare the result to the squared-loss identity below.
        model['heads'][7] = []
        for sign in (-1, 1):
            p = .5 + sign*m.DOSE
            gains = [.25-(p-y)**2 for y in (0, 1)]
            rewards = [fmean((1-q)*max(0, s*gains[0])+q*max(0, s*gains[1])
                             for q in rates) for s in (1, -1)]
            model['heads'][7].append(rewards)
        x = m.features([.5])
        self.assertEqual(m.choice(model, .5, .5, x), -1)
        for sign, right, net in [(1, 3, -.000095), (-1, 1, .000013)]:
            d = sign*m.DOSE
            self.assertEqual(sum((q-.5)*d > 0 for q in rates), right)
            gain = fmean(2*d*(q-.5)-d*d-m.FEE for q in rates)
            self.assertAlmostEqual(gain, net)
            self.assertAlmostEqual(m.offers(model, .5, x)[int(sign > 0)], net)
        self.assertAlmostEqual((m.DOSE**2 + m.FEE)/(2*m.DOSE), .005125)


@skipUnless(find_spec('numpy') and find_spec('psutil'), 'R54 evaluation dependencies')
class RiskDiagnostics(TestCase):
    @classmethod
    def setUpClass(cls):
        from research.round54 import evaluate
        cls.e = evaluate

    def test_unreachable_intersection_and_unsafe_free_fallback(self):
        self.assertTrue(self.e.feasible(.500, .515))
        self.assertFalse(any(m.safe(.500, .515, s) for s in (-1, 1)))
        self.assertAlmostEqual(m.risk(.500, .515, 0.), .014775)
        # Symmetric anchors minimize the worst loss at the halfway point.
        a, b = .49195, .50805
        self.assertFalse(self.e.feasible(a, b))
        self.assertAlmostEqual(max(m.risk(.5, a), m.risk(.5, b)), .0080101975)

    def test_rare_reversal_increases_tail_despite_guard_and_mean(self):
        self.assertTrue(m.safe(.98, .98, 1))
        v = [(.984-y)**2-(.98-y)**2+m.FEE for y in [0]+[1]*199]
        stats = self.e.summaries(v)
        self.assertAlmostEqual(stats['mean'], -.000079)
        self.assertAlmostEqual(stats['maximum'], .007881)
        self.assertAlmostEqual(stats['cvar05'], .000681)

    def test_shared_unknown_label_and_fee(self):
        for p, q in ((.504, .5), (.496, .5), (.1, .72), (.2, .2)):
            lo, hi = self.e.missing_range(p, q, m.FEE)
            self.assertAlmostEqual(hi-lo, 2*abs(p-q))
            self.assertAlmostEqual((hi+lo)/2, (p-q)*(p+q-1)+m.FEE)
        self.assertEqual(self.e.missing_range(.5, .5, -m.FEE), (-m.FEE, -m.FEE))

    def test_matched_direction_system_weighting_reverses_order(self):
        # Within each system and sign, retain the first quarter. Each pool
        # contains equal numbers of helpful and harmful outcomes at b=.5.
        by_system = []
        all_cells = {}
        for system, pool in enumerate(['GGHH', 'GHHH'+'G'*7+'H'*5]):
            cells = {}
            for sign in (-1, 1):
                entries = []
                for i, mark in enumerate(pool):
                    y = int((mark == 'G') == (sign > 0))
                    gain = (.5-y)**2-(.5+sign*m.DOSE-y)**2-m.FEE
                    entries.append((i < len(pool)//4, gain))
                cells[system, 1, sign] = entries
            all_cells.update(cells)
            by_system.append(self.e.matched(cells)['difference']/(2*len(pool)))
        result = self.e.matched(all_cells)
        self.assertEqual((result['possible'], result['retained'], result['mixed_cells']),
                         (40, 10, 4))
        self.assertAlmostEqual(fmean(by_system), .000250)
        self.assertAlmostEqual(result['difference']/40, -.000200)


@skipUnless(find_spec('numpy') and find_spec('psutil'), 'R54 evaluation dependencies')
class ExitAudit(TestCase):
    @classmethod
    def setUpClass(cls):
        from research.round54 import exit_audit
        cls.a = exit_audit

    def test_minimax_equalizes_extremes_and_bounds_dose(self):
        for b in (0., .001, .3, .5, .99, 1.):
            for h in (0., .1, .5, .515, .998, 1.):
                lo, hi = sorted((b, h))
                p = self.a.minimax(b, h)
                self.assertEqual(p, self.a.minimax(h, b))
                self.assertAlmostEqual(p**2-lo**2, (1-p)**2-(1-hi)**2)
                self.assertAlmostEqual(m.risk(b, h, 0.), 2*abs(p-b))
                # The larger regret branch increases on either side of p.
                risk = max(m.risk(p, h), m.risk(p, b))
                for q in (p-.001, p+.001):
                    if 0 <= q <= 1:
                        self.assertGreater(max(m.risk(q, b), m.risk(q, h)), risk)

    def test_strict_double_improvement_interior_and_exterior(self):
        win = self.a.win_interval
        # A common true rate must improve on both anchors after the fee.
        # Inside the interval that requires (p-low)*(high-p) > fee.
        self.assertIsNone(win(.500, .495, .505))
        self.assertIsNone(win(.499, .494, .504))  # Floating endpoints differ by one ulp.
        self.assertIsNone(win(.504, .500, .510))
        self.assertTrue(m.safe(.500, .510, 1))  # safety alone is weaker
        lower, upper = win(.504, .500, .511)
        self.assertAlmostEqual(lower, .505125)
        self.assertAlmostEqual(upper, .5057142857142857)
        self.assertEqual(win(.504, .511, .500), (lower, upper))
        self.assertIsNone(win(.500, .500, .511, 0.))
        self.assertIsNone(win(.500, .490, .500))
        self.assertEqual(win(.600, .500, .400, 0.), (.55, 1.))
        self.assertEqual(win(.400, .500, .600, 0.), (0., .45))
        self.assertIsNone(win(.500, .300, .200, .9))

    def test_interval_matches_direct_expected_brier_inequalities(self):
        grid = [0., .05, .480, .491, .495, .500, .504, .511, .800, 1.]
        for p in grid:
            for b in grid:
                for h in grid:
                    admissible = self.a.win_interval(p, b, h)
                    for j in range(19):
                        q = (j+.25)/19
                        # The conditional variance cancels from both comparisons.
                        gain = min((a-q)**2-(p-q)**2 for a in (b, h)) - m.FEE
                        if abs(gain) > 1e-14:
                            inside = admissible is not None and admissible[0] < q < admissible[1]
                            self.assertEqual(inside, gain > 0, (p, b, h, q))
        for args in [(-.1, .2, .5), (.4, 1.1, .5), (.1, .5, float('nan')),
                     (.1, .2, .4, -.1), (.1, .2, .4, float('inf'))]:
            with self.assertRaises(ValueError):
                self.a.win_interval(*args)

    def test_bucket_unknown_fee_and_separate_sign_magnitudes(self):
        self.assertIsNone(self.a.bucket([])['per_observed'])
        self.assertEqual(self.a.bucket([])['total_gain_charging_unseen'], 0)
        for sign in (-1, 1):
            b, p = .83, .83+m.DOSE*sign
            g = [self.a.gain(b, sign, y) for y in [0, 1, None]]
            self.assertEqual(g[2], -m.FEE)
            for y in (0, 1):
                self.assertAlmostEqual(g[y], (b-y)**2-(p-y)**2-m.FEE)
            unknown = (g[2], .001, .1, None)
            self.assertIsNone(self.a.bucket([unknown])['forecast'])
            stats = self.a.bucket([(g[0], .002, b, 0), (g[1], .004, b, 1), unknown])
            self.assertEqual((stats['total'], stats['observed'], stats['helpful']), (3, 2, 1))
            self.assertAlmostEqual(stats['helped_by'], max(g[:2]))
            self.assertAlmostEqual(stats['harmed_by'], -min(g[:2]))
            self.assertAlmostEqual(stats['per_observed'], fmean(g[:2]))
            self.assertAlmostEqual(stats['total_gain_charging_unseen'], sum(g))
            self.assertAlmostEqual(stats['mean_base'], b)
            self.assertAlmostEqual(stats['forecast'], .003)
            self.assertAlmostEqual(stats['positive_rate'], .5)

    def test_matched_exit_and_downstream_persistence_are_separate(self):
        rows = [(1, [.2, .8, .5, .1]), (2, [.5, .5, None, .8]),
                (3, [.2, None, None, None]), (4, [.5, .5, .5, .5])]
        a = self.a.analyze(rows, reversing_model())
        self.assertEqual((a['status'], a['release']), ('PARTIAL', 'BLOCKED'))
        v = a['eligible']
        self.assertEqual((v['retain_up']['total'], v['retain_up']['observed']), (3, 2))
        self.assertAlmostEqual(v['retain_up']['total_gain_charging_unseen'], 2*.003959-m.FEE)
        self.assertEqual(v['exit_up']['total'], 1)
        path = a['missed_path']
        self.assertAlmostEqual(path['at_value_stop']['total_gain'], .003959)
        self.assertAlmostEqual(path['after_value_stop']['total_gain'], -.004041)
        counter = a['against_opposite_sign']['retain_up']
        self.assertEqual((counter['n'], counter['scored']), (3, 2))
        self.assertAlmostEqual(counter['mean_gain'], .008)
        # No observed outcome removes one row from the person mean. Among
        # the others, one additional paid move is missing its outcome.
        reset = a['versus_reset']
        self.assertAlmostEqual(reset['raw_gain'], 2*.003984/9)
        self.assertAlmostEqual(reset['extra_price_weight'], (.5+2/3)/3)
        self.assertAlmostEqual(reset['net_loss'], (m.FEE/2-2*.003959/3)/3)
        self.assertAlmostEqual(reset['break_even_fee'], 2*.003984/9/((.5+2/3)/3))
        self.assertEqual(reset['by_observed']['2']['harmed'], 1)
        self.assertEqual(reset['by_observed']['3']['n'], 2)

    def test_infeasible_and_too_far_are_distinct(self):
        from math import log
        # Constant logits generate two anchors with a fixed separation.
        # Each example has three forecasts and one observed outcome.
        for h, repairable, reachable in ((.510, True, True), (.515, True, False),
                                         (.520, False, False)):
            b = .5
            r, s = h+(b-h)/.3, h-(b-h)/.3
            model = dict(recent=[log(r/(1-r)), 0.], slow=[log(s/(1-s)), 0.],
                         heads=[[[0., 0.], [0., 0.]] for _ in range(15)])
            report = self.a.analyze([(0, [.5, .6, None, None])], model)
            self.assertIsNone(report['versus_reset']['break_even_fee'])
            fallback = report['fallback']
            counts = fallback['counts']
            self.assertEqual((counts['unsafe'], counts['without_label']), (3, 2))
            self.assertEqual(counts.get('repairable', 0), 3*repairable)
            self.assertEqual(counts.get('irreducible', 0), 3*(not repairable))
            self.assertEqual(counts.get('at_fixed_dose', 0), 3*reachable)
            self.assertEqual(counts.get('repair_missing_target', 0), 2*repairable)
            self.assertEqual(counts.get('repair_missing_input', 0), int(repairable))
            paid = (1-self.a.minimax(b, h))**2 + 3*m.FEE
            self.assertAlmostEqual(fallback['all_unsafe']['charged']['mean'], paid)
            self.assertAlmostEqual(fallback['feasible_only']['charged']['mean'],
                                   paid if repairable else .25)
