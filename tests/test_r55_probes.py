"""R55 synthetic review cases. No external observations, files or model search."""
from fractions import Fraction as F
from importlib.util import find_spec
from itertools import product
from unittest import TestCase, skipUnless

from research.round55 import probes as p


class FeesAndSelection(TestCase):
    def test_small_probe_cost_can_harm_many_more_than_it_helps(self):
        price = p.probe_price()
        for scheme, threshold in [('all', 3.9), ('unused', 13/3)]:
            cells = price[scheme]['prices']
            self.assertAlmostEqual(price[scheme]['break_even'], threshold)
            for cost, row in cells.items():
                self.assertEqual(row['improved'], 51)
                self.assertEqual(row['harmed'], 49 if cost == '0' else 949)
                self.assertEqual(row['tied'], 900 if cost == '0' else 0)
                self.assertAlmostEqual(row['gain']-row['uniform'], 8.)
            self.assertGreater(cells['1']['gain'], 0)
            self.assertLess(cells['5']['gain'], 0)
        self.assertEqual(price['all']['prices']['0']['gain'], 3.9)
        self.assertEqual(price['unused']['prices']['1']['gain'], 3.)

    def test_dependence_changes_downside_even_with_equal_mean_and_tail(self):
        worlds = p.joint_risk()
        for row in worlds.values():
            self.assertEqual((row['mean'], row['tail05'], row['mistake_rate']), (-41, 7241, .5))
        a, b = worlds['A'], worlds['B']
        self.assertEqual((a['state_gains'], b['state_gains']), ([6359, -6441], [-41, -41]))
        self.assertEqual((a['best_optional_gain'], b['best_optional_gain']), (3179.5, 0.))
        self.assertEqual((a['downside'], b['downside']), (3300.5, 740.5))
        self.assertEqual(worlds['independent']['downside'], (841+7241)/4)

    def test_both_reference_gains_are_strict(self):
        d = p.double_guard()
        self.assertEqual((d['worst'], d['fallback_worst']), (7577, 11376))
        self.assertEqual(d['gains_vs_b_h']['526'], [7, 7])
        for key in ('510', '542'):
            self.assertLess(min(d['gains_vs_b_h'][key]), 0)
        for endpoint, anchor in zip(d['open_interval'], (.520, .532), strict=True):
            self.assertAlmostEqual((endpoint-anchor)**2-(endpoint-.524)**2, .000025)
        self.assertAlmostEqual(d['radius_sup'], min(.526-.525125, .5264375-.526))
        self.assertAlmostEqual(d['minimax'], .525688)
        self.assertFalse(d['minimax_within_dose'])

    def test_minimax_center_and_maximum_robust_radius_are_different(self):
        # With the probability estimate halfway between anchors, a candidate
        # displaced by x (in thousandths) has margin 36-x^2-25 micro at
        # that estimate. Across both anchors the largest slope is 2*(6+|x|).
        result = p.double_guard()
        for offset, key in [(0, 'midpoint_radius'), (-.312, 'minimax_radius')]:
            self.assertAlmostEqual(result[key], (11-offset**2)/(2*(6+abs(offset)))/1000)
        self.assertLess(result['minimax_radius'], result['midpoint_radius'])

    def test_pooled_dual_improvement_does_not_imply_benefit_for_the_selected(self):
        d = p.double_guard()
        self.assertEqual(d['pooled_by_treated'], {'510': [-60.5]*2, '542': [67.5]*2})
        self.assertEqual(d['gains_vs_b_h']['542'], [135, -249])

    def test_anchor_relative_move_does_not_certify_center_relative_moves(self):
        self.assertLess(p.double_guard()['worst']+5, 8000)
        cells = p.center_actions()
        self.assertEqual([k for k, v in cells.items() if v['allowed']], ['0'])
        for key, worst in [('0', 5952.873344), ('-4', 9788.369344), ('4', 10199.377344)]:
            self.assertAlmostEqual(cells[key]['worst'], worst)
        self.assertEqual(cells['0']['by_label'][0], cells['0']['by_label'][1])


class ClocksAndControls(TestCase):
    def test_shortest_disagreements_and_last_decision(self):
        for discount, first, freq, moves in [
            (F(1, 2), '0000001', (1, 0), [896, 894]),
            (F(4, 5), '001', (31, 29), [896, 890]),
        ]:
            d = p.disagreement(discount)
            self.assertEqual(d['shortest_example'], first)
            self.assertEqual((d['last_fast_only'], d['last_slow_only']), freq)
            self.assertEqual(d['moves_fast_slow'], moves)
            # Under uniform independent continuations, any past-only action
            # has expected net return -41 micro. Number of actions can differ.
            self.assertEqual(d['total_micro_fast_slow'], [-41*k for k in moves])

    def test_future_reversal_flips_payoff_without_changing_who_moves(self):
        for future, expected in [(1, 3959), (0, -4041)]:
            signals, actions, profits = p.delayed((0, 0, 1, future), F(4, 5))
            self.assertEqual(signals[2], (True, False))
            self.assertEqual(actions, [1, 0])
            self.assertEqual(profits, [expected, 0])

    def test_q_against_window_with_analytic_mean_check(self):
        for rate, wins, witness in [(F(1, 4), 230, '00000111'), (F(3, 4), 136, '01010101')]:
            result = p.baseline(rate)
            self.assertEqual((result['wins'], result['ties'], result['losses']),
                             (wins, 0, 256-wins))
            self.assertIn(witness, result['witnesses'])
            # Fair iid labels. MSE = 1/4 + variance of the predictor.
            var = sum(rate/(2-rate)*(1-(1-rate)**(2*t))/4 for t in range(8))
            q, window = result['means_q_window']
            self.assertAlmostEqual(q, float(2+var))
            self.assertEqual(window, .25+.5+6*.375)
            self.assertEqual(q > window, rate > .5)
        self.assertEqual(p.forecast((1, 0), F(1, 4))[1], F(5, 4))

    def test_writes_and_cpu_are_independent_gates(self):
        t = p.tariff()
        self.assertEqual(t['gaps_1e4'], [-60, -50, 90])
        self.assertTrue(t['cpu_ok'])
        self.assertFalse(t['passed'])
        self.assertTrue(t['omit_both_writes'])
        self.assertAlmostEqual(.77*1.2*t['wall_factor']+.03, .85*1.1+.01)


@skipUnless(find_spec('numpy'), 'requires NumPy')
class WholeSchoolChecks(TestCase):
    def test_fractional_paired_tail_differs_from_level_tail(self):
        from research.round55 import bounds

        # 5% of 25 rows takes one full observation and one quarter of another.
        scores = [[.9, .8, .1]+[.2]*22, [.1, .6, .9]+[.2]*22]
        point, _, _ = bounds.resample(scores, [3]*7+[1]*11+[7]*7, 55, draws=40)
        mean, tail, paired, incidence = point[0]
        self.assertAlmostEqual(mean, .2/25)
        self.assertAlmostEqual(tail, .2*.25/1.25)
        self.assertAlmostEqual(paired, (.8+.25*.2)/1.25)
        self.assertEqual(incidence, 2/25)

    def test_unequal_whole_schools_match_weighted_bounds(self):
        from research.round49.risk import assess
        from research.round55 import bounds

        schools = [7, 3, 7, 3, 9, 0, 7]
        arms = {'x': [.6, .3, .1, .7, .2, .8, .5], 'y': [.1, .4, .7, .1, .8, .5, .5]}
        arms['z'] = arms['x']
        ref = assess(arms, schools, ['B' if s%2 else 'A' for s in schools],
                     [('x', 'y'), ('x', 'z')], draws=97, seed=55)
        points, upper, _ = bounds.resample(list(arms.values()), schools, 55, draws=97)
        for i, key in enumerate(('x-y', 'x-z')):
            for j, field in enumerate(('mean', 'tail', 'paired', 'incidence')):
                self.assertAlmostEqual(points[i, j], ref[key][field]['estimate'])
                self.assertAlmostEqual(upper[i, j], ref[key][field]['upper'])
        self.assertTrue((upper[1] == 1.).all())


class ColdReplay(TestCase):
    @staticmethod
    def model():
        # Equal .5 anchors. Positive calibration only for an upward action.
        return dict(short=[0.]*17, long=[0.]*17, joint=[0.]*17,
                    table={'all': [[0., 0., 0.], [.001, 0., 0.]]})

    def test_maturity_and_current_label_are_distinct(self):
        from research.round55 import cold

        path = [(0, 0, 1), (1, 0, 0), (2, 0, 1)]
        actual = list(cold._trace(path, self.model(), False))
        self.assertEqual([v.move for v in actual], [1, 0])
        self.assertEqual([v.veto for v in actual], ['cold', 'mature'])
        self.assertAlmostEqual(actual[0].cold-actual[0].center, .004046)
        self.assertAlmostEqual(actual[1].cold-actual[1].center, .000005)
        report = cold.report([(0, path)], self.model())
        self.assertIsNone(report['long'])
        row = report['all']
        self.assertAlmostEqual(row['veto']['cold']['gain'], .004041/2)
        self.assertAlmostEqual(row['veto']['mature']['gain'], -.003959/2)
        self.assertAlmostEqual(row['cold_minus']['virtual']['mean'], .004041/2)
        self.assertAlmostEqual(row['cold_minus']['direct']['mean'], .003959/2)

    def test_same_day_never_uses_unsettled_labels_and_warning_is_prospective(self):
        from research.round55 import cold

        for a, b in product((0, 1), repeat=2):
            path = [(0, 0, 1), (1, 0, a), (2, 0, b)]
            trace = list(cold._trace(path, self.model(), True))
            self.assertEqual([v.move for v in trace], [1, 1])
            warned, crossed, _ = cold._risk(trace, True)
            self.assertEqual(warned, 1)
            self.assertEqual(crossed, 1 if a == b == 0 else None)
        late = [(0, 0, 1), (1, 0, 0), (2, 0, 0), (1440, 0, 0)]
        self.assertEqual([v.move for v in cold._trace(late, self.model(), True)], [1, 1, 0])

    def test_long_cut_retains_state_and_all_veto_contributions_add_up(self):
        from research.round55 import cold

        rows = [(0, [(i, 0, 0) for i in range(11)]), (1, [(0, 0, 1), (1, 0, 1)])]
        result = cold.report(rows, self.model())
        self.assertEqual(result['long']['actions'], 0)
        self.assertEqual(result['delayed_long']['actions'], 2)
        for key in ('all', 'long', 'delayed', 'delayed_long'):
            row = result[key]
            effect = row['cold_minus']
            self.assertAlmostEqual(effect['virtual']['mean']-effect['direct']['mean'],
                                   sum(x['gain'] for x in row['veto'].values()))
            self.assertEqual(row['prefix']['missed'], 0)
        self.assertEqual(result['all']['cold_minus']['center']['harmed'], 1)
        self.assertEqual(result['all']['cold_minus']['center']['improved'], 1)
