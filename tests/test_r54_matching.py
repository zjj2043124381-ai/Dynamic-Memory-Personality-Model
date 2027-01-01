"""Small exhaustive allocation controls without student data."""
from itertools import combinations
import json
from unittest import TestCase

from research.round54 import matching as m


class TestMatching(TestCase):
    def test_smaller_clock_cannot_reenter(self):
        a = m.Opportunity(1, 1, -1, 2, False, .002)
        b = m.Opportunity(1, 2, -1, 2, True, .004)
        with self.assertRaisesRegex(ValueError, 'restart'):
            m.paths([(a, b)], 1, .2)

    def test_empty_second_stratum_and_infeasible_quota(self):
        controls = m._marginals(6, 2, 4, 0, 0)
        self.assertEqual(controls['observed_rates'][2], 0.)
        controls = m._marginals(6, 2, 2, 2, 2)
        self.assertAlmostEqual(controls['clipped_rebalance'][2]*2, 2/3)
        self.assertEqual(controls['uniform_nested'], (0., 1., 1.))
        with self.assertRaises(ValueError):
            m._marginals(6, 5, 4, 0, 0)

    def test_nested_marginals_against_full_enumeration(self):
        for n in range(1, 7):
            for eligible in range(n+1):
                for k in range(n+1):
                    for h in range(min(k, eligible)+1):
                        feasible = [(a, b) for a in combinations(range(n), k)
                                    for b in combinations(range(eligible), h)
                                    if set(b) <= set(a)]
                        survivors = min(k, eligible)
                        rates = m._marginals(n, eligible, k, h, survivors)
                        outside, inside, second = rates['uniform_nested']
                        for i in range(n):
                            self.assertAlmostEqual(sum(i in a for a, _ in feasible)/len(feasible),
                                                   inside if i < eligible else outside)
                            self.assertAlmostEqual(sum(i in b for _, b in feasible)/len(feasible),
                                                   second if i < eligible else 0.)

    def test_conditional_and_independent_path_rates_differ(self):
        # Three eligible people, two selected, one of the selected can go on.
        # Of the two potential second chances, only one was actually reached.
        pairs = [(m.Opportunity(1, 1, 1, 3, i != 2, .001),
                  m.Opportunity(1, 2, 1, 3, i == 0, .004) if i != 1 else None)
                 for i in range(3)]
        out = m.paths(pairs, 3, .2)['controls']
        self.assertEqual(out['actual']['by_wave'], [2, 1])
        self.assertAlmostEqual(out['observed_rates']['by_wave'][1], 4/3)
        self.assertAlmostEqual(out['clipped_rebalance']['by_wave'][1], 1.)
        self.assertEqual(out['uniform_nested']['by_wave'], [2, 1])
        self.assertAlmostEqual(out['uniform_nested']['gain_over_base'],
                               out['actual']['gain_over_base'])

    def test_fixed_count_and_person_weighted_charge(self):
        entries = [m.Opportunity(0, 1, 1, 1, True, 0.), m.Opportunity(0, 1, 1, 3, False, .001)]
        main = m.conditional(entries, 2)
        extra = m.conditional(entries, 2, True)
        self.assertEqual(main['retained'], extra['retained'])
        self.assertNotEqual(main['actual_fee'], main['uniform_fee'])
        self.assertEqual(extra['actual_fee'], extra['uniform_fee'])
        self.assertEqual(extra['mixed'], 0)
        self.assertEqual(extra['advantage'], 0.)

    def test_archive_same_capacity_and_restrictions(self):
        data = json.loads((m.HERE/'matching.json').read_bytes())
        self.assertEqual((data['release'], data['status'], data['post_hoc']),
                         ('BLOCKED', 'PARTIAL', True))
        self.assertEqual(data['single_decision']['dual']['observed_sets']['mixed'], 0)
        for name in ('shadow_path', 'shadow_path_also_future_count'):
            report = data[name]['controls']
            self.assertEqual(report['actual']['by_wave'], [672., 304.])
            self.assertEqual(report['uniform_nested']['by_wave'], report['actual']['by_wave'])
            self.assertLess(report['observed_rates']['actions'], report['actual']['actions'])
        self.assertAlmostEqual(report['actual']['fee_in_person_mean'],
                               report['uniform_nested']['fee_in_person_mean'])

    def test_affine_endpoint_includes_strict_ties(self):
        # At decay 1 the pairs tie, so only a previously positive bit flips.
        tied = m.support([(-1., 1.), (1., -1.)])
        self.assertEqual(tied['any_discount_disagreements'], 1)
        self.assertEqual(tied['half_disagreements'], 0)
        self.assertEqual(tied['minimum_crossing'], 1.)
        self.assertEqual(tied['min_abs_endpoint_margin'], 0.)
        self.assertEqual(m.support([(1., 0.)])['half_disagreements'], 1)
        self.assertEqual(m.support([(1., -2.)])['any_discount_disagreements'], 0)
        self.assertIsNone(m.support([])['minimum_crossing'])

    def test_archived_support_cannot_be_rescued_by_discount_scan(self):
        data = json.loads((m.HERE/'matching.json').read_bytes())['two_feedback_support']
        all_rows = data['both_observed']
        self.assertEqual((all_rows['pupils'], all_rows['half_disagreements'],
                          all_rows['any_discount_disagreements']), (3172, 13, 231))
        for arm, count in [('persist', 792), ('dynamic', 504)]:
            record = data[arm]
            self.assertEqual(record['pupils'], count)
            self.assertEqual(record['opposite_nonzero'], 3)
            self.assertGreater(record['minimum_crossing'], 1.)
            self.assertGreater(record['min_abs_endpoint_margin'], 1e-5)
            self.assertEqual(record['any_discount_disagreements'], 0)
            self.assertEqual(record['half_disagreements'], 0)
