"""Synthetic checks for matched service. Neither data files nor network needed."""
from itertools import combinations, product
from statistics import fmean, pstdev
import unittest

from dmpm.safe_strength import State, predict
from research.round48.matched import _day, _lock, audit, day_counterexample

FIT = [.5, .5, .5, .99]
WARM = [[0, 0, 1], [1, 1, 0], [2, 1, 1]]


def enumerate_day(skills, labels):
    state = State()
    state.update(WARM, FIT)
    offers = [_lock(state, k, FIT) for k in skills]
    ids = [j for j, o in enumerate(offers) if o[3]]
    k = sum(offers[j][1] == offers[j][0] for j in ids)
    return [fmean((o[0 if j in chosen else 2]-y)**2
                  for j, (o, y) in enumerate(zip(offers, labels)))
            for chosen in combinations(ids, k)]


class MatchedTests(unittest.TestCase):
    def test_rounded_shift_is_not_an_opportunity(self):
        fit = [.5000000000000009, .5]
        state = State()
        state.update([[a, int(a >= 2), a % 2] for a in range(50)], fit)
        prior, actual, full, eligible = _lock(state, 0, fit)
        self.assertEqual(prior, actual)
        self.assertEqual(full, prior)
        self.assertFalse(eligible)

    def test_exact_multiple_days_accounts_and_repeated_skills(self):
        skills = [0, 0, 1, 1, 2, 3]
        y = [0, 1, 0, 0, 1, 1]
        first = [list(zip(skills, y)), []]
        second = [[(1, 1), (0, 0)], []]
        stable = [[(1, 0)], []]
        h = [[[], WARM], first, second]
        other = [[[], WARM], stable]
        out = audit((iter(v) for v in (h, other)), FIT)
        self.assertEqual((out["n"], out["days"], out["targets"]), (2, 3, 9))
        self.assertEqual((out["eligible"], out["paused"]), (8, 5))
        self.assertEqual((out["exchangeable_people"], out["exchangeable_days"]), (1, 2))
        self.assertEqual(out["nonzero_variance_people"], 1)
        x, y2 = enumerate_day(skills, y), enumerate_day([1, 0], [1, 0])
        self.assertEqual((len(x), len(y2)), (10, 2))
        z = predict(other, "switch", FIT)
        draws = [((a+b)/2+z)/2 for a, b in product(x, y2)]
        self.assertAlmostEqual(out["random"], fmean(draws))
        self.assertAlmostEqual(out["conditional_sd"], pstdev(draws))
        for arm in ("switch", "full_signal"):
            self.assertAlmostEqual(out[arm], fmean(predict(v, arm, FIT) for v in [h, other]))
        self.assertAlmostEqual(out["selection_gain"]+out["service_gain"], out["total_gain"])

    def test_no_opportunity_not_a_failure(self):
        for skill in (0, 1, 3):
            h = [[[], WARM], [[(skill, 0), (skill, 1)], []]]
            out = audit([h], FIT)
            self.assertEqual(out["exchangeable_days"], 0)
            self.assertEqual(out["nonzero_variance_days"], 0)
            self.assertEqual(out["conditional_sd"], 0.)
            self.assertEqual(out["selection_gain"], 0.)
            self.assertEqual(out["eligible"], 0 if skill == 3 else 2)

    def test_distinct_tickets_but_constant_effects(self):
        # Equal loss differences: combinatorial opportunity but no value contrast.
        x = _day([(.5, .5, .75, True), (.5, .25, .25, True)], [1, 0])
        self.assertTrue(x[-1])
        self.assertEqual(x[3], 0.)
        self.assertEqual(x[0], x[2])

    def test_constant_nonbinary_float_gain_has_zero_variance(self):
        x = _day([(.5, .5, .3, True)]+[(.5, .3, .3, True)]*5, [0]*6)
        self.assertTrue(x[-1])
        self.assertEqual(x[3], 0.)
        self.assertEqual(x[0], x[2])

    def test_no_label_or_same_day_context_in_decision(self):
        left = [[[], WARM], [[(0, 0), (1, 1)], []]]
        right = [[[], WARM], [[(0, 1), (1, 0)], [[4, 1, 1]]*60]]
        a, b = (audit([v], FIT) for v in (left, right))
        for k in ("paused", "eligible", "exchangeable_days"):
            self.assertEqual(a[k], b[k])
        for res, h, y in ((a, left, [0, 1]), (b, right, [1, 0])):
            self.assertAlmostEqual(res["selection_gain"],
                                   fmean(enumerate_day([0, 1], y))-predict(h, "switch", FIT))
        self.assertLess(a["selection_gain"]*b["selection_gain"], 0.)

    def test_wrong_day_quota_needs_future(self):
        witness = day_counterexample()
        h = [[[], WARM], [[(0, 1)], []]]
        one, none = (audit([h+[[[(k, 1)]*3, []]]], FIT) for k in (1, 0))
        self.assertEqual((one["paused"], none["paused"]), (3, 0))
        self.assertEqual(witness["one_silent"]["expected_paused"], fmean(witness["lengths"]))
        self.assertEqual(witness["one_silent"]["first_probability"], .5)
        self.assertEqual(witness["none_silent"]["first_probability"], 0.)
        self.assertEqual(one["conditional_sd"], 0.)

    def test_empty_or_early(self):
        for histories in ([], [[[[], WARM]]], [[[[[0, 0]], []]]]):
            with self.assertRaises(ValueError):
                audit(histories, FIT)
