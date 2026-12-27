"""Finite combinatorics, phase isolation and fair-budget regression checks."""
from itertools import combinations
import json
from math import comb
import unittest

from dmpm import orca

try:
    import numpy as np
except ImportError:
    np = None
else:
    from dmpm import value_net as v


DATA = {(7, 4, 1): 3, (6, 4, 2): 2, (4, 7, 1): 2, (8, 4): 1,
        (3, 6, 3): 1, (7, 5): 2, (0, 7, 4, 1): 1, (11, 1): 2}


@unittest.skipIf(np is None, "requires numpy")
class ValueTests(unittest.TestCase):
    def test_group_split_ignores_the_correct_label(self):
        a = v.partition(DATA)
        self.assertEqual(len(set(a.values())), 5)
        self.assertEqual(a, v.partition(dict(reversed(list(DATA.items())))))
        self.assertEqual(v._profile((7, 4, 1)), v._profile((0, 7, 4, 1)))
        self.assertEqual(v._profile((7, 4, 1)), v._profile((4, 7, 1)))

    def test_reject_bad_samples_and_budget_shortfall(self):
        for bad in ({(5, 5): 1}, {(1, 2): 3}, {(11, -1): 1}, {(6, 4): 0}):
            with self.assertRaises(ValueError):
                v.partition(bad)
        with self.assertRaises(ValueError):
            v.replay(DATA, -1)
        with self.assertRaises(ValueError):
            v.study(DATA, fraction=0)
        with self.assertRaisesRegex(ValueError, "cannot fill"):
            v.study(DATA, fraction=1)

    def test_code_ignores_class_identity_but_rejects_the_future(self):
        a = np.array([[0, 4, 1, 4, 1, 0], [4, 7, 9, 7, 9, 4]])
        self.assertEqual(*v._codes(a))
        with self.assertRaises(ValueError):
            v._codes(np.zeros((3, 7)))
        x = np.array(list(v._patterns()))
        self.assertEqual(len(np.unique(v._codes(x))), 203)
        self.assertEqual(len(v._shape_index(x)[0]), 11)

    def test_panel_without_replacement_and_plurality_ties(self):
        u = np.random.default_rng(2).random((100, 10))
        ballot = v._draw((0, 2, 8), u)
        self.assertTrue(np.all((ballot == 1).sum(1) == 2))
        self.assertFalse(np.any(ballot == 0))
        x = np.array([[0, 2, 1, 1, 0, 2], [0, 1, 1, 2, 0, 1]])
        np.testing.assert_allclose(v._score(x), [1/3, 0])

    def test_exact_against_independent_labeled_enumeration(self):
        # No histogram-compression code in this reference calculation.
        pool = [0]*5+[1]*4+[2]*2

        def credit(panel):
            labels = [pool[i] for i in panel]
            n = [labels.count(k) for k in range(3)]
            return int(n[0] == max(n))/n.count(max(n))

        ref = np.zeros(5)
        for ten in combinations(range(11), 10):
            for six in combinations(ten, 6):
                a, b = credit(six), credit(ten)
                ref += [1, a, b, max(b-a, 0), max(a-b, 0)]
        ref /= comb(11, 10)*comb(10, 6)
        shapes, _ = v._shape_index(np.array(list(v._patterns())))
        got = v._exact((5, 4, 2), shapes, {}).sum(0)
        np.testing.assert_allclose(got, ref, atol=1e-13)

    def test_check_quiet_prefix_against_pairs(self):
        p, folds = v.replay(DATA)
        q = p[:, 4] == p[:, 5]
        actual = sum(v._totals(fold)[0] @ q for fold in folds)
        expect = sum(m*float(orca.exact(k)[3]) for k, m in DATA.items())
        self.assertAlmostEqual(actual, expect)

    def test_feature_switches(self):
        p = np.array([[0, 0, 0, 3, 4, 4], [0, 0, 2, 2, 4, 4]])
        np.testing.assert_equal(v.descriptors(p, "")[0], v.descriptors(p, "")[1])
        self.assertFalse(np.allclose(*v.descriptors(p, "L")))
        np.testing.assert_allclose(v.descriptors(p, "F")[:, 1], [-0.5, -0.5])
        self.assertTrue(np.all(v.descriptors(p, "D")[:, 3] > 0))
        with self.assertRaises(ValueError):
            v.descriptors(p, "Q")

    def test_ties_share_budget_and_hard_ban_can_leave_it_unused(self):
        s, n = [2, 1, 1], [2, 4, 6]
        np.testing.assert_allclose(v.allocation(s, n, 4), [1, .2, .2])
        self.assertEqual(v.allocation(s, n, 4, [1, 0, 0]) @ n, 2)
        self.assertEqual(v.allocation(s, n, 0).sum(), 0)
        for invalid in ([np.nan]*3, [2, 1]):
            with self.assertRaises(ValueError):
                v.allocation(invalid, n, 1)

    def test_global_search_can_escape_a_local_plateau(self):
        k, best, tried = v.search_offset(
            np.array([0., .07]), np.array([True, False]), np.ones(2),
            np.array([1., 0.]), .5)
        self.assertEqual((k, best), (0, 8))
        self.assertLess(tried, 21)

    def test_unprofitable_calibration_can_decline_all(self):
        score = np.array([.1, .8])
        threshold = v.price_cut(score, (np.ones(2), np.zeros(2)), .1)
        self.assertFalse((score > threshold).any())

    def test_exact_and_simulated_units(self):
        a, exact = v.replay(DATA)
        b, sample = v.replay(DATA, 12)
        np.testing.assert_equal(a, b)
        for fold, other in zip(exact, sample):
            self.assertEqual(fold[1].sum(), other[1].sum())
            for rows, _ in (fold, other):
                np.testing.assert_allclose(rows[:, :, 0].sum(1), 1)
                np.testing.assert_allclose(rows[:, :, 2]-rows[:, :, 1],
                                           rows[:, :, 3]-rows[:, :, 4], atol=1e-14)

    def test_heldout_outcome_cannot_train_or_tune_that_fold(self):
        # Swap the reference within a profile in test fold zero only.
        split = v.partition(DATA)
        altered = {(k[1], k[0], *k[2:]) if split[v._profile(k)] == 0 else k: n
                   for k, n in DATA.items()}

        def fit(table):
            p, folds = v.replay(table)
            parts = [v._totals(f) for f in folds]
            return v.learn({m: v.descriptors(p, m) for m in v.MASKS},
                           p[:, -1] == p[:, -2], np.sum(parts[2:], axis=0),
                           parts[1], .05)

        s, offsets = fit(DATA)
        t, other = fit(altered)
        self.assertEqual(offsets, other)
        for key in s:
            np.testing.assert_array_equal(s[key], t[key])

    def test_end_to_end_matched_comparison(self):
        r = v.study(DATA)
        json.dumps(r, allow_nan=False)
        base = sum(n*float(orca.exact(votes)[1]) for votes, n in DATA.items())
        self.assertAlmostEqual(r["six"], base/sum(DATA.values()))
        self.assertAlmostEqual(r["rules"]["random"]["accuracy"],
                               .95*r["six"]+.05*r["ten"])
        self.assertEqual(r["rules"]["hard"]["share_quiet"], 0)
        for result in r["rules"].values():
            self.assertAlmostEqual(result["read_fraction"], .05)
            self.assertAlmostEqual(result["up_per_10k"]-result["down_per_10k"],
                                   result["gain_per_10k"])
