"""Independent accounting, overlap, fold and negative controls for paid review."""
from itertools import combinations
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import review as m


@unittest.skipIf(np is None, "requires numpy and scipy")
class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(617)

    def tree(self, n):
        return m.r.Tree(self.rng.normal(size=(n, 32, 22)),
                        self.rng.normal(size=(n, 32)), self.rng.random(n))

    def test_original_first_vote_and_review(self):
        train, test = self.tree(20), self.tree(6)
        reference = m.p.votes(train, test.info)
        actual = m.first(train, test.info)
        np.testing.assert_array_equal(actual[..., -1] > 0, reference["ridge"])
        np.testing.assert_array_equal(m.second(train, test.info), reference["gate"])
        gain = m.value(test)
        for k, node in enumerate(m.p.STARTS):
            paths = m.st.paths(test, m.st.chain(node))
            np.testing.assert_allclose(gain[:, k], paths[:, 0]-paths[:, 1], atol=1.e-12)

    def test_ties_cost_and_eligibility(self):
        gate = m.Screen(np.array([1., 0., -.2]), np.array([2., .5, 1.]),
                        np.array([0., .25, .5]), np.zeros(3))
        np.testing.assert_array_equal(gate.buy(.25), [False, False, True])
        np.testing.assert_array_equal(gate.buy(0.), [False, True, True])
        np.testing.assert_array_equal(gate.buy(0., linear=True), [False]*3)
        for price in (-1.e-5, np.inf, np.nan):
            with self.assertRaises(ValueError):
                gate.buy(price)

    def test_no_eligible_examples_declines(self):
        train, test = self.tree(20), self.tree(6)
        cols = len(m.st.ALL)+m.K+1
        gate = m.screen((np.empty((0, cols)), np.empty(0)), train, test.info)
        self.assertFalse(gate.buy(0.).any())
        self.assertFalse(gate.buy(0., linear=True).any())

    def test_outer_person_excluded_before_tree_and_unchanged_labels_are_zero(self):
        grid = (np.arange(15),)*3
        train, out = self.tree(12), self.tree(3)
        # Twelve eligible examples. A single new pause; eleven unchanged.
        vote = np.zeros((3, 4), bool)
        vote[1, 3] = True
        with patch.object(m.r, "heldout", return_value=train) as held, \
                patch.object(m.r, "build", return_value=out) as build, \
                patch.object(m, "first", return_value=np.zeros((3, 4, 11))), \
                patch.object(m, "second", return_value=vote):
            x, y, counts = m.fold_examples(grid, 2)
        self.assertEqual(counts, dict(eligible=12, edits=1, people_nonzero=1))
        self.assertEqual(x.shape, (12, 11))
        train_id, val_id = build.call_args.args
        for train_col, val_col, held_col in zip(train_id, val_id, held.call_args.args[0]):
            np.testing.assert_array_equal(val_col, [2, 7, 12])
            np.testing.assert_array_equal(held_col, train_col)
            self.assertFalse(np.isin(train_col, val_col).any())
        self.assertEqual(np.count_nonzero(y), 1)
        self.assertEqual(y[7], m.value(out)[1, 3])

    def test_future_labels_and_hidden_review_do_not_change_budget(self):
        train, test = self.tree(20), self.tree(6)
        x = self.rng.normal(size=(30, len(m.st.ALL)+m.K+1))
        sample = (x, self.rng.normal(size=30))
        with patch.object(m, "second", return_value=np.zeros((6, 4), bool)):
            a, _ = m.replay(sample, train, test, 2)
        test.gain *= -3
        test.public[:] = 0.
        test.info[:, [1, 3, 4, 5, 31]] = 1.e5
        with patch.object(m, "second", return_value=np.ones((6, 4), bool)):
            b, _ = m.replay(sample, train, test, 2)
        np.testing.assert_array_equal(a.buy, b.buy)
        np.testing.assert_array_equal(a.linear, b.linear)
        self.assertTrue(a.buy.any())

    def test_match_is_exact_over_uniform_subsets_including_ties(self):
        margins = np.array([-.6, -.3, -.3, .1, -.2])[:, None]
        for k in range(5):
            buy = np.zeros_like(margins, bool)
            eligible = np.flatnonzero(margins <= 0.)
            buy[eligible[:k]] = True
            subsets = list(combinations(eligible, k))
            distance = np.array([-sum(margins[i, 0] for i in group) for group in subsets])
            for near in (True, False):
                groups = [g for i, g in enumerate(subsets)
                          if not near or abs(distance[i]-distance.min()) < 1.e-12]
                exact = [np.mean([i in group for group in groups]) for i in range(5)]
                weights = m.allocation(margins, buy, closest=near)
                np.testing.assert_allclose(weights.ravel(), exact, atol=1.e-12)
                self.assertAlmostEqual(weights.sum(), k)

    def test_increment_breakdown_and_total(self):
        # One first-stage wait, one useful edit, one costly edit and one missed rescue.
        delta = np.array([[-1., 2., -3., 4.]])
        margin = np.array([[1., -1., -2., 0.]])
        yes = np.array([[False, True, True, False]])
        b = m.Replay(np.ones((1, 4)), delta, margin, np.ones((1, 4), bool), yes, yes, .25)
        audit = b.audit()
        self.assertEqual(audit["eligible"], 3)
        self.assertEqual(audit["paid"], 2)
        self.assertEqual(audit["edits"], 2)
        self.assertEqual(audit["harmful_pauses"], 2)
        self.assertEqual(audit["forgone_count"], 1)
        self.assertEqual(audit["prevented_count"], 0)
        self.assertEqual(audit["gained"], .5)
        self.assertEqual(audit["damaged"], .75)
        self.assertEqual(audit["forgone"], 1.)
        self.assertAlmostEqual(audit["fees"], (3*m.SCREEN+.50)/4)
        self.assertAlmostEqual(audit["over_restore"], -.50-audit["fees"]-m.st.COST)

    def test_rematch_each_resample_including_empty_cells(self):
        margin = self.rng.integers(-2, 3, size=(5, 8))
        margin[:, 0] = 1
        yes = (self.rng.random((5, 8)) < .5) & (margin <= 0)
        data = [self.rng.random((5, 8)), self.rng.normal(size=(5, 8)),
                margin, self.rng.random((5, 8)) < .5, yes, yes]
        m0 = m.Replay(*data, .05)
        index = self.rng.integers(5, size=(35, 5))
        for key in ("random", "closest"):
            actual = m0.rematch(index, key == "closest")
            for delta, ids in zip(actual, index):
                sub = m.Replay(*(x[ids] for x in data), .05)
                scores = sub.scores()
                self.assertAlmostEqual(delta, (scores[key]-scores["screen"]).mean())
        report = m.compare({"condition": (m0, {})}, repeats=20)
        self.assertIsNone(report["passed"])

    def test_bad_budget_and_missing_benchmarks(self):
        x = np.ones((3, 4))
        yes = np.ones_like(x, bool)
        with self.assertRaises(ValueError):
            m.allocation(x, yes, closest=True)
        with self.assertRaises(ValueError):
            m.allocation(x, x, closest=False)
        with self.assertRaises(ValueError):
            m.Replay(x, x, x, yes, yes, yes, .1)
        with self.assertRaises(ValueError):
            m.Replay(x, x, -x, yes, yes, yes[:2], .1)
        with self.assertRaises(ValueError):
            m.compare({"linked": (m.Replay(x, x, -x, yes, yes, yes, .1), {})})
        with self.assertRaises(ValueError):
            m.replay(None, self.tree(15), self.tree(5), 2)
