"""Synthetic tests for timing, visibility, calendar retention and fold exclusions."""

import itertools
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import delayed as d


def example():
    rng = np.random.default_rng(717)
    n, t = 18, 12
    a = rng.integers(0, 4, (n, 2, t))
    b = rng.integers(4, 8, (n, 2, t))
    selected = np.where(rng.random(a.shape) < .5, a, b)
    immediate = rng.integers(-4, 5, size=a.shape)*(selected < 4)
    delayed = np.zeros_like(selected)
    delayed[:, :, 2:] = rng.integers(-4, 5, size=a.shape)[:, :, :-2]*(selected[:, :, :-2] >= 4)
    walk = np.array(list(itertools.product([1, 2, 3], repeat=2))*2)
    stage = np.array([[1, 2], [2, 1]]*9)
    return d.Trials(a, b, selected, immediate, delayed, stage, walk)


@unittest.skipIf(np is None, "optional NumPy dependency")
class DelayedTests(unittest.TestCase):
    def test_visible_set_and_update_order_are_separate(self):
        two = [d.Feedback(1, 5, 5, 0, 1), d.Feedback(2, 3, 3, 0, -1)]
        self.assertAlmostEqual(d.replay(two, 6, order="action")[0], -.16)
        self.assertAlmostEqual(d.replay(two, 6, order="reveal")[0], .16)
        late = [two[0]._replace(available=8), two[1]]
        for order in ("action", "reveal"):
            self.assertAlmostEqual(d.replay(late, 8, order=order)[0], -.4)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            d.replay([two[1]._replace(available=2)], 8, order="reveal")

    def test_cross_option_reordering_cannot_change_separable_values(self):
        for choices in itertools.product([0, 1], repeat=5):
            events = [d.Feedback(t, t+2*k, t+2*k, k, (-1)**t) for t, k in enumerate(choices)]
            for visit in range(8):
                self.assertEqual(d.replay(events, visit, order="action"),
                                 d.replay(events, visit, order="reveal"))

    def test_release_and_invalid_forms(self):
        with self.assertRaisesRegex(ValueError, "expected OSF"):
            d.read_file(b"not the release")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            d._parse([])
        for style, arm, rate in [("conjoint", "split1", .3), ("conjoint", "split2", .3),
                                 ("disjoint", "sum3", .25), ("disjoint", "choice", 0)]:
            with self.assertRaises(ValueError):
                d.histories(example(), style, arm, rate)

    def test_fixed_object_delays_allow_only_cross_object_overtaking(self):
        ids = np.array([[4, 1, 2, 5, 0, 2], [6, 6, 6, 6, -1, 7]])
        report = d.clock_audit(ids)
        self.assertEqual(report, dict(out_of_order=2, ties=2, same_object_violations=0))

    def test_collapsing_two_channels_removes_hidden_signal(self):
        data = example()
        shifted = data._replace(immediate=data.immediate+2, delayed=data.delayed-2)
        for style in d.STYLES:
            for variant in ("choice", "sum1", "sum2"):
                np.testing.assert_array_equal(d.histories(data, style, variant),
                                              d.histories(shifted, style, variant))
        self.assertFalse(np.array_equal(d.histories(data, "disjoint", "split2"),
                                        d.histories(shifted, "disjoint", "split2")))

    def test_predicts_before_observing_current_outcome(self):
        orig = example()
        other = d.Trials(*(col.copy() for col in orig))
        other.choice[:, :, 7:] = -1
        other.immediate[:, :, 7:] = 5
        other.delayed[:, :, 7:] = 6
        for style, variant in (("conjoint", "sum2"), ("disjoint", "split2")):
            a, b = [d.histories(row, style, variant) for row in (orig, other)]
            np.testing.assert_equal(a[:, :8], b[:, :8])
            self.assertFalse(np.array_equal(a[:, 8:], b[:, 8:]))

    def test_timeout_does_not_compress_clock(self):
        a = np.zeros((1, 2, 4), dtype=int)
        b = a+4
        data = d.Trials(a, b, np.tile([4, 0, -1, 4], (1, 2, 1)), a,
                        np.tile([0, 0, 4, 0], (1, 2, 1)), np.array([[1, 2]]), np.ones((1, 2)))
        exact = d.histories(data, "disjoint", "split2")
        shifted = d.histories(data, "disjoint", "split1")
        skipped = d.histories(data, "disjoint", "split2", skip_timeout=True)
        self.assertEqual(exact[0, 2, 3], 0)
        self.assertEqual(exact[0, 3, 3], -.25)
        self.assertEqual(shifted[0, 3, 3], .25)
        self.assertEqual(skipped[0, 3, 3], 0)
        self.assertEqual(exact[0, 3, 0], 0)

    def test_sign_equivariance(self):
        example1 = example()
        example2 = example1._replace(a=example1.b, b=example1.a)
        for kind in ("sum1", "split2"):
            x1, x2 = [d.histories(t, "disjoint", kind) for t in (example1, example2)]
            np.testing.assert_allclose(x1, -x2)
            z1 = d._people(x1, example1.a[:, 1], example1.choice[:, 1])[0]
            z2 = d._people(x2, example2.a[:, 1], example2.choice[:, 1])[0]
            np.testing.assert_allclose(z1, z2)

    def test_participants_have_equal_weight_despite_missed_choices(self):
        q = example()
        q.choice[0, 1, 1:5] = -1
        x = d.histories(q, "disjoint", "sum1")
        z, ids, w = d._people(x, q.a[:, 1], q.choice[:, 1])
        np.testing.assert_allclose(np.bincount(ids, weights=w), 1.)
        beta = d._fit(z, w)
        gradient = .001*beta-z.T@(w/(1+np.exp(z@beta)))/w.sum()
        self.assertLess(np.linalg.norm(gradient), 1e-8)

    def test_neither_donor_session_saw_the_test_path(self):
        q = example()
        for j in (0, 1):
            test = []
            for path, a, b in d._folds(q.walk, j):
                self.assertTrue(np.all(q.walk[a] != path))
                self.assertTrue(np.all(q.walk[b, j] == path))
                self.assertFalse(set(a) & set(b))
                test.extend(b)
            self.assertEqual(sorted(test), list(range(18)))

    def test_full_deletion_matches_explicit_retraining(self):
        context = patch.object(d, "CUT", 8)
        context.start()
        self.addCleanup(context.stop)
        q = example()
        q.choice[0, 0, 8:] = -1
        for first in (False, True):
            scores = d._crossfit(q, d.STYLES, "sum2", .25, False, True, first)
            for i in [0, 5, 14]:
                reduced = d.Trials(*(np.delete(x, i, axis=0) for x in q))
                manual = d._crossfit(reduced, d.STYLES, "sum2", .25, False, False, first)
                np.testing.assert_allclose(manual[0], np.delete(scores[i+1], i, axis=0), atol=1e-8)
                self.assertTrue(np.isnan(scores[i+1, i]).all())
            self.assertTrue(np.isnan(scores[0, 0, 0]))

    def test_missing_last_window_is_per_session(self):
        q = example()
        q.choice[2, 0, 8:] = -1
        with patch.object(d, "CUT", 8):
            out = d.study(q)
        self.assertEqual(out["counts"]["conjoint"]["test_people"], 17)
        self.assertEqual(out["primary"]["gain"]["separate_channels"]["n"], 18)
        self.assertEqual(out["interaction"]["0.25"]["n"], 17)
        self.assertEqual(out["sensitivity"]["paired"]["gain"]["timing_separated"]["n"], 17)
        for row in out["primary"]["gain"].values():
            self.assertLessEqual(row["family95"][0], row["ci95"][0])

    def test_summed_stream_is_invariant_to_zero_sum_cancellation(self):
        a, b = example(), example()
        a.immediate[:, :, :] = -a.delayed
        b.immediate[:, :, :] = b.delayed[:, :, :] = 0
        np.testing.assert_allclose(d.histories(a, "conjoint", "sum2"),
                                   d.histories(b, "conjoint", "sum2"))
        self.assertGreater(np.max(abs(d.histories(a, "disjoint", "split2")[:, :, 2:])), 0.)
