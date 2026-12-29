import unittest
from unittest.mock import patch
from itertools import product

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import renewal as r


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class Renewal(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(330)
        self.grid = (self.rng.uniform(.15, .85, (8, 150, 7)),
                     self.rng.integers(2, size=(8, 150)),
                     self.rng.integers(5, size=(8, 150)))
        self.target = tuple(x[:3].copy() for x in self.grid)

    def test_information_set_during_and_after_pause(self):
        other = tuple(x.copy() for x in self.target)
        other[0][:, 25:50, 1:] = .999
        with patch.object(r.g, "STEPS", 2):
            a, b = [r.build(self.grid, data) for data in (self.target, other)]
        # 10 = read probe, pause. 101 = same followed by recovery.
        for node in (2, 4, 5, 11, 23):
            np.testing.assert_array_equal(a.info[:, node], b.info[:, node])
            np.testing.assert_allclose(a.gain[:, node], b.gain[:, node], atol=1.e-14)
        self.assertFalse(np.allclose(a.info[:, 3], b.info[:, 3]))

    def test_decision_precedes_entire_block(self):
        changed = tuple(x.copy() for x in self.target)
        changed[0][:, 75:] = .98
        changed[1][:, 75:] = 1-changed[1][:, 75:]
        changed[2][:, 75:] = 0
        with patch.object(r.g, "STEPS", 2):
            a, b = [r.build(self.grid, data) for data in (self.target, changed)]
        np.testing.assert_array_equal(a.info[:, :8], b.info[:, :8])
        np.testing.assert_allclose(a.gain[:, :4], b.gain[:, :4])
        self.assertFalse(np.allclose(a.gain[:, 4:8], b.gain[:, 4:8]))

    def test_outcome_not_in_its_own_inputs(self):
        other = tuple(x.copy() for x in self.target)
        other[1][:, 50:] = 1-other[1][:, 50:]
        for node in (2, 3):
            np.testing.assert_array_equal(r.observed(self.target, node)[:, 0],
                                          r.observed(other, node)[:, 0])

    def test_full_path_reconstructs_published_guard(self):
        with patch.object(r.g, "STEPS", 3):
            tree = r.build(self.grid, self.target)
            locked = r.g.paid_path(self.grid, self.target)[:, :, 0]
        np.testing.assert_allclose(r.schedules(tree.gain)[:, -1], locked.mean(1), atol=1.e-14)
        np.testing.assert_allclose(tree.gain[:, [0, 1, 3, 7, 15, 31]],
                                   locked.reshape(3, 6, 25).mean(2), atol=1.e-14)

    def test_every_schedule_cost_when_prediction_identical(self):
        t = (np.full_like(self.target[0], .55), *self.target[1:])
        with patch.object(r.g, "STEPS", 2):
            menu = r.schedules(r.build(self.grid, t).gain)
        for k, z in enumerate(product([0, 1], repeat=5)):
            trace = (1,)+z
            restart = sum(a < b for a, b in zip(trace, z))
            self.assertEqual(r.payoff(k), (sum(trace), restart))
            expect = -((r.READ+r.CHECK)*sum(trace)+r.RESUME*restart)/6
            np.testing.assert_allclose(menu[:, k], expect, atol=1.e-14)

    def test_mask_to_plan_and_number_of_checks(self):
        rule = np.zeros((32, 32), bool)
        for i in range(32):
            for step in range(1, 6):
                rule[i, 2**(step-1):2**step] = bool(i & 2**(5-step))
        paths, cost = r.follow(rule)
        np.testing.assert_array_equal(paths, np.arange(32))
        np.testing.assert_allclose(cost, 5*r.CHECK/6)
        stops, charge = r.follow(rule, permanent=True)
        for k, s in enumerate(stops):
            text = format(k+32, "b")
            kept = len(text.split("0")[0])
            self.assertEqual(r.payoff(s), (kept, 0))
            self.assertAlmostEqual(charge[k], min(5, kept)*r.CHECK/6)

    def test_asymmetric_action_depends_on_previous_status(self):
        x = np.array([[[[1., 1.], [1., 1.], [0., 1.]],
                       [[1., 0.], [1., 1.], [1., 2.]]]])
        out = r.decide(x, np.array([1, 2]))
        np.testing.assert_array_equal(out, [[[False, True, False], [True, False, False]]])

    def test_no_returns_leave_recovery_error_undefined(self):
        tree = r.Tree(None, np.full((4, 32), .01), np.zeros(4))
        rule = np.ones((4, 32), bool)
        info = r.diagnostic(tree, rule, np.zeros((4, 32, 2)), *r.follow(rule),
                            r.schedules(tree.gain))
        self.assertEqual(info["restarts"], 0)
        self.assertIsNone(info["errors"]["resume"]["rate"])
        self.assertEqual(info["forced"]["now"], 4)
        self.assertAlmostEqual(info["forced"]["early"], -4*r.CHECK/6)
        self.assertEqual(info["switchable"], 0)

    def test_waiting_and_reopening_have_different_regrets(self):
        gain = np.zeros((2, 32))
        gain[:, 2] = [.06, -.06]
        tree = r.Tree(None, gain, np.zeros(2))
        rule = np.zeros((2, 32), bool)
        rule[1, 2] = True
        out = r.diagnostic(tree, rule, np.zeros((2, 32, 2)), *r.follow(rule),
                           r.schedules(gain))
        self.assertEqual(out["errors"]["resume"]["wrong"], 1)
        self.assertEqual(out["errors"]["wait"]["wrong"], 1)
        self.assertEqual(out["forced"]["helpful_now"], 1)
        self.assertEqual(out["forced"]["missed_now"], 1)
        self.assertEqual(out["forced"]["harmed_now"], 1)

    def test_crossfit_holds_every_person_out(self):
        dev = []
        def toy(train, target):
            a, b = train[0][:, 0, 0], target[0][:, 0, 0]
            self.assertEqual((len(a), len(b)), (6, 2))
            self.assertFalse(set(a) & set(b))
            dev.extend(b)
            return r.Tree(np.zeros((2, 32, 3)), np.zeros((2, 32)), b)
        with patch.object(r, "build", side_effect=toy):
            out = r.heldout(self.grid)
        np.testing.assert_array_equal(out.public, self.grid[0][:, 0, 0])
        self.assertEqual(len(dev), 8)

    def test_future_test_features_do_not_train_current_policy(self):
        data = r.Tree(self.rng.normal(size=(8, 32, 4)), self.rng.normal(size=(8, 32)), None)
        z = data.info.copy()
        z[:, 4:] *= 7
        result = r.learn(data, np.vstack([data.info, z]))
        np.testing.assert_allclose(result[:8, :4], result[8:, :4])
        self.assertTrue(np.isfinite(result).all() and (result >= 0).all())

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            r.observed(self.grid, 32)
        with self.assertRaises(ValueError):
            r.schedules(np.full((1, 32), np.nan))
        with self.assertRaises(ValueError):
            r.heldout(self.target)
        with self.assertRaises(ValueError):
            r.value_net(np.ones((6, 3)), np.zeros((6, 2)), np.ones((3, 3)))
