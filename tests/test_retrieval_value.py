"""Time order, matched budgets and participant-level scoring."""
from itertools import product
import json
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from dmpm import retrieval_value as v


def make(n, steps, seed=2):
    rng = np.random.default_rng(seed)
    action = rng.integers(1, 3, size=(n, steps))
    reward = rng.choice([-1, 1], size=action.shape)
    position = np.tile(np.arange(1, steps+1), (n, 1))
    return v.h.rep.Sequences(action, reward, position, np.arange(n))


@unittest.skipIf(np is None, "requires numpy")
class RetrievalTests(unittest.TestCase):
    def test_only_available_information(self):
        s = make(5, 24)
        altered = v.h.rep.Sequences(*(z.copy() for z in s))
        altered.action[:, 9:] = 3-altered.action[:, 9:]
        altered.reward[:, 9:] *= -1
        for a, b in zip(v._matrix(s)[:2], v._matrix(altered)[:2]):
            np.testing.assert_array_equal(a[:, :10], b[:, :10])
        cheap = v._matrix(s)[0]
        fields = v.features(cheap, np.zeros(s.action.shape))
        self.assertEqual(fields.shape, (5, 24, 11))
        np.testing.assert_allclose(fields[..., -2], .5)
        np.testing.assert_allclose(fields[..., -1], 0)

    def test_single_field_timing_and_positive_controls(self):
        base = make(5, 24)
        short, full, target = v._matrix(base)
        for t in (0, 9, 21, 23):
            for key in ("action", "reward"):
                with self.subTest(t=t, key=key):
                    changed = v.h.rep.Sequences(*(z.copy() for z in base))
                    field = getattr(changed, key)
                    field[:, t] = (3 if key == "action" else 0)-field[:, t]
                    x, z, y = v._matrix(changed)
                    expected = target.copy()
                    if key == "action":
                        expected[:, t] = 1-target[:, t]
                    np.testing.assert_array_equal(y, expected)
                    for a, b in ((short, x), (full, z)):
                        np.testing.assert_array_equal(a[:, :t+1], b[:, :t+1])
                        if t+1 < a.shape[1]:
                            self.assertFalse(np.array_equal(a[:, t+1], b[:, t+1]))

    def test_routing_prefix_independent_of_future_offers(self):
        offers = np.array(list(product([0, 1], repeat=6)))
        for k in range(7):
            for fill in (False, True):
                decisions = v.route(offers, k, fill=fill)
                for t in range(1, 6):
                    later = offers.copy()
                    later[:, t:] = 1-later[:, t:]
                    np.testing.assert_array_equal(
                        decisions[:, :t], v.route(later, k, fill=fill)[:, :t])

    def test_person_weighting_is_not_history_weighting(self):
        train, test = make(10, 24), make(3, 100, 3)
        duplicate = v.h.rep.Sequences(*(z[[0, 0, 1, 2]].copy() for z in test))
        a, b = (v.study(train, sample, draws=150) for sample in (test, duplicate))
        self.assertEqual((a["test_events"], b["test_events"]), (150, 200))
        self.assertEqual((a["test_people"], b["test_people"]), (3, 3))
        self.assertEqual(b["policies"]["fill_random"]["calls"], 40)
        for name, row in a["policies"].items():
            for key in ("raw", "charged"):
                self.assertAlmostEqual(row[key], b["policies"][name][key], places=12)
        for name, row in a["comparisons"].items():
            self.assertAlmostEqual(row["gain"], b["comparisons"][name]["gain"], places=12)

    def test_repeated_or_missing_scheduled_position(self):
        train, test = make(10, 24), make(3, 100, 3)
        test.position[0, 80] = 80
        with self.assertRaisesRegex(ValueError, "100 scheduled"):
            v.study(train, test, draws=150)

    def test_chronological_and_forced_budgets(self):
        offered = [[1, 0, 1, 1, 1], [0, 0, 0, 0, 0]]
        np.testing.assert_equal(v.route(offered, 2),
                                [[1, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
        np.testing.assert_equal(v.route(offered, 2, fill=True),
                                [[1, 0, 1, 0, 0], [0, 0, 0, 1, 1]])
        self.assertFalse(v.route(offered, 0, fill=True).any())
        with self.assertRaises(ValueError):
            v.route(offered, 6)

    def test_lottery_matches_all_reveal_orders(self):
        offers = np.array(list(product([0, 1], repeat=5)))
        for k in range(6):
            p = v.lottery(.5, 5, k)
            np.testing.assert_allclose(p, v.route(offers, k).mean(0))
        np.testing.assert_allclose(v.lottery(.5, 5, 2), [.5, .5, .375, .25, .15625])
        with self.assertRaises(ValueError):
            v.lottery(2., 5, 1)

    def test_weighted_cutoff_and_ties(self):
        self.assertEqual(v._cut(np.array([4, 1, 2]), np.array([.2, .3, .5]), .2), 2)
        self.assertEqual(v._cut(np.array([2, 2, 2]), np.ones(3)/3, .2), 2)

    def test_pair_sign_and_joint_width(self):
        table = {k: np.zeros(4) for pair in v.PAIRS for k in pair}
        table["skip"] = np.array([1., 0., -2., 2.])
        r = v.compare(table, 200)
        self.assertAlmostEqual(r["n128-skip"]["gain"], .25)
        self.assertEqual(r["n128-skip"]["people_better"], 2)
        self.assertEqual(r["n128-skip"]["worst"], -2.)
        self.assertEqual(r["n128-n32"]["upper"], r["n128-skip"]["upper"]-.25)
        with self.assertRaises(ValueError):
            v.compare(table, 3)

    def test_no_test_population_calibration(self):
        train = make(10, 24)
        test = make(4, 100, 3)
        a = v.study(train, test, draws=150)
        b = v.study(train, make(4, 100, 19), draws=150)
        json.dumps(a, allow_nan=False)
        self.assertEqual(a["thresholds"], b["thresholds"])
        self.assertEqual(a["development_rate"], b["development_rate"])
        self.assertEqual(a["test_events"], 200)
        self.assertEqual(a["development_events"], 120)
        self.assertEqual(len(a["comparisons"]), 8)
        for key, row in a["policies"].items():
            if key.startswith("fill_"):
                self.assertAlmostEqual(row["calls"], 40)
            self.assertLessEqual(row["calls"], 40+1e-12)
            self.assertAlmostEqual(row["charged"]-row["raw"], .005*row["calls"]/200)
        random = a["policies"]["fill_random"]
        self.assertAlmostEqual(random["raw"], .8*a["policies"]["skip"]["raw"]
                               +.2*a["always_consult_raw"])

    def test_bad_price_and_missing_fold(self):
        with self.assertRaises(ValueError):
            v.study(None, None, price=-.1)
        with self.assertRaises(ValueError):
            v._development(make(4, 24))
