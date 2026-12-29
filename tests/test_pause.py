"""Decision, accounting and leakage checks for a one-block pause."""
import itertools
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import pause as p


@unittest.skipIf(np is None, "requires numpy and scipy")
class PauseTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(821)
        self.dev = self.make(15)
        self.test = self.make(6)

    def make(self, n):
        return p.st.r.Tree(self.rng.normal(size=(n, 32, 22)),
                           self.rng.normal(size=(n, 32)), self.rng.random(n))

    def test_weight_changes_sign_not_information(self):
        x = np.zeros((3, 1))
        d = np.array([1., 1., -4.])
        self.assertAlmostEqual(p.logistic(x, d, x, weighted=True)[0], np.log(.5))
        self.assertAlmostEqual(p.logistic(x, d, x, weighted=False)[0], np.log(2))
        for val in (-2., 0., 2.):
            z = p.logistic(x, np.full(3, val), x, weighted=True)
            np.testing.assert_array_equal(np.sign(z), np.sign(val))

    def test_exact_odds_tie_restores(self):
        train = self.make(40)
        train.info.fill(0.)
        train.gain.fill(0.)
        train.gain[:5, p.STARTS] = -6*35/65536
        train.gain[5:, p.STARTS] = 6*4/65536
        self.test.info.fill(0.)
        self.assertFalse(p.votes(train, self.test.info)["weighted"].any())

    def test_opportunity_cost(self):
        saved, missed, net = p.ledger(np.array([2., -1., 8.]),
                                      np.array([True, True, False]), .25)
        np.testing.assert_allclose(saved, [2, 0, 0])
        np.testing.assert_allclose(missed, [0, 1, 0])
        np.testing.assert_allclose(net, [1.75, -1.25, -.25])

    def test_same_people_same_starts_folds(self):
        calls = []

        def spy(x, y, z):
            calls.append(x.copy())
            return np.ones((*z.shape[:-1], 1, 2))

        self.dev.info[:, :, 4] = np.arange(15)[:, None]
        with patch.object(p.st.r, "value_net", side_effect=spy):
            got = p.votes(self.dev, self.test.info)
        self.assertFalse(got["gate"].any())
        for k, x in enumerate(calls[:5]):
            np.testing.assert_array_equal(x[:, 0], np.repeat(
                [i for i in range(15) if i % 5 != k], 4))
            np.testing.assert_array_equal(x[:, -4:], np.tile(np.eye(4), (12, 1)))

    def test_no_test_pooling_or_future_features(self):
        given = self.test.info.copy()
        before = p.votes(self.dev, given)
        given[:, 1] += 40.
        given[0, p.STARTS[1:]] = -100.
        given[1:] += 100.
        for name, rule in p.votes(self.dev, given).items():
            self.assertEqual(rule[0, 0], before[name][0, 0])

    def test_independent_ledger_and_exact_matching(self):
        # Three people, two visits each, four mutually exclusive starting points.
        decisions = self.rng.random((6, 4)) < .5
        rules = dict(gate=decisions, ridge=~decisions, restore=np.zeros_like(decisions))
        with patch.object(p, "votes", return_value=rules):
            losses, stats = p.replay(self.dev, self.test, 2)

        def loss(start, wait):
            prefix = bin(start)[2:]
            bits = prefix + ("0" if wait else "1") + "1"*(5-len(prefix))
            total = self.test.public.copy()
            for i, bit in enumerate(bits):
                if bit == "1":
                    total -= self.test.gain[:, int(bits[:i] or "0", 2)]/6
            return total

        now = np.stack([loss(j, False) for j in p.STARTS], 1)
        later = np.stack([loss(j, True) for j in p.STARTS], 1)
        expected = np.where(decisions, later, now).reshape(3, 8).mean(1) + p.st.COST
        np.testing.assert_allclose(losses["gate"], expected)
        np.testing.assert_allclose(losses["restore"], now.reshape(3, 8).mean(1))
        draws = [np.where(decisions.reshape(3, 8)[list(order)], later.reshape(3, 8),
                          now.reshape(3, 8)).mean(1) for order in itertools.permutations(range(3))]
        np.testing.assert_allclose(losses["shuffle"], np.mean(draws, axis=0)+p.st.COST)
        self.assertEqual(stats["switches"]["both"], 0)
        np.testing.assert_allclose(losses["either_shared"], later.reshape(3, 8).mean(1)
                                   + p.st.COST)
        np.testing.assert_allclose(losses["both_separate"], losses["restore"]+2*p.st.COST)
        np.testing.assert_allclose(losses["either_separate"]-losses["either_shared"],
                                   p.st.COST)
        for key in ("gate", "ridge"):
            self.assertAlmostEqual(stats[key]["net"],
                                   (losses["restore"]-losses[key]).mean())
            self.assertAlmostEqual(stats["switches"]["only"][key]["missed"],
                                   stats[key]["missed"])

    def test_person_block_bootstrap(self):
        x = np.arange(-4., 6.)
        res = p.contrast(x, np.tile(np.arange(10), (20, 1)))
        self.assertEqual(res["bottom"], -3.)
        self.assertEqual(res["worst"], -4.)
        self.assertEqual(res["improved"], 5)
        self.assertEqual(res["tied"], 1)
        self.assertEqual(res["lower"], x.mean())

    def test_zero_net_all_alarms_off(self):
        self.dev.gain.fill(0.)
        values, audit = p.replay(self.dev, self.test, 2)
        self.assertEqual(audit["gate"]["pauses"], 0)
        np.testing.assert_allclose(values["gate"]-values["restore"], p.st.COST)
        self.assertIsNone(p.report({"condition": (values, audit)})["passed"])
        self.assertFalse(p.report({k: (values, audit) for k in p.st.BASES})["passed"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            p.replay(self.dev, self.test, 4)
        with self.assertRaises(ValueError):
            p.votes(self.make(9), self.test.info)
        with self.assertRaises(ValueError):
            p.ledger(np.zeros(2), np.zeros(2), .1)
        self.test.info[0, 2, 4] = np.nan
        with self.assertRaises(ValueError):
            p.votes(self.dev, self.test.info)


if __name__ == "__main__":
    unittest.main()
