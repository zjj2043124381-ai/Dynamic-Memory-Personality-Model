"""Stopping-policy checks use small artificial trees, never an archive."""
import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import stopping as st


@unittest.skipIf(np is None, "requires numpy and scipy")
class StoppingTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(778)
        self.tree = self.fake(11)
        self.test = self.fake(8)

    def fake(self, n):
        return st.r.Tree(self.rng.normal(size=(n, 32, 22)),
                         self.rng.normal(size=(n, 32)), self.rng.random(n))

    def test_every_path_by_direct_enumeration(self):
        for j in st.STARTS:
            chain = st.chain(j)
            got = st.paths(self.tree, chain)
            for delay in range(len(chain)+1):
                bits = bin(j)[2:] + '0'*delay + '1'*(len(chain)-delay)
                self.assertEqual(len(bits), 6)
                earned = np.zeros(len(got))
                for i, bit in enumerate(bits):
                    if bit == '1':
                        earned += self.tree.gain[:, int(bits[:i] or '0', 2)]
                np.testing.assert_allclose(got[:, delay], self.tree.public-earned/6)

    def test_charges_and_tie(self):
        self.tree.gain[:] = 0.
        nodes = st.chain(2)
        wait, checks = st.decide(self.tree, self.test.info, nodes)
        np.testing.assert_array_equal(wait, 0)
        np.testing.assert_array_equal(checks, 1)
        # Reading at any opportunity is costly. No additional terminal decision.
        self.tree.gain[:] = -1.
        delay, calls = st.decide(self.tree, self.test.info, nodes)
        np.testing.assert_array_equal(delay, 4)
        np.testing.assert_array_equal(calls, 4)
        delay, calls = st.decide(self.tree, self.test.info, nodes, once=True)
        np.testing.assert_array_equal(delay, 1)
        np.testing.assert_array_equal(calls, 1)

    def test_continuation_changes_early_choice(self):
        self.tree.gain[:] = 0.
        # Waiting for two blocks costs 1 then saves 3, measured before fees.
        self.tree.gain[:, 2] = -2.
        self.tree.gain[:, 4] = -3.
        self.tree.gain[:, 8] = 1.
        self.tree.gain[:, 9] = 1.
        self.tree.gain[:, 5] = 1.
        nodes = st.chain(2)
        self.assertGreater(st.r.local_values(self.tree)[0, 2], 0)
        np.testing.assert_array_equal(st.decide(self.tree, self.test.info, nodes)[0], 2)
        np.testing.assert_array_equal(st.decide(self.tree, self.test.info, nodes, once=True)[0], 0)

    def test_only_reached_information_changes_action(self):
        info = self.test.info.copy()
        nodes = st.chain(2)
        orig = st.decide(self.tree, info, nodes)[0]
        info[:, 3:] *= -900.
        new = st.decide(self.tree, info, nodes)[0]
        np.testing.assert_array_equal(orig == 0, new == 0)
        info[:, 2, :9] += 900.
        a = st.decide(self.tree, self.test.info, nodes, features=st.PUBLIC)[0]
        b = st.decide(self.tree, info, nodes, features=st.PUBLIC)[0]
        np.testing.assert_array_equal(a == 0, b == 0)
        # Changing a different person's test inputs cannot move our decision.
        info = self.test.info.copy()
        info[1:] *= 999.
        self.assertEqual(st.decide(self.tree, info, nodes)[0][0], orig[0])

    def test_matched_exact(self):
        loss = self.rng.normal(size=(4, 4))
        delay = np.array([0, 2, 3, 1])
        expected = []
        for swapped in (False, True):
            d = delay[[2, 3, 0, 1]] if swapped else delay
            expected.append(loss[np.arange(4), d]+st.COST*np.minimum(d+1, 3))
        np.testing.assert_allclose(st.matched(loss, delay, 2), np.mean(expected, 0))

    def test_aggregation_and_hindsight(self):
        v, audit = st.replay(self.tree, self.test, 2)
        self.assertEqual(v["restore"].shape, (4,))
        for loss in v.values():
            self.assertTrue(np.all(v["hindsight"] <= loss+1.e-12))
        np.testing.assert_allclose(v["restore"]-v["stop"],
                                   audit["avoided"]-audit["missed"]-audit["charges"])
        res = st.report({k: (v, audit) for k in st.BASES})
        self.assertFalse(res["passed"])
        self.assertEqual(res["over"]["Q"]["mean"], 0.)
        self.assertIsNone(st.report({"condition": (v, audit)})["passed"])

    def test_one_check_and_forced_restart(self):
        # At the last node even a wait is one billed decision.
        self.tree.gain[:] = -1.
        v, audit = st.replay(self.tree, self.test, 2)
        np.testing.assert_array_equal(audit["repeated"], 0.75)
        np.testing.assert_allclose(v["cap"], v["one"])
        np.testing.assert_allclose(v["one"], v["matched_one"])
        np.testing.assert_allclose(v["never"]+audit["charges"], v["stop"])
        self.assertTrue(np.all(audit["charges"] > st.COST))
        with self.assertRaises(ValueError):
            st.matched(np.zeros((2, 3)), np.array([2, 0]), 1, once=True)

    def test_stopping_uses_only_development_gains(self):
        first = st.replay(self.tree, self.test, 2)[1]
        self.test.gain[:] *= -37.
        second = st.replay(self.tree, self.test, 2)[1]
        for key in ("waits", "rate", "charges", "repeated", "no_return"):
            np.testing.assert_array_equal(first[key], second[key])

    def test_boundaries(self):
        with self.assertRaises(ValueError):
            st.chain(4)
        with self.assertRaises(ValueError):
            st.replay(self.tree, self.test, 3)
        with self.assertRaises(ValueError):
            st.matched(np.zeros((3, 2)), np.zeros(3, int), 2)


if __name__ == "__main__":
    unittest.main()
