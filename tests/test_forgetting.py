from itertools import product
from math import fsum, log
from unittest import TestCase, skipUnless

from dmpm import forgetting as f

try:
    import numpy as np
except ImportError:
    np = None


class ForgettingTests(TestCase):
    def test_bridge_changes_writing_after_matched_read(self):
        probe = f.bridge_probe()
        self.assertAlmostEqual(probe["masked"], probe["weakened"])
        self.assertNotAlmostEqual(probe["masked"], probe["mask_released"])
        first, second = probe["target_after"]
        self.assertGreater(first, .9)
        self.assertLess(second, .9)
        self.assertAlmostEqual(probe["target_only_gap"], .08544372927239818)
        for mode in ("direct", "fixed", "append"):
            null = f.bridge_probe(mode=mode)
            self.assertEqual(null["target_only_gap"], 0)

    def test_regime_scores_from_full_paths(self):
        result = f.regimes()
        # Independent calculation using complete paths and a prefix-only query.
        for name, truth in (("stable", [1]*12), ("switch", [1]*4+[-1]*8),
                            ("return", [1]*4+[-1]*4+[1]*4)):
            weighted = []
            for xs in product((-1, 1), repeat=12):
                good = sum(a == b for a, b in zip(xs, truth))
                mass = 3**good / 4**12
                risk = [(1 + 3**(truth[t]*(sum(xs[:4])+sum(xs[8:t]))))**-2
                        for t in range(8, 12)]
                weighted.append(mass*fsum(risk)/4)
            self.assertAlmostEqual(result[name]["index"][2], fsum(weighted))
            self.assertEqual(result[name]["all"][0], result[name]["restart"][0])
        self.assertEqual(result["switch"]["all"][2], result["return"]["all"][2])
        self.assertLess(result["stable"]["all"][2], result["stable"]["fade"][2])
        self.assertGreater(result["switch"]["all"][2], result["switch"]["fade"][2])
        self.assertLess(result["return"]["index"][2], result["return"]["fade"][2])


@skipUnless(np is not None, "NumPy required for public-data models")
class TailTests(TestCase):
    @staticmethod
    def sample(actions, rewards):
        from dmpm.replication import Sequences
        a, r = np.atleast_2d(actions), np.atleast_2d(rewards)
        n, w = a.shape
        return Sequences(a, r, np.broadcast_to(np.arange(1, w+1), (n, w)), np.arange(n))

    def test_matched_mass_by_explicit_weights(self):
        actions = [[2, 2, 1, 2, 1, 1, 2, 2]]*256
        rewards = list(product((-1, 1), repeat=8))
        seq = self.sample(actions, rewards)
        got = f.tails(seq)
        expected = np.zeros_like(got)
        for i, row in enumerate(rewards):
            for t in range(len(row)):
                for arm, sign in ((1, -1), (2, 1)):
                    xs = [v for j, v in enumerate(row[:t]) if actions[i][j] == arm]
                    if len(xs) < 2:
                        continue
                    w = []
                    for k in range(len(xs)-1):
                        pairs = list(zip(xs[k:], xs[k+1:]))
                        flips = sum(a != b for a, b in pairs)
                        w.append([1., .5**len(pairs), .25**flips, .25**(len(pairs)-flips)])
                    expected[i, t, :4] += sign * np.array(xs[:-1]) @ np.asarray(w)
                    expected[i, t, 4] += sign * np.mean(xs[:-1]) * sum(v[2] for v in w)
        np.testing.assert_allclose(got, expected, atol=1e-14)

    def test_prior_only_and_arm_exchange(self):
        a = np.array([2, 2, 1, 2, 2, 1, 1, 1, 2])
        r = np.array([-1, -1, 1, 1, -1, 1, -1, 1, 1])
        first = f._design(self.sample(a, r))
        np.testing.assert_allclose(first, -f._design(self.sample(3-a, r)))
        a[4:] = 3-a[4:]
        r[4:] *= -1
        np.testing.assert_allclose(first[:, :5], f._design(self.sample(a, r))[:, :5])

    def test_padding_is_not_a_memory(self):
        seq = self.sample([1, 2, 2, 1, 1, 2], [1, -1, 1, 1, -1, -1])
        masked = seq._replace(position=np.array([[1, 2, 3, 0, 0, 0]]))
        history = f.tails(masked)
        np.testing.assert_array_equal(history[:, 3], history[:, 5])

    def test_duplicate_forecasters_do_not_add_evidence(self):
        seq = self.sample([2]*24, [1]*24)
        slopes = np.zeros((13, 7))
        slopes[0] = log(3.)
        out = dict(zip(f.COLUMNS, f._score(seq, f._design(seq), slopes)[0]))
        self.assertAlmostEqual(out["pool"], -log(.75))
        self.assertAlmostEqual(out["pool"], out["recent"])
        self.assertAlmostEqual(out["mean_logit"], out["recent"])
        self.assertAlmostEqual(out["naive_sum"], log(1+3**-6))

    def test_refit_reproducible_and_tests_do_not_leak(self):
        from dmpm.replication import FILES
        rng = np.random.default_rng(19)
        samples = {name: self.sample(rng.integers(1, 3, (5, 24)),
                                     rng.choice([-1, 1], (5, 24))) for name in FILES}
        report = f.study(samples, draws=5, refit=True)
        self.assertEqual(report, f.study(samples, draws=5, refit=True))
        self.assertEqual(report["train_choices"], 120)
        self.assertEqual(report["files"]["P2017a"]["choices"], 60)
        samples["S2021p"] = self.sample([2]*24, [1]*24)
        self.assertEqual(report["files"]["P2017a"], f.study(samples, 5)["files"]["P2017a"])
        with self.assertRaises(ValueError):
            f.study(samples, 0)
