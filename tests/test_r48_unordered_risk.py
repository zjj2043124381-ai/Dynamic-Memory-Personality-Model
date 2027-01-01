"""Synthetic checks for exploratory per-account risk. No external data."""
import unittest

from research.round48.unordered_risk import summarize


def compare(candidate, control, prior, split=2):
    return summarize({"ref": control, "unordered": candidate}, prior, split)["ref"]


class UnorderedRiskTests(unittest.TestCase):
    def test_one_account_one_vote_and_signed_contrasts(self):
        scores = {"ref": [.4, .1, .5, .3, .1], "unordered": [.1, .3, .1, .2, .1]}
        rows = summarize(scores, [.2]*5, 2)
        r, own = rows["ref"], rows["unordered"]
        self.assertAlmostEqual(r["A"], .25)
        self.assertAlmostEqual(r["B"], .3)
        self.assertAlmostEqual(r["mean"], .28)
        self.assertAlmostEqual(r["delta_mean"], own["mean"] - r["mean"])
        self.assertEqual((r["above_prior"], own["above_prior"]), (3, 1))
        self.assertEqual((r["spared"], r["new"], r["better"], r["worse"]), (3, 1, 3, 1))
        self.assertEqual(r["crossing_delta"], -2/5)
        self.assertFalse(own["joint_point"])
        for k in ("spared", "new", "better", "worse", "paired_tail",
                  "marginal_tail_delta", "crossing_delta", "delta_mean"):
            self.assertEqual(own[k], 0)

    def test_fractional_paired_tail_catches_moved_loss(self):
        # The two largest losses move to different people while the margin improves.
        ref = [.6, .5, .1, .1] + [.2]*17
        cand = [.1, .1, .5, .4] + [.1]*17
        r = compare(cand, ref, [.15]*21, 4)
        self.assertAlmostEqual(r["paired_tail"], (20*.4+.3)/21)
        self.assertAlmostEqual(r["marginal_tail_delta"], -.1)
        self.assertFalse(r["joint_point"])

    def test_joint_requires_both_banks_fewer_crossings_and_both_tails(self):
        control = [.1, .1, .1, .1]
        self.assertTrue(compare([.09]*4, control, [.09]*4)["joint_point"])
        self.assertFalse(compare([.09]*4, control, [.2]*4)["joint_point"])
        self.assertFalse(compare([.09, .09, .1, .1], control, [.09]*4)["joint_point"])
        # Mean, crossing rate and paired tail improve or pass, marginal tail fails.
        r = compare([.102, .08, .09, .09], control, [.09]*4)
        self.assertLess(r["paired_tail"], .01)
        self.assertGreater(r["marginal_tail_delta"], .001)
        self.assertFalse(r["joint_point"])

    def test_eps_is_strict_and_negative_paired_tail_is_not_clamped(self):
        r = compare([0.]*4, [0., 1e-14, 2e-14, 3e-14], [0.]*4)
        self.assertEqual((r["above_prior"], r["better"], r["spared"]), (2, 2, 2))
        self.assertEqual(compare([0.]*20, [.25]*20, [.1]*20)["paired_tail"], -.25)

    def test_reject_misaligned_or_invalid_losses_and_empty_banks(self):
        for control, split in (([0.], 1), ([0., float("nan")], 1), ([0., 1.], 0),
                               ([0., 1.], 2), ([0., 1.1], 1)):
            with self.assertRaises(ValueError):
                compare([0., 0.], control, [0., 0.], split)
        with self.assertRaises(ValueError):
            summarize({"ref": [0., 1.]}, [0., 1.], 1)
