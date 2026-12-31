"""Independent prefix replay and accounting checks for the synthetic ledger."""

from itertools import combinations
from statistics import fmean
import unittest

from six_rounds import exp10 as e


class LedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = e.run()

    def test_people_and_cutoffs(self):
        for a, b in combinations((e.TRAIN, e.TEST, e.SHIFT), 2):
            self.assertTrue(set(a).isdisjoint(b))
        rows = list(e.ledger([0]))
        self.assertEqual([r.cutoff for r in rows], list(range(0, e.H * e.BLOCKS, e.H)))
        self.assertLessEqual(rows[-1].cutoff + e.H,
                             next(e.ledger(e.TEST, e.BLOCKS * e.H)).cutoff)

    def test_prefix_replay_and_sign(self):
        for row in e.ledger([0, 1]):
            self.assertEqual(len(row.future), e.H)
            for initial, mass, expected in ((1, 2, row.pause), (1 + 3 * row.archive, 5, row.restore)):
                predictions = [(initial + sum(row.future[:k])) / (mass + k) for k in range(e.H)]
                self.assertAlmostEqual(expected, fmean((y - p) ** 2
                                                       for y, p in zip(row.future, predictions)))
            net, forget, restore = row.target
            self.assertAlmostEqual(net, row.pause - row.restore - e.COST)
            self.assertAlmostEqual(forget - restore, net + e.COST)
            self.assertEqual(forget * restore, 0.)
        with self.assertRaises(ValueError):
            e.loss((0,) * (e.H - 1))

    def test_equal_count_permutation_expectation(self):
        from itertools import combinations
        gains = [.19, -.03, -.06, .01]
        observed = [True, False, False, True]
        options = [sum(gains[i] for i in pair) for pair in combinations(range(4), 2)]
        self.assertAlmostEqual(e.selection_gain(gains, observed),
                               (.20 - fmean(options)) / len(gains))
        self.assertEqual(e.selection_gain(gains, [True] * 4), 0.)
        self.assertAlmostEqual(e.selection_gain([x + 5 for x in gains], observed),
                               e.selection_gain(gains, observed))

    def test_brake_counts_paid_reads_and_eligible_skips_only(self):
        brake = e.FeedbackBrake()
        for v in [1., -1., 0.]:
            self.assertTrue(brake.choose(True))
            brake.finish_read(v)
        for _ in range(3):
            self.assertFalse(brake.choose(False))
            self.assertFalse(brake.choose(True))
        self.assertTrue(brake.choose(True))
        for v in [1., -1., 1.]:
            brake.finish_read(v)
        self.assertTrue(brake.choose(True))

    def test_same_person_reversal_preserves_pre_feedback_selection(self):
        test, flip = self.results["test"], self.results["paired_reversal"]
        self.assertEqual(test["policies"]["net_only"]["reads"], flip["policies"]["net_only"]["reads"])
        for r in (test, flip):
            a = r["policies"]["feedback"]
            self.assertLessEqual(a["reads"], r["policies"]["net_only"]["reads"])
            self.assertAlmostEqual(a["loss"] + r["feedback_vs"]["pause"]["gain"],
                                   r["policies"]["pause"]["loss"])

    def test_cutoff_invariance(self):
        model = e.fit(e.ledger(range(10)))
        for a, b in zip(e.ledger([99]), e.ledger([99], reversal=True)):
            self.assertEqual(a.metadata, b.metadata)
            self.assertEqual(a.archive, b.archive)
            self.assertEqual(a.future, tuple(1 - y for y in b.future))
            self.assertNotEqual(a.target, b.target)
            self.assertEqual(e.decide(model, a.metadata), e.decide(model, b.metadata))

    def test_three_heads_fit_training_cells(self):
        rows = list(e.ledger(range(8)))
        prior, table = e.fit(rows)
        for j in range(3):
            self.assertAlmostEqual(prior[j], fmean(r.target[j] for r in rows))
            for key, v in table.items():
                labels = [r.target[j] for r in rows if r.metadata == key]
                self.assertAlmostEqual(v[j], fmean(labels + [prior[j]] * 8))

    def test_policy_accounting(self):
        for setting in ("test", "reversal"):
            result = self.results[setting]
            reports = result["policies"]
            self.assertEqual(reports["full"]["reads"], result["blocks"])
            self.assertEqual(reports["pause"]["reads"], 0)
            for p, r in reports.items():
                self.assertAlmostEqual(r["cost_per_block"], e.COST * r["reads"] / result["blocks"])
                self.assertAlmostEqual(r["loss"], reports["pause"]["loss"]
                                       - reports["pause"]["false_forget"] + r["false_forget"]
                                       + r["false_restore"] + r["cost_per_block"])
                if p != "net_only":
                    c = result["net_only_vs"][p]
                    self.assertAlmostEqual(c["gain"], r["loss"] - reports["net_only"]["loss"])
                    self.assertLessEqual(c["harmed"], result["people"])


if __name__ == "__main__":
    unittest.main()
