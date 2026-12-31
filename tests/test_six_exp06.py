import json
import math
import unittest
from statistics import fmean

from six_rounds import exp06 as e


class DriftExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = e.run()

    def test_replay_and_budget(self):
        self.assertEqual(json.loads(json.dumps(self.report, allow_nan=False)), e.run())
        self.assertEqual(len(self.report["results"]), 16)
        self.assertEqual(len(e.SLOTS), e.BUDGET)
        self.assertTrue(e.CAL <= min(e.SLOTS) < e.CHANGE < max(e.SLOTS) < e.END)
        for result in self.report["results"].values():
            arms = result["arms"]
            self.assertEqual(set(arms), set(e.CELLS + e.BASELINES))
            for cell in e.CELLS:
                reads, writes, probes = arms[cell][2:]
                self.assertTrue(0 < reads <= e.BUDGET)
                self.assertEqual(reads == e.BUDGET, cell[0] == "0")
                self.assertEqual(probes > 0, cell[0] == "1")
                self.assertGreater(writes, 0)
            self.assertLess(arms["111"][3], arms["110"][3])
            self.assertEqual(arms["full_read"][2], e.END - e.CAL)
            self.assertEqual(arms["no_memory"][2], 0)

    def test_paired_worlds(self):
        stable = list(e.stream(7, "A", 0, 0))
        for drift in e.DRIFTS.values():
            other = list(e.stream(7, "A", *drift))
            self.assertEqual(stable[:e.CHANGE], other[:e.CHANGE])
            for a, b in zip(stable, other):
                self.assertEqual((a[0], a[2], a[4], a[1] ^ a[3]),
                                 (b[0], b[2], b[4], b[1] ^ b[3]))

    def test_deliver_once_even_with_collisions_and_censoring(self):
        rows = [(.5, 1, 5 - t % 5, t % 2, .95) for t in range(e.END)]
        prior, targets, due = e.schedule(rows)
        self.assertEqual([len(batch) for batch in due if batch], [5] * (e.END // 5))
        self.assertEqual(len(due[e.END]), 5)
        self.assertEqual(sorted(i for batch in due for i, _, _ in batch), list(range(e.END)))
        for t, batch in enumerate(due):
            for i, label, quality in batch:
                self.assertEqual((t - i, label, quality), rows[i][2:])
        # Five calibration outcomes arrive at the first scored time.
        self.assertAlmostEqual(prior, 13 / 27)
        self.assertEqual(len(due[e.CAL]), 5)
        self.assertEqual(e.evaluate((prior, targets, due), "000")[3], e.END - e.CAL)

    def test_no_early_feedback_or_scoring_label_as_input(self):
        # Only the high-quality message can affect a filtered write.
        rows = [(.5, 1, 1, i % 2, .65) for i in range(e.END)]
        rows[e.CAL] = (.5, 1, 5, 1, .95)
        prior, targets, due = e.schedule(rows)
        first, second = e.SLOTS[:2]
        self.assertEqual(second, first + 5)
        self.assertFalse(any(i == first for batch in due[:second] for i, _, _ in batch))
        self.assertIn((first, 1, .95), due[second])
        before = .5 * (.5 + prior)
        after = .5 * (.5 + .85 * prior + .15)
        expected = -(math.log(before) + (e.BUDGET - 1) * math.log(after)
                     + (e.END - e.CAL - e.BUDGET) * math.log(.5))
        loss = e.evaluate((prior, targets, due), "001")[0]
        self.assertAlmostEqual(loss, expected / (e.END - e.CAL))
        with self.assertRaises(ValueError):
            e.schedule([(.5, 1, 0, 1, .95)])

    def test_independent_switches_and_paid_probe(self):
        first, second, third = e.SLOTS[:3]
        policies = {a: e.Policy(a, .9) for a in e.CELLS}
        for cell, policy in policies.items():
            self.assertAlmostEqual(policy.predict(first, .5), .7)
            self.assertEqual(policy.memory, .9)
            policy.observe([(first, 0, .95), (first + 1, 1, .65)])
            self.assertEqual(policy.writes, 1 if cell[2] == "1" else 2)
            p = policy.predict(second, .5)
            weight = .1 if cell[1] == "1" else .5
            mixed = .5 + weight * (policy.memory - .5)
            self.assertAlmostEqual(p, .5 if cell[0] == "1" else mixed)
            self.assertAlmostEqual(policy.predict(third, .5), mixed)
            self.assertEqual((policy.reads, policy.probes),
                             (2, 1) if cell[0] == "1" else (3, 0))

    def test_known_interactions(self):
        losses = {}
        for cell in e.CELLS:
            r, t, w = map(int, cell)
            losses[cell] = 1 + 2*r + 3*t + 4*w + 5*r*t + 6*r*w + 7*t*w + 8*r*t*w
        self.assertEqual([e.contrast(losses, term) for term in e.FACTORS],
                         [9.5, 11., 12.5, 9., 10., 11., 8.])

    def test_pooling_by_person(self):
        deltas = []
        for uid in range(e.N):
            values = []
            for g in e.GENERATORS:
                for drift in e.DRIFTS.values():
                    tape = e.schedule(e.stream(uid, g, *drift))
                    values.append(e.evaluate(tape, "111")[0] - e.evaluate(tape, "000")[0])
            deltas.append(fmean(values))
        mean = fmean(deltas)
        half = 1.96 * math.sqrt(sum((d - mean)**2 for d in deltas) / (e.N * (e.N - 1)))
        self.assertEqual(self.report["pooled"]["all_on_minus"]["000"],
                         [round(x, 8) for x in (mean, mean - half, mean + half)])


if __name__ == "__main__":
    unittest.main()
