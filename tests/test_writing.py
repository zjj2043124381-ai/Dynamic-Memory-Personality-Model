"""The new-topic forecast has no access to test decisions or author labels."""
import math
import unittest
from unittest.mock import patch

from dmpm import writing as w


class WritingTest(unittest.TestCase):
    def test_reference_cases_and_no_negative_imputation(self):
        # Frozen synthetic fixture. No real individual is represented.
        rows = [(1, 1, 1, 1), (2, 1, 1, 0), (1, 1, 2, None), (2, 1, 2, None),
                (1, 1, 4, None), (1, 5, 3, 1), (1, 5, 8, None), (1, 7, 2, 1),
                (1, 7, 1, 1), (2, 7, 8, 0), (1, 5, 5, 1), (2, 1, 6, 1)]
        for p, period, slot, outcome in rows:
            event = w.trial(35, p, period, slot)
            self.assertEqual(event.verify, outcome)
            self.assertEqual(event.opportunity == "observed", outcome is not None)
        self.assertEqual(w.trial(35, 1, 1, 4).opportunity, "missing")
        self.assertEqual(w.trial(35, 2, 1, 2).opportunity, "not_offered")
        self.assertEqual(w.trial(35, 1, 1, 1).style, w.trial(35, 2, 1, 1).style)

    def test_redacted_unwritten_and_edited_are_absent(self):
        for person, period, slot in ((1, 5, 3), (2, 7, 8), (1, 5, 8), (1, 5, 5)):
            self.assertIsNone(w.trial(35, person, period, slot).statement)
        self.assertEqual(w._signal(None), 0)
        self.assertEqual(w._action(w.trial(35, 1, 1, 4)), 0)

    def test_topic_and_time_separation(self):
        used = set()
        with patch.object(w, "trial", wraps=w.trial) as spy:
            w.history(35, 1)
            self.assertEqual(spy.call_count, 32)
            self.assertEqual({call.args[2] for call in spy.call_args_list}, {1, 2, 3, 4})
        for period in range(1, 7):
            for slot in range(1, 9):
                used.add(w.trial(35, 1, period, slot).topic)
        test = [r.topic for r in w._test(35, 1)]
        self.assertEqual(test, [13, 14, 15, 16])
        self.assertFalse(used.intersection(test))

    def test_independent_product_posterior(self):
        mass = [.5, .5]
        for period in range(1, 5):
            for slot in range(1, 9):
                event = w.trial(35, 1, period, slot)
                for i, sign in enumerate((-1, 1)):
                    if event.verify is not None:
                        prob = .5 + .20 * sign + .08 * event.context
                        mass[i] *= prob if event.verify else 1 - prob
                    if event.statement is not None:
                        mass[i] *= .82 if event.statement == sign else .18
        for x in (-1, 1):
            expected = sum(prob * (.5 + .20 * sign + .08 * x)
                           for prob, sign in zip(mass, (-1, 1))) / sum(mass)
            self.assertAlmostEqual(expected, w.predict(x, sum(w.history(35, 1))))

    def test_person_weighted_results(self):
        result = w.evaluate(35)
        self.assertEqual(result["authors"], 120)
        self.assertEqual(result["outcomes"], {"observed": 400, "missing": 38,
                                             "not_offered": 42})
        self.assertEqual(result["current_text"], 295)
        self.assertAlmostEqual(result["gain"], .002751095308115, places=12)
        self.assertLess(result["pair_interval"][0], 0)
        self.assertGreater(result["pair_interval"][1], 0)
        scores = result["brier"]
        self.assertGreater(scores["current_only_old_scale"], scores["context"])
        self.assertLess(scores["current_only_known_scale"], scores["context"])

    def test_paired_resampling_preserves_multiplicity(self):
        self.assertEqual(w._interval([[.25, .25], [.25]], 12), [.25, .25])
        self.assertEqual(w._interval([[-1], [2]], 12), [-1., 2.])

    def test_boundaries(self):
        self.assertAlmostEqual(w.predict(1, 1e6), .78)
        self.assertAlmostEqual(w.predict(-1, -1e6), .22)
        for x, z in ((0, 1), (True, 2), (1, math.inf), (-1, math.nan)):
            with self.assertRaises(ValueError):
                w.predict(x, z)
        for args in ((35, 0, 2, 3), (35, 1, 9, 3), (35, 1, 1, 0), (True, 1, 1, 1)):
            with self.assertRaises(ValueError):
                w.trial(*args)


if __name__ == "__main__":
    unittest.main()
