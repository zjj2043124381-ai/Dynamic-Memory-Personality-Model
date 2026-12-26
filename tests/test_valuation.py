"""Independently verify the two objectives of the finite valuation benchmark."""
import json
import math
import unittest
from fractions import Fraction as F
from itertools import combinations

from dmpm import valuation as v


class ValuationTest(unittest.TestCase):
    def test_signal_bayes_and_direction_at_fixed_price(self):
        x = v.signal_example()
        self.assertEqual((x["positive"], x["plus"], x["minus"]),
                         (F(3, 5), F(8, 9), F(1, 3)))
        self.assertEqual(x["positive"] * x["plus"] +
                         (1 - x["positive"]) * x["minus"], x["prior"])
        self.assertEqual(x["value_of_signal"], F(5, 108))
        self.assertEqual(x["wrong_equal_weight"], F(7, 648))
        self.assertLess(x["wrong_equal_weight"], F(1, 50))
        self.assertGreater(x["value_of_signal"], F(1, 50))

    def test_value_below_inside_above(self):
        for i in range(11):
            p = F(i, 10)
            # Trapezoids integrate max(p, r) exactly when p is a grid point.
            points = [max(p, F(j, 10)) for j in range(1, 10)]
            expected = (points[0] + points[-1] + 2 * sum(points[1:-1])) / 16
            self.assertEqual(v.value(p), expected)

    def test_all_partitions_by_action_integration_and_entropy(self):
        def entropy(p):
            return -p * math.log(p) - (1 - p) * math.log(1 - p)

        n = sum(v.COUNTS)
        self.assertEqual(n, 144)
        correction = 0
        for k in range(1, 8):
            for cuts in combinations(range(1, 7), k - 1):
                result = v.costs(cuts)
                loss, regret = [], F(0)
                for i, (w, p) in enumerate(zip(v.COUNTS, v.PROB)):
                    q = result["levels"][sum(c <= i for c in cuts)]
                    # Choosing the wrong action is costly only between p
                    # and q. Both thresholds lie inside the sure-payoff window.
                    regret += w * (p - q) ** 2 * F(5, 8)
                    loss.append(w * (entropy(q) - entropy(p)))
                self.assertEqual(result["regret"], regret / n)
                self.assertAlmostEqual(result["kl"], math.fsum(loss) / n, places=14)
                correction += 1
        self.assertEqual(correction, 64)

    def test_four_state_optima_disagree(self):
        f = v.frontier(4)
        self.assertEqual(f["kl"]["cuts"], (2, 4, 5))
        self.assertEqual(f["regret"]["cuts"], (3, 4, 5))
        self.assertLess(f["kl"]["kl"], f["regret"]["kl"])
        self.assertLess(f["regret"]["regret"], f["kl"]["regret"])
        self.assertAlmostEqual(float(f["regret"]["regret"]), .0017876987735143764)

    def test_nested_budgets_and_full_memory(self):
        levels = [v.frontier(k) for k in range(1, 8)]
        self.assertEqual(levels[1]["kl"]["cuts"], (3,))
        self.assertAlmostEqual(levels[1]["kl"]["kl"], .03398451516575393)
        for metric in ("regret", "kl"):
            losses = [x[metric][metric] for x in levels]
            self.assertEqual(losses, sorted(losses, reverse=True))
            self.assertEqual(losses[-1], 0)
        self.assertEqual(levels[-1]["kl"]["levels"], v.PROB)

    def test_irrelevant_window_has_only_one_best_action(self):
        x = v.frontier(3, window=(F(0), F(1, 10)))
        self.assertEqual(x["regret"]["regret"], 0)
        self.assertEqual(x["regret"]["cuts"], (1, 2))
        self.assertGreater(x["kl"]["kl"], 0)

    def test_multiplicity_feasibility_is_not_power(self):
        x = v.screening(16)
        self.assertAlmostEqual(x["radius"], 3.01847692551873)
        self.assertGreater(x["radius"], math.log(19))
        self.assertFalse(x["can_clear"])
        self.assertTrue(v.screening(17)["can_clear"])
        self.assertTrue(v.screening(16, tests=1)["can_clear"])

    def test_reject_invalid_inputs(self):
        for cuts in [(1, 1), (2, 1), (0,), (7,), (True,), (1.5,)]:
            with self.assertRaises(ValueError):
                v.costs(cuts)
        for counts in [(1,) * 6, (1,) * 6 + (0,), (2.0,) * 7]:
            with self.assertRaises(ValueError):
                v.costs((), counts)
        for k in (True, 0, 8, 1.5):
            with self.assertRaises(ValueError):
                v.frontier(k)
        for p, window in [(-.1, v.WINDOW), (1.1, v.WINDOW),
                          (.5, (0, 0)), (.5, (1, 0)), (.5, (0, 1.5))]:
            with self.assertRaises(ValueError):
                v.value(p, window)
        for args in ((0,), (1, 0), (1, 1, 1), (1, 1, 0), (True,)):
            with self.assertRaises(ValueError):
                v.screening(*args)

    def test_demo_is_serializable(self):
        obj = json.loads(json.dumps(v.demo(), default=float, allow_nan=False))
        self.assertEqual(obj["encoders"]["4"]["kl"]["cuts"], [2, 4, 5])
        self.assertFalse(obj["feasibility"]["can_clear"])


if __name__ == "__main__":
    unittest.main()
