from fractions import Fraction as F
from itertools import permutations, product
from math import comb
from unittest import TestCase

from dmpm import coordination as c


class CoordinationTests(TestCase):
    def test_delivery_order_and_duplicate_invariance(self):
        rows = [c.Report("v", "a", 1), c.Report("v", "b", -1), c.Report("v", "a", 1)]
        for incoming in permutations(rows):
            self.assertEqual(c.merge("v", {"a", "b"}, incoming), (("a", 1), ("b", -1)))
        self.assertEqual(c.merge("v", (), ()), ())

    def test_reject_stale_conflicting_or_ineligible_input(self):
        good = c.Report("v", "a", 1)
        for bad in (c.Report("v", "a", -1), c.Report("old", "a", 1),
                    c.Report("v", "x", 1), c.Report("v", "a", True),
                    c.Report("v", "a", 0)):
            for batch in ([good, bad], [bad, good]):
                with self.assertRaises(ValueError):
                    c.merge("v", ["a"], batch)
        for roots in ("a", [""]):
            with self.assertRaises(ValueError):
                c.merge("v", roots, [])

    def test_correction_drops_stale_derivative(self):
        states = c.versions()
        self.assertEqual(states["initial"], ["note", "old", "separate"])
        self.assertEqual(states["corrected"], ["new", "separate"])
        self.assertEqual(states["withdrawn"], ["separate"])
        with self.assertRaises(ValueError):
            c.merge("next", states["corrected"], [c.Report("next", "note", 1)])

    def test_memory_classes_independent_reconstruction(self):
        classes = c.memory_classes()
        self.assertEqual([classes[k]["states"] for k in ("now", "first", "any")], [7, 12, 64])
        self.assertEqual([classes[k]["bits"] for k in ("now", "first", "any")], [3, 4, 6])
        for xs in product(c.SIGNS, repeat=6):
            reduced = [sum(xs[:i]+xs[i+1:]) for i in range(6)]
            self.assertEqual(tuple(sum(xs)-k for k in reduced), xs)

    def test_one_snapshot_vs_serial_writes(self):
        order = c.batch_order()
        self.assertEqual(order["batch_ab"], order["batch_ba"])
        self.assertNotAlmostEqual(order["serial_ab"], order["serial_ba"])
        self.assertAlmostEqual(order["batch_ab"], .9322977828746177)

    def test_binomial_baseline(self):
        # Condition on +, use the number of positive observations as statistic.
        for name, n in (("one", 1), ("uneven", 4), ("six", 6)):
            result = c.committee(name)
            risk = sum(comb(n, k)*3**k/4**n/(1+3**(2*k-n))**2 for k in range(n+1))
            self.assertAlmostEqual(result["risk"]["once_per_root"], risk)
            self.assertAlmostEqual(result["risk"]["joint"], risk)
            self.assertAlmostEqual(result["error_if_unanimous"], 1/(1+3**n))

    def test_source_ids_do_not_imply_independence(self):
        row = c.committee("six", F(1, 2))
        self.assertGreater(row["risk"]["once_per_root"], row["risk"]["joint"])
        self.assertAlmostEqual(row["error_if_unanimous"], (4**5+1)/(4**6+3**6+1))
        common = c.committee("six", F(1))
        self.assertEqual(common["agreement"], 1)
        self.assertEqual(common["error_if_unanimous"], .25)
        self.assertAlmostEqual(common["risk"]["joint"], .1875)
        self.assertGreater(common["risk"]["naive_sum"], .24)

    def test_value_of_reading_and_cost(self):
        self.assertEqual(c.allocate(F(1))["reads"], 1)
        self.assertEqual(c.allocate(cost=F(1, 16), shared=F(1))["reads"], 0)
        self.assertEqual(c.allocate(cost=F(0))["reads"], 6)
        for rho in (F(0), F(1, 2), F(1)):
            opt = c.allocate(rho)
            self.assertLessEqual(opt["total"], .1875+.01)
            self.assertLessEqual(opt["total"], c.committee("six", rho)["risk"]["joint"]+.06)
            self.assertAlmostEqual(opt["total"], opt["risk"]+.01*opt["reads"])
        with self.assertRaises(ValueError):
            c.allocate(cost=-1)
        with self.assertRaises(ValueError):
            c.committee("one", shared=1.1)
