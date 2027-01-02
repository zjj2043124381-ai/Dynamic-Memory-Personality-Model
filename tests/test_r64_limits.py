"""Independent arithmetic and endpoint checks for synthetic R64 limits."""

from itertools import product
import json
import unittest

from research.round64 import limits as s


class LimitTests(unittest.TestCase):
    def test_two_period_enumeration(self):
        for k, count in ((1, 1), (2, 14), (3, 46)):
            table = s.frontier(k)
            self.assertEqual(table["feasible"], count)
            independent = []
            for mask in product((0, 1), repeat=8):
                if sum(mask) != k:
                    continue
                d = 720 - sum(i * j for i, j in zip(mask, (80, 70, 110, 70, 55, 40, 25, 15)))
                c = 720 - sum(i * j for i, j in zip(mask, (50, 40, 60, 35, 25, 15, 5, 0)))
                if d <= 620 and c <= 660:
                    independent.append((d, c))
            self.assertEqual(len(independent), count)
        pairs = s.frontier(2)["frontier"]
        self.assertEqual([(x["seats"], x["debt"], x["charged"], x["worst_two"])
                          for x in pairs], [([1, 2], 570, 630, 110), ([1, 3], 530, 610, 120)])
        self.assertEqual(s.repair((1, 7))["charged"], 665)
        self.assertFalse(s.repair((1, 7))["feasible"])
        with self.assertRaises(ValueError):
            s.repair((1, 1))

    def test_extra_later_gain_is_not_constant(self):
        for seats, expected in [((1, 2), 455), ((1, 3), 435)]:
            new = s.repair(seats, True)
            self.assertEqual(new["debt"], expected)
            self.assertEqual(new["charged"], s.repair(seats)["charged"])

    def test_partial_identification_extremes(self):
        pop = s.service_bounds(s.OBSERVED)
        self.assertEqual(pop["served"], 3.75)
        self.assertEqual(pop["current_all"], 1.5)
        self.assertEqual(pop["eligible_if_served"], [-200 / 48, 440 / 48])
        self.assertEqual(pop["all_if_served"], [-10.5, 13.5])
        self.assertEqual(s.service_bounds((20, 10))["all_if_served"], [-6, 18])
        self.assertEqual(s.service_bounds((-5, -10))["all_if_served"], [-15, 9])
        for seen in (-20, 20):
            for off in (-20, 20):
                y = (120 + 16 * seen + 32 * off) / 80
                self.assertTrue(-10.5 <= y <= 13.5)

    def test_authority_is_separate_from_correctness(self):
        table = s.retrieval()
        for mode, n in [("exact", 3), ("with_neighbors", 5), ("all", 8), ("no_replay", 7)]:
            row = table[mode]
            self.assertEqual(row["hits"], n)
            self.assertEqual(row["coverage"], n / 8)
            self.assertAlmostEqual(row["per_query"], n * (.25 - .04 - .01) / 8)
        self.assertEqual(table["all"]["forbidden_exact"], 5 / 8)
        self.assertEqual(table["all"]["forbidden_neighbors_allowed"], 3 / 8)
        flipped = s.retrieval(True)
        self.assertEqual(flipped["with_neighbors"]["gain"], -.2)
        self.assertEqual(flipped["all"]["gain"], .4)
        self.assertEqual(flipped["exact"], table["exact"])

    def test_price_includes_cycles_and_retrain(self):
        self.assertEqual(s.closure_cost(), 95)
        for retrain, shared, first in [(False, False, 6), (True, False, 18), (True, True, 6)]:
            quoted = s.price(retrain, shared)
            self.assertEqual(quoted["min_queries"], first)
            def gap(n):
                return (quoted["fixed_index"] + n) - (quoted["fixed_scan"] + 10000 * n)
            self.assertGreater(gap(first - 1), 0)
            self.assertLessEqual(gap(first), 0)
        self.assertEqual(s.price(True)["index_minus_scan"]["18"], -9688)
        self.assertEqual(s.price()["index_minus_scan"]["6"], -9700)

    def test_mixture_and_equal_budgets(self):
        results = s.schools()
        self.assertEqual(results["school_means"], [5.6, 2, -1.6])
        self.assertEqual(results["pooled"], 1240 / 350)
        self.assertEqual(results["equal_school"], 2)
        self.assertFalse(results["all_nonnegative"])
        self.assertEqual(results["common_shared_share_for_zero"], "1/3")
        self.assertEqual(results["c_share_for_zero_at_a_b_2_to_1"], "11/15")
        for rule, expected, floor in (("equal_seats", 60, 24), ("proportional_seats", 106.8, 12)):
            row = results[rule]
            self.assertEqual(row["random_expected_total"], expected)
            totals = []
            fair = []
            for ns in product(*(range(n + 1) for n in row["seats"])):
                gains = [8 * a - 4 * (n - a) for n, a in zip(row["seats"], ns)]
                totals.append(sum(gains))
                if min(gains) >= 0:
                    fair.append(sum(gains))
            self.assertEqual(row["total_range"], [min(totals), max(totals)])
            self.assertEqual(min(fair), floor)
            self.assertEqual(row["min_total_nonnegative_each_school"], floor)

    def test_report_scope(self):
        result = s.report()
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual((result["status"], result["release"]), ("PARTIAL", "BLOCKED"))
        self.assertTrue(result["synthetic"])
