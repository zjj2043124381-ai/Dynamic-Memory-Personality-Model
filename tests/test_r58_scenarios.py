"""Independent checks of the R58 synthetic block calculations."""
from fractions import Fraction as F
from itertools import product
import json
import unittest

from research.round58 import scenarios as s


class ScenarioTests(unittest.TestCase):
    def test_first_decision_identical_and_truncation_not_visible(self):
        for bits in product(range(2), repeat=3):
            for d in s.DOSES:
                initial = s.path(bits[:1], "exit", d)
                for rule in s.RULES:
                    self.assertEqual(initial, s.path(bits[:1], rule, d))
                    full = s.path(bits, rule, d)
                    self.assertEqual(full[-1][:2], s.path(bits[:2], rule, d)[-1])
                    self.assertEqual(full[-1][0], d)
                    if rule == "exit":
                        self.assertEqual(full, initial)

    def test_direct_brier_and_fee_accounting(self):
        for n in (1, 2, 3):
            for bits in product(range(2), repeat=n):
                for rule in s.RULES:
                    for d in s.DOSES:
                        value, peak, bound, actions = s.path(bits, rule, d)
                        self.assertEqual(len(actions), 1 if rule == "exit" else n)
                        net = high = F(0)
                        for j, q in enumerate(actions):
                            p = F(1, 2) + F(q, 10**6)
                            net += 10**6 * (F(1, 4) - (bits[j]-p)**2) - 25 - 5*(j == 0)
                            high = max(high, -net)
                        self.assertEqual((value, peak), (net, high))
                        self.assertLessEqual(peak, bound)
                        self.assertLessEqual(bound, 8000)

    def test_retreat_covers_third_loss(self):
        hold = s.path((0, 0, 0), "hold", 3000)
        reselect = s.path((0, 1, 0), "reselect", 3000)
        self.assertEqual(hold[-1], (3000, 3000, 1500))
        self.assertEqual(reselect[-1], (3000, -3000, 1500))
        self.assertEqual(hold[:3], reselect[:3])
        self.assertEqual(hold[1], F(30401, 4))
        self.assertGreater(3*(3000+9+25)+5, 8000)

    def test_conditional_world_and_fee_counterexamples(self):
        table = s.report()["blocks"]
        for rule in s.RULES:
            a = table["sustained"]["1"]["3000"][rule]
            self.assertEqual(a["gain_micro"], 1461)
            self.assertEqual(a["harm_probability"], .25)
            self.assertEqual(a, table["reversal"]["1"]["3000"][rule])
            self.assertEqual(a, table["serial"]["1"]["3000"][rule])
        for world, best in (("sustained", "hold"), ("serial", "reselect"),
                            ("noise", "exit"), ("reversal", "exit")):
            trial = table[world]["3"]["3000"]
            self.assertEqual(max(trial, key=lambda k: trial[k]["gain_micro"]), best)
        self.assertEqual(table["noise"]["3"]["1500"]["hold"]["gain_micro"], -86.75)
        self.assertEqual(table["sustained"]["3"]["3000"]["hold"]["retreat_probability"],
                         1/16)
        self.assertLess(table["reversal"]["3"]["3000"]["hold"]["gain_micro"], 0)

    def test_reports_all_cells_and_json(self):
        rep = s.report()
        self.assertEqual(json.loads(json.dumps(rep, allow_nan=False)), rep)
        self.assertEqual((rep["status"], rep["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(sum(len(policy) for world in rep["blocks"].values()
                             for durations in world.values() for policy in durations.values()), 108)
        for args in (((1,), "bad", 750), ((1,), "hold", 100), ((), "exit", 3000)):
            with self.assertRaises(ValueError):
                s.path(*args)
