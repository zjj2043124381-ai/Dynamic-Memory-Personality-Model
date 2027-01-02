from itertools import product
from unittest import TestCase

from research.round57 import stress as s


class SourceTests(TestCase):
    def test_source_not_value_defines_duplicates(self):
        state = (1, 0)
        self.assertEqual(s.revise(state, 0, 1, "source"), (state, 5))
        self.assertEqual(s.revise(state, 2, 1, "source"), ((1, 0, 1), 30))
        self.assertEqual(s.revise(state, 0, 0, "source"), ((0, 0), 30))
        self.assertEqual(s.revise(state, 0, 0, "append"), ((1, 0, 0), 30))
        with self.assertRaises(ValueError):
            s.revise(state, 3, 0, "source")

    def test_identical_packets_can_have_opposite_truth(self):
        good = {(h, k, b) for _, h, k, b, _, _ in s.generate(2, "fix", "stable")}
        bad = {(h, k, b) for _, h, k, b, _, _ in s.generate(2, "false_fix", "stable")}
        self.assertEqual(good, bad)

    def test_mass_and_deterministic_fees(self):
        for n, regime in product(s.HISTORY, s.REGIMES):
            dup = s.cell(n, "copy", regime)["source"]
            self.assertEqual(dup["raw_by_step"], [0, 0, 0])
            self.assertEqual(dup["net_three"], -5)
            independent = s.cell(n, "independent", regime)
            self.assertEqual(independent["append"], independent["source"])
            self.assertEqual(independent["source"]["fee_micro"], 30)

    def test_short_history_reversal_only_changes_future_value(self):
        stable, reverse = [s.cell(1, "fix", reg)["source"] for reg in s.REGIMES]
        self.assertEqual(stable["raw_by_step"][0], reverse["raw_by_step"][0])
        self.assertGreater(stable["net_three"], 0)
        self.assertLess(reverse["net_three"], 0)

    def test_oldest_revision_ages_out_without_refresh(self):
        for regime in s.REGIMES:
            raw = s.cell(5, "fix", regime)["source"]["raw_by_step"]
            self.assertEqual(raw[1:], [0, 0])

    def test_brute_force_entire_realized_error_tree(self):
        # Integrate all three actual outcomes independently, without using p
        # as a score. Compare against the conditional-risk sum.
        for kind, regime in product(s.KINDS, s.REGIMES):
            out = s.cell(1, kind, regime)
            for arm in s.ARMS:
                total = 0.
                for mass, history, key, bit, later, rates in s.generate(1, kind, regime):
                    new, fee = s.revise(history, key, bit, arm)
                    for last in (0, 1):
                        delta = -fee
                        for i, y in enumerate(later + (last,)):
                            a, b = history + later[:i], new + later[:i]
                            delta += 1e6 * ((s.forecast(a)-y)**2 - (s.forecast(b)-y)**2)
                        total += mass * (rates[-1] if last else 1-rates[-1]) * delta
                expected = total / (2 * 5 ** (3 + (kind == "independent")))
                self.assertAlmostEqual(expected, out[arm]["net_three"], places=5)
