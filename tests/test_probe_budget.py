"""Exact checks and a counterexample to treating repetitions as new probes."""
import unittest
from fractions import Fraction as F
from itertools import product
from math import comb

from dmpm import probe_budget as p


class ProbeBudgetTest(unittest.TestCase):
    def test_tied_likelihood_split(self):
        self.assertEqual(p.decision24(10, 9), "A")
        self.assertEqual(p.decision24(9, 8), "abstain")
        counts = {"A": 0, "B": 0, "abstain": 0}
        for x, y in product(range(13), repeat=2):
            answer = p.decision24(x, y)
            counts[answer] += 1
            mirror = {"A": "B", "B": "A", "abstain": "abstain"}[answer]
            self.assertEqual(mirror, p.decision24(y, x))
        self.assertEqual(counts, dict(A=68, B=68, abstain=33))

    def test_independent_binomial_masses(self):
        def weight(k, prob):
            return comb(12, k) * prob**k * (1 - prob)**(12 - k)

        a = [weight(x, F(9, 10)) for x in range(13)]
        b = [weight(y, F(7, 10)) for y in range(13)]
        tail = sum(a[x] * b[y] for x in range(13) for y in range(x - 1))
        correct = tail + a[10] * b[9] + a[11] * b[10]
        self.assertEqual(correct, F(801134127560055165268914, 10**24))
        row = p.witnesses()["joint24"]["A"]
        self.assertEqual(row["correct"], correct)
        self.assertEqual(row["wrong"], F(48767331509820675997714, 10**24))

    def test_all_witnesses_meet_two_unconditional_bounds(self):
        for by_world in p.witnesses().values():
            for row in by_world.values():
                self.assertEqual(sum(row.values()), 1)
                self.assertGreaterEqual(row["correct"], F(4, 5))
                self.assertLessEqual(row["wrong"], F(1, 20))
        self.assertGreater(p.repeated_items()["error_given_decision"], F(1, 20))

    def test_exclusions(self):
        bounds = p.smaller_budgets()
        self.assertAlmostEqual(float(bounds["through23"]), .789878604838675)
        self.assertEqual(set(bounds["whole_layers"]), {24, 25, 26})
        self.assertEqual(set(bounds["single_channel"]), set(range(24, 29)))
        for result in (bounds["whole_layers"], bounds["single_channel"]):
            self.assertLess(max(result.values()), F(4, 5))
        self.assertAlmostEqual(float(bounds["whole_layers"][26]), .7917949116928)
        self.assertAlmostEqual(float(bounds["single_channel"][28]), .77983027831665)

    def test_discrete_count_search_matches_exhaustion(self):
        # Exhaust every acceptance subset at small n, including the empty one.
        for n in range(8):
            den = 10**n
            cells = list(p._joint(n, 0))
            for target in (0, 1):
                best = 0
                for mask in range(1 << (n + 1)):
                    selected = [r for r in cells if mask & (1 << r[0])]
                    if 20 * sum(r[3 - target] for r in selected) <= den:
                        best = max(best, sum(r[2 + target] for r in selected))
                self.assertEqual(p._single_upper(n, target), F(best, den))

    def test_copying_keeps_marginals_but_breaks_certification(self):
        mixture = p.repeated_items()
        row = mixture["copied"]
        self.assertEqual(row, dict(correct=F(27, 100), wrong=F(7, 100),
                                   abstain=F(66, 100)))
        base = p.witnesses()["joint24"]["A"]
        f = mixture["max_copied_share"]
        self.assertEqual(f * row["correct"] + (1 - f) * base["correct"], F(4, 5))
        self.assertLess(f * row["wrong"] + (1 - f) * base["wrong"], F(1, 20))
        self.assertLess(f, F(3, 1000))

    def test_invalid_observations(self):
        for x, y in ((-1, 0), (1, 13), (3.5, 0), (True, 3)):
            with self.assertRaises(ValueError):
                p.decision24(x, y)


if __name__ == "__main__":
    unittest.main()
