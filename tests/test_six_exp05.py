import json
import unittest
from itertools import product
from math import comb, sqrt
from random import Random

from six_rounds import exp05


class SixVoteTests(unittest.TestCase):
    def test_pairwise_independence_does_not_identify_majority_risk(self):
        from fractions import Fraction as F
        # Pick the number of errors from each law, then a uniform subset.
        for masses, risk in (({0: 4, 2: 6}, 0), ({0: 1, 1: 8, 4: 1}, F(1, 10))):
            weights = {bits: F(masses.get(sum(bits), 0), 10 * comb(6, sum(bits)))
                       for bits in product((0, 1), repeat=6)}
            self.assertEqual(sum(weights.values()), 1)
            for i in range(6):
                self.assertEqual(sum(w for b, w in weights.items() if b[i]), F(1, 5))
                for j in range(i):
                    self.assertEqual(sum(w for b, w in weights.items() if b[i] and b[j]), F(1, 25))
            self.assertEqual(sum(w for b, w in weights.items() if exp05.panel(b, False).decision), risk)

    def test_all_binary_panels(self):
        for truth in (0, 1):
            for votes in product((0, 1), repeat=6):
                errors = votes.count(1 - truth)
                base = exp05.panel(votes, False).decision
                self.assertEqual(base is None, errors == 3)
                self.assertEqual(base == 1 - truth, errors >= 4)
                self.assertEqual(exp05.panel(votes, True).decision, votes[0])
        with self.assertRaises(ValueError):
            exp05.panel((0,) * 5, False)

    def test_priority_budget_and_blind_review(self):
        panels = [exp05.panel(tuple(map(int, v)), i == 2) for i, v in enumerate(
            ("111000", "111111", "000011", "001111"))]
        order = [0, 1, 2, 3]
        for policy, first in zip(exp05.POLICIES, (1, 3, 2)):
            self.assertEqual(exp05.select(panels, order, policy, 1), [first])
            with self.assertRaises(ValueError):
                exp05.select(panels, order, policy, 4)
        changes = exp05.review({1: (0, 0, 1), 2: (1, 0, 1)}, [2, 1])
        self.assertEqual(changes, {1: 0, 2: 1})
        base = [p.decision for p in panels]
        self.assertEqual(exp05.score([0, 0, 1, 0], base, changes), (2, 0))
        self.assertEqual(exp05.score([0, 1, 0, 0], base, changes), (0, 2))

    def test_recount_same_cases_under_every_policy(self):
        seed = 91
        truth, votes, u, checks, order = exp05.draw(Random(seed), exp05.SIZE)
        for q, row in exp05.batch(seed).items():
            ballots = [(v[0],) * 6 if x < q else v for v, x in zip(votes, u)]
            errors = [v.count(1 - y) for v, y in zip(ballots, truth)]
            self.assertEqual(row["wrong"], sum(e >= 4 for e in errors))
            self.assertEqual(row["ties"], errors.count(3))
            for policy in exp05.POLICIES:
                priority = {"random": lambda i: 0, "close": lambda i: abs(sum(ballots[i]) - 3),
                            "duplicate": lambda i: u[i] >= q}[policy]
                eligible = [i for i in order if errors[i] != 3]
                selected = set(sorted(eligible, key=priority)[:exp05.BUDGET])
                final = sum(checks[i].count(1 - truth[i]) >= 2 if i in selected else e >= 4
                            for i, e in enumerate(errors))
                self.assertEqual(row[policy]["wrong"], final)
                self.assertEqual(row[policy]["checked"], exp05.BUDGET)

    def test_analytic_rates_and_accounting(self):
        output = exp05.run()
        self.assertEqual(json.loads(json.dumps(output, allow_nan=False)), output)
        n, p = output["n"], output["vote_error"]
        masses = [comb(6, k) * p**k * (1-p)**(6-k) for k in range(7)]
        for row in output["rows"]:
            q = row["share_probability"]
            for key, expected in (("wrong", (1-q)*sum(masses[4:]) + q*p),
                                  ("ties", (1-q)*masses[3])):
                self.assertLessEqual(abs(row[key]/n - expected), 5*sqrt(expected*(1-expected)/n))
            for policy in exp05.POLICIES:
                r = row[policy]
                self.assertEqual(r["checked"], exp05.BATCHES * exp05.BUDGET)
                diff = r["harmful"] - r["rescued"]
                self.assertEqual(r["wrong"], row["wrong"] + diff)
                mid, low, high = r["minus_base"]
                self.assertAlmostEqual(mid, diff/n, places=7)
                self.assertLessEqual(low, mid)
                self.assertLessEqual(mid, high)
        full = output["rows"][-1]
        self.assertEqual(full["wrong"], full["unanimous_wrong"])
        self.assertEqual(full["close"]["minus_random"], [0, 0, 0])
        self.assertEqual(full["duplicate"]["minus_random"], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
