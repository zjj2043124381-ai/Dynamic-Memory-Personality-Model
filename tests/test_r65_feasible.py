"""Exact small witnesses for the R65 prefix feasibility diagnostic."""
from itertools import product
import json
from random import Random
from unittest import TestCase

from research.round65.feasible import audit, interval


def _need(q, experts, debts, fee=0):
    return max(b+(q-y)**2-(x-y)**2+fee for x, b in zip(experts, debts, strict=True)
               for y in (0, 1))


class PrefixFeasibilityTests(TestCase):
    def test_two_close_forecasters_are_enough(self):
        # 0.49 and 0.51 differ by only two probability points. Matching
        # the better of them for either possible label costs at least .0099.
        result = interval([.49, .50, .51])
        self.assertIsNone(result["interval"])
        self.assertEqual(result["binding"], [0, 2])
        self.assertAlmostEqual(result["minimax"], .50)
        self.assertAlmostEqual(result["relaxation"], .0019)
        for q in interval([.49, .51], cap=.0099)["interval"]:
            self.assertAlmostEqual(q, .5)
        self.assertIsNotNone(interval([.49])["interval"])
        self.assertIsNotNone(interval([.51])["interval"])

    def test_interval_and_minimum_against_direct_losses(self):
        rng = Random(65025)
        for _ in range(60):
            x = [rng.random() for _ in range(4)]
            debt = [rng.uniform(-.6, .35) for _ in x]
            fee, cap = .00003, rng.random()*.4
            r = interval(x, debt, fee=fee, cap=cap)
            q = r["minimax"]
            needed = _need(q, x, debt, fee)
            self.assertAlmostEqual(max(0, needed-cap), r["relaxation"], places=13)
            # A dense grid cannot beat the closed-form witness.
            for i in range(201):
                p = i/200
                value = _need(p, x, debt, fee)
                self.assertGreaterEqual(value+1e-12, needed)
                span = r["interval"]
                self.assertEqual(value <= cap, bool(span and span[0] <= p <= span[1]))
            if r["interval"] is not None:
                for p in r["interval"]:
                    self.assertLessEqual(_need(p, x, debt, fee), cap+1e-12)

    def test_extremes_and_reversed_coins(self):
        both = interval([0, 1], cap=0)
        self.assertEqual(both["relaxation"], .25)
        self.assertEqual(both["minimax"], .5)
        for p in (0., .125, .5, .875, 1.):
            span = interval([p], cap=0)["interval"]
            self.assertEqual(span, [p, p])
        a = interval([.15, .34, .72], [.01, -.15, -.099])
        b = interval([.85, .66, .28], [.01, -.15, -.099])
        self.assertAlmostEqual(a["minimax"]+b["minimax"], 1)
        self.assertAlmostEqual(a["relaxation"], b["relaxation"])

    def test_signed_credit_and_fee(self):
        # An outstanding deficit is not a fresh disagreement.
        self.assertAlmostEqual(interval([.25], [.2])["relaxation"], .192)
        self.assertEqual(interval([.25], [-1.])["interval"], [0, 1])
        self.assertAlmostEqual(interval([.25], [.008], fee=.00003)["relaxation"], .00003)

    def test_prior_breach_does_not_become_a_clean_witness(self):
        result = audit([[(.8, .5, .5, .5, 0), (.5, .5, .5, .5, 0)]])
        self.assertEqual(result["first"]["conflicts"], 0)
        self.assertEqual(result["first"]["avoidable_fast_risk"], 1)
        self.assertEqual(result["all"]["conflicts"], 1)
        self.assertEqual(result["all"]["unbroken_conflicts"], 0)
        self.assertEqual(result["all"]["fresh_conflicts"], 0)
        self.assertEqual(result["people"]["fast_realized_over"], 1)

    def test_future_paths_cannot_alter_first_impossibility(self):
        p = (.49, .49, .50, .51)
        for y, later in product((0, 1), (0, 1)):
            result = audit([[(*p, y), (.50, .50, .50, .50, later)]])
            self.assertEqual(result["first"]["conflicts"], 1)
            self.assertEqual(result["first"]["fast_realized_over"], y)
            self.assertEqual(result["first"]["two_expert_conflicts"], {"base_vs_window": 1})
            self.assertEqual(result["people"]["before_prior_breach"], 1)

    def test_unbroken_history_can_shrink_future_choices(self):
        result = audit([[ (.5, .505, .505, .505, 1),
                          (.5, .496, .5, .504, 0) ]])
        self.assertEqual(result["all"]["unbroken_conflicts"], 1)
        self.assertEqual(result["all"]["fresh_conflicts"], 0)
        self.assertEqual(result["all"]["unbroken"], 2)

    def test_fourth_anchor_changes_the_question(self):
        rows = [[(.89, .5, .5, .5, 1)], [(.5, .5, .5, .5, 1)]]
        self.assertEqual(audit(rows)["people"]["first_conflict"], 0)
        out = audit(rows, include_fast=True)
        self.assertEqual(out["people"]["first_conflict"], 1)
        self.assertEqual(out["people"]["n"], 2)
        self.assertEqual(out["all"]["events"], 2)
        json.dumps(out, allow_nan=False)

    def test_malformed_inputs(self):
        for x in ([], [True], [.5, None], [-.1], [1.1], [float("nan")]):
            with self.assertRaises(ValueError):
                interval(x)
        for options in (dict(cap=-.1), dict(balances=[]), dict(fee=float("inf")),
                        dict(balances=[float("nan")])):
            with self.assertRaises(ValueError):
                interval([.1], **options)
        for paths in ([], [[]], [[(.5, .5, .5, .5, .5)]],
                      [[(.5, .2, .2, 2, 1)]], [[(.5, .5, .5, .5, float("nan"))]]):
            with self.assertRaises(ValueError):
                audit(paths)
