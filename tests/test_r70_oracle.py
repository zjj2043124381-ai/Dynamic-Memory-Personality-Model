"""Exact analytic checks. No simulator, random draws, profiles or seeds."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from research.round70 import oracle as o


class OracleTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = o.report()
        cls.cases = cls.report["cells"]

    def test_copies_not_three_likelihoods(self):
        q = .72
        crossing = q*q/(q*q+(1-q)**2)
        self.assertAlmostEqual(self.report["root_break_even"], crossing)
        for case, s in (("weak_copy", .55), ("strong_copy", .94)):
            # The singleton pair wins if both right, or if split and the
            # bloc is right. The raw three-copy vote always follows the bloc.
            correct = q*q+2*s*q*(1-q)
            predicted = .8*(s-correct)/1600
            self.assertAlmostEqual(self.cases[case]["paired"]["roots-votes"], predicted)
        self.assertEqual(self.cases["hidden_copy"]["paired"]["roots-votes"], 0.)

    def test_check_value_depends_on_corrigible_margin(self):
        for case, s in (("weak_copy", .55), ("strong_copy", .94)):
            # Only split votes switch. At a 2-1 split, the verifier
            # determines the final sign. All unanimous cases are unchanged.
            split = 1-s*.72**2-(1-s)*.28**2
            right_and_split = (1-s)*.72**2+2*.72*.28*s
            check = self.cases[case]["check"]
            self.assertAlmostEqual(check["min_accuracy"], right_and_split/split)
            self.assertAlmostEqual(check["gain_per_check"], 2*.8*(.8*split-right_and_split)/1600)
        self.assertGreater(self.cases["weak_copy"]["check"]["positive_fee_ceiling"], 0.)
        self.assertEqual(self.cases["strong_copy"]["check"]["positive_fee_ceiling"], 0.)

    def test_joint_margins_and_proxy_scaling(self):
        for item in self.cases.values():
            # One checked request in four, including its unchanged outcomes.
            self.assertAlmostEqual(item["paired"]["verified-joint"]*4,
                                   -item["check"]["gain_per_check"])
        self.assertEqual(self.cases["independent"]["check"]["min_accuracy"], .72)
        self.assertEqual(self.cases["noise"]["check"]["positive_fee_ceiling"], 0.)
        self.assertEqual(self.cases["inverted"]["check"]["positive_fee_ceiling"], 0.)

    def test_relevance_is_not_reliability(self):
        # Three related but different-scope reports are each .85 reliable
        # about the alternate target. That target agrees 35% of the time.
        law = o._margins("other_scope", 0, 1)
        raw = sum(float(p)*m[0] for m, p in law.items())
        scoped = sum(float(p)*m[2] for m, p in law.items())
        self.assertAlmostEqual(raw, 2*.44+3*(-.3)*.7)
        self.assertAlmostEqual(scoped, 2*.44+3*(-.3)*.7*.1)
        self.assertEqual(sum(law.values()), 1)

    def test_late_reversal_and_replayed_version(self):
        for t in range(6):
            for m in o._margins("late_revision", t, -1):
                self.assertEqual(m[-2]-m[-1], 2 if t >= 3 else 0)
        paired = self.cases["late_revision"]["paired"]
        self.assertAlmostEqual(paired["arrival-verified"]*1e6, 71.2)
        self.assertGreater(paired["echo-verified"], 0)
        self.assertLess(self.cases["independent"]["paired"]["echo-verified"], 0)

    def test_uninformative_bound_and_frechet(self):
        # Registration knows only 80% global reliability and 20% selected.
        # All verification errors could be concentrated in selected cases.
        self.assertEqual(o.conditional_bounds(F(4,5), F(1,5)), (0, 1))
        self.assertEqual(o.conditional_bounds(F(4,5), F(2,5)), (F(1,2), 1))
        for v in (F(0), F(1), F(1,2)):
            self.assertIsNone(o._check_value({3: F(1)}, v)["min_accuracy"])
        for args in ((0, 0), (-1, .5), (.5, 1.2)):
            with self.assertRaises(ValueError):
                o.conditional_bounds(*args)

    def test_rank_against_direct_joint_enumeration(self):
        ordinary = {1: F(1,3), 0: F(1,6), -2: F(1,2)}
        checked = {2: F(1,4), -1: F(3,4)}
        law = (checked, ordinary, ordinary, ordinary)
        expected = F(0)
        for a, b, c, d in product(*law):
            scores = [a, b, c, d]
            p = checked[a]*ordinary[b]*ordinary[c]*ordinary[d]
            chosen = sorted(range(4), key=lambda j: (-abs(scores[j]), j))[:2]
            expected += p*sum(F(1,2) if scores[i] == 0 else int(scores[i] > 0) for i in chosen)/2
        self.assertEqual(expected, o._rank(ordinary, checked))

    def test_joint_means_use_equal_regime_not_selected_prevalence(self):
        for name, value in self.report["equal_regime_mean"].items():
            equal = sum(v["paired"][name] for v in self.cases.values())/8
            self.assertAlmostEqual(value, equal)
        self.assertGreater(self.report["equal_regime_mean"]["verified-joint"], 0.)
        self.assertLess(self.report["equal_regime_mean"]["verified-votes"], 0.)
