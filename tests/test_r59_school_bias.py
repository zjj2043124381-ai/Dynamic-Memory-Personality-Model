import json
import unittest
from math import log

from research.round59 import school_bias as b


MODEL = {"base": [0.]*24, "logit": [log(3)]+[0.]*7,
         "window": [0.]*4, "cells": {}}


def seq(bits):
    return [[i+1, 50. if x else 45.] for i, x in enumerate(bits)]


class SchoolBiasTests(unittest.TestCase):
    def test_distinct_pupils_and_shared_error(self):
        # Perfectly pooled calibration despite opposite school residuals.
        rows = [(101010, seq([0, 1]))]*2 + [(808080, seq([1, 0]))]*2
        report = b.report(rows, MODEL)
        out = report["panels"]["all"]["arms"]
        self.assertEqual(out["logit"]["person_bias"], -.25)
        self.assertEqual(out["base"]["person_bias"], 0)
        self.assertEqual(out["base"]["school_mean_absolute_bias"], .5)
        d = out["base"]["at_least_two"]
        self.assertEqual(d["pairs"], 2)
        self.assertEqual(d["distinct_school_weighted"], .25)
        self.assertEqual(d["different_school_product"], -.25)
        self.assertEqual(d["within_minus_between"], .5)
        self.assertIsNone(d["delete_school_se"])
        self.assertEqual(out["window"]["at_least_five"]["people"], 0)
        text = json.dumps(report, allow_nan=False)
        for k in ("101010", "808080"):
            self.assertNotIn(k, text)
        self.assertEqual(json.loads(text), report)

    def test_self_products_and_repeated_waves_do_not_count(self):
        rows = [(1, seq([0, 1, 1, 1])), (1, seq([0, 0])), (2, seq([1, 0]))]
        panels = b.report(rows, MODEL)["panels"]
        d = panels["all"]["arms"]["base"]["at_least_two"]
        self.assertEqual((d["schools"], d["people"], d["pairs"]), (1, 2, 1))
        self.assertEqual(d["naive_school_mean_square"], 0)
        self.assertEqual(d["distinct_school_weighted"], -.25)
        self.assertEqual(d["diagonal_correction"], .25)
        self.assertIsNone(d["within_minus_between"])
        self.assertEqual(panels["short"]["singletons"], 2)
        self.assertEqual(panels["short"]["arms"]["base"]["at_least_two"]["pairs"], 0)

    def test_size_weighting_and_jackknife(self):
        groups = [[.5, -.5], [.5]*3, [-.5]*5]
        x = b._distinct(groups, 2)
        self.assertAlmostEqual(x["distinct_school_weighted"], .25/3)
        self.assertAlmostEqual(x["distinct_person_weighted"], 1.5/10)
        self.assertAlmostEqual(x["distinct_pair_weighted"], 3/14)
        # Leave the mixed pair out -> .5; leave either pure school out -> 0.
        self.assertAlmostEqual(x["delete_school_se"], 1/3)
        self.assertEqual(b._distinct(groups, 5)["pairs"], 10)
        self.assertEqual(b._summary({0: groups[0], 1: groups[1]})["school_bias"], .25)
        self.assertEqual(b._summary({0: groups[0], 1: groups[1]})["person_bias"], .3)

    def test_common_offset_not_school_signal(self):
        x = b._distinct([[.25]*n for n in (2, 5, 10)], 2)
        self.assertEqual(x["distinct_school_weighted"], .0625)
        self.assertEqual(x["within_minus_between"], 0.)
        self.assertEqual(x["delete_school_se"], 0.)

    def test_first_forecast_and_mixed_features(self):
        model = dict(MODEL, base=[(j-11)*.03 for j in range(24)],
                     window=[.1, -.3, .01, .23])
        a = b.report([(9, [[1, 25.], [4, 50.], [6, 45.], [7, 61.]])], model)
        self.assertEqual(a["panels"]["short"]["arms"], {})
        self.assertNotEqual(a["panels"]["first"]["arms"]["base"]["person_bias"],
                            a["panels"]["all"]["arms"]["base"]["person_bias"])
        with self.assertRaises(ValueError):
            b.report([], model)
        with self.assertRaises(ValueError):
            b.report([(9, [[1, 45.]])], model)
