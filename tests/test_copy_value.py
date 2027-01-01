"""Independent checks of the conditional-value example and its fee ledger."""
from collections import defaultdict
from itertools import product
from math import fsum, log
import unittest

import sys
from importlib.util import find_spec

if sys.flags.no_site and find_spec("numpy") is None:
    raise unittest.SkipTest("standard-library run without NumPy")

import numpy as np

from dmpm import copy_value as cv


def reference_information(f, q):
    rows = defaultdict(float)
    for z, wrong1, flip, copied, wrong2 in product(range(2), repeat=5):
        x = z ^ wrong1
        target = z ^ flip
        y = x if copied else target ^ wrong2
        p = .5
        for value, prob in zip((wrong1, flip, copied, wrong2), (.1, f, q, .1)):
            p *= prob if value else 1-prob
        rows[x, y, target] += p

    def entropy(cols):
        mass = defaultdict(lambda: [0., 0.])
        for row, p in rows.items():
            mass[tuple(row[k] for k in cols)][row[2]] += p
        return fsum(-x*log(x/sum(pair)) for pair in mass.values() for x in pair if x)

    return entropy(())-entropy((1,)), entropy((0,))-entropy((0, 1))


def reference_gain(q, estimate, keep):
    # Fit the predictor in one world and score it in another.
    def world(r):
        rows = defaultdict(float)
        for x, target, copied, wrong in product(range(2), repeat=4):
            y = x if copied else target ^ wrong
            p = .25 * (r if copied else 1-r) * (.1 if wrong else .9)
            rows[(x if keep else None, y), target] += p
        return rows

    fit = world(estimate)
    return fsum(p * log(2*fit[k, z]/(fit[k, 0]+fit[k, 1]))
                for (k, z), p in world(q).items() if p)


class CopyTests(unittest.TestCase):
    def test_joint_states(self):
        for f, q in product(cv.TEST, repeat=2):
            np.testing.assert_allclose(cv.information(f, q), reference_information(f, q),
                                       atol=1e-14, rtol=0)

    def test_pure_comparison_value(self):
        a, b = cv.information(.5, .5)
        self.assertLess(a, cv.FEE)
        self.assertGreater(b, cv.FEE)
        self.assertAlmostEqual(b, .119008076, places=6)
        self.assertAlmostEqual(cv.information(0, 1)[1], 0.)

    def test_miscalibration(self):
        # Both conditional forecasts have support for these interior estimates.
        for q, e, keep in product(cv.TEST, (.05, .5, .95), (False, True)):
            self.assertAlmostEqual(cv.gain(q, e, match=keep), reference_gain(q, e, keep))

    def test_plan_is_optimal_for_given_values(self):
        for d, a, b in product((-.1, .0, .05, .25), repeat=3):
            probe, x, y = cv.plan((d, a, b))
            score = a*x+b*y-cv.AUDIT if probe else d*x
            self.assertAlmostEqual(score, max(0, d, a-cv.AUDIT, b-cv.AUDIT, a+b-cv.AUDIT))

    def test_joint_audit_masses_and_costs(self):
        for q, e, rel in product(cv.TEST, (.2, .66), (.5, .8, 1.)):
            for mask in product((False, True), repeat=2):
                v, r, audit = cv.score(q, (e, (True, *mask), True), rel)
                net, uses = -.02, 0.
                for copied, flag in product(range(2), repeat=2):
                    p = (q if copied else 1-q)*(rel if copied == flag else 1-rel)
                    if mask[flag]:
                        like = .8 if flag else .2
                        posterior = e*like/(e*like+(1-e)*(1-like))
                        net += p*(reference_gain(copied, posterior, True)-.1)
                        uses += p
                np.testing.assert_allclose([v, r, audit], [net, uses, 1.], atol=1e-14)

    def test_controls_have_equal_access(self):
        network, table = cv.fit()
        for h in [(0,)*12, (1,)*12, (0, 1)*6, (1,)*8+(0,)*4]:
            p = cv.decisions(h, network, table)
            self.assertEqual(p["all"][0], p["network"][0])
            self.assertEqual(p["all"][1][1:], (True, True))
            self.assertFalse(p["plain"][1][0])
            self.assertEqual(p["no_history"][0], .5)
            self.assertEqual(p["table"][0], p["mixture"][0])
            self.assertFalse(p["discard"][2])

    def test_value_target_and_holdout(self):
        self.assertTrue(set(cv.TRAIN).isdisjoint(cv.TEST))
        _, table = cv.fit()
        for i, j in [(0, 2), (4, 0), (6, 4)]:
            weights, targets = [], []
            for p, q in product(cv.TRAIN, repeat=2):
                w = (5 if p == q else 1)*p**i*(1-p)**(8-i)*q**j*(1-q)**(4-j)
                weights.append(w)
                targets.append(cv.reward(q, cv.pooled(i, j)))
            np.testing.assert_allclose(table[i, j], np.average(targets, 0, weights=weights))

    def test_equal_rates_do_not_imply_equal_returns(self):
        r = cv.evaluate()
        a, b = r["stable"], r["after_last"]
        for g in r.values():
            self.assertEqual(g["off"]["mean"], 0.)
            self.assertAlmostEqual(g["all"]["read"], 1.)
            self.assertEqual(g["plain"]["read"], g["random_plain"]["read"])
        self.assertAlmostEqual(a["network"]["read"], b["network"]["read"])
        self.assertGreater(a["network"]["mean"], a["all"]["mean"])
        self.assertLess(b["network"]["mean"], b["all"]["mean"])
        self.assertLess(a["network"]["mean"], a["window12"]["mean"])

    def test_full_tempering_and_uninformative_probe(self):
        p = cv.decisions((1,)*12, *cv.fit(.5), shock=.5)
        self.assertEqual(p["q_one_step"], p["no_history"])
        self.assertEqual(p["window12"], p["mixture"])
        self.assertLess(cv.score(.5, p["network"], .5)[0], 0.)

    def test_bad_inputs(self):
        for x in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                cv.information(x, .5)
            with self.assertRaises(ValueError):
                cv.gain(.5, x)
        with self.assertRaises(ValueError):
            cv.decisions((0,)*11, {}, {})

    def test_tempering_fails_when_flag_loses_reliability(self):
        good = cv.evaluate(shock=.25)
        bad = cv.evaluate(reliability=.5, shock=.25)
        for s in cv.SCENARIOS:
            self.assertGreater(good[s]["network"]["mean"], 0.)
            self.assertLess(bad[s]["network"]["mean"], 0.)
            self.assertAlmostEqual(good[s]["network"]["probe"], 1.)
            self.assertAlmostEqual(good[s]["plain"]["mean"], bad[s]["plain"]["mean"])
            self.assertAlmostEqual(good[s]["network"]["mean"], good[s]["table"]["mean"])

    def test_same_counts_chronology_can_change_action_values(self):
        gates = cv.fit()
        a = cv.decisions((1, 0)*6, *gates)
        b = cv.decisions((0, 1)*6, *gates)
        self.assertEqual(a["network"], b["network"])
        self.assertNotEqual(a["q_one_step"][0], b["q_one_step"][0])
