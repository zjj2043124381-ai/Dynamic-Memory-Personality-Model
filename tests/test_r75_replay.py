"""R75 independent numerical, isolation and risk tests. Fictional data only."""
from copy import deepcopy
from fractions import Fraction
from importlib.util import find_spec
from math import ceil, fsum
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import patch

from research.round75 import replay as r, student as source


A, B, C, D, H, U = ((0, 1, -1, 2), (0, 1, -1, 0), (1, 3, -1, 2),
                     (1, 4, -1, 0), (0, 7, -1, 1), (1, 9, -1, 1))


def packet(rows, train):
    return dict(schema="r66-frozen-v1", stage="dev" if train else "validation",
                rows=[[j, str(j), "fit" if train else "first", old, new]
                      for j, (old, new) in enumerate(rows)])


def example():
    train = []
    for i in range(11):
        old = [(A, i%2)]*(i%4)+[(B, i%2), (C, int(i > 2)), (D, 1)]
        train.append((old, [(A, 1), (B, 0), (C, i%2), (C, i%2), (D, i%2)]))
    train.append(([(H, 1)], []))      # previous wave only
    test = [(h, [(a, j%2) for j, a in enumerate([U, A, B, H, A, C, D, U, B, D])])
            for h in ([], [(A, 1)], [(U, 0)]*4, [(C, 0)]*6, [(A, 1), (A, 0)]*5,
                      [(A, 1)]*8+[(H, 0)]*2+[(U, 1)]*2)]
    return packet(train, True), packet(test, False)


def score(data, models):
    return {a:source.losses(data, models[a], a) for a in r.ARMS}


@skipUnless(find_spec("numpy"), "refitting requires NumPy")
class ReplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = example()
        cls.models = source.fit(cls.train)
        cls.scores = score(cls.test, cls.models)

    def test_replay_does_not_call_production_fitter_or_predictor(self):
        with patch.object(source, "fit", side_effect=AssertionError),\
             patch.object(source, "forecasts", side_effect=AssertionError),\
             patch.object(source.m, "_head", side_effect=AssertionError),\
             patch.object(source.m, "_features", side_effect=AssertionError),\
             patch.object(source.reserve, "admit", side_effect=AssertionError),\
             patch.object(source.reserve, "_offers", side_effect=AssertionError):
            result = r.compare(self.train, self.test, self.models, self.scores)
        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(result["release"], "BLOCKED")
        self.assertEqual(set(result["brier_max_abs"]), set(r.ARMS))
        self.assertLess(max(result["brier_max_abs"].values()), 1.e-13)
        self.assertLess(max(result["coefficient_max_abs"].values()), 1.e-13)
        self.assertEqual(result["counts"]["cold"], 1)
        self.assertEqual(result["counts"]["short"], 3)
        self.assertEqual(result["counts"]["unseen"], 18)
        self.assertEqual(result["counts"]["seen"], 42)

    def test_per_item_and_independent_prefix_breaches(self):
        expected = {a:dict.fromkeys((*r.ANCHORS, "any"), 0) for a in r.ARMS}
        for row in self.test["rows"]:
            keys, labels = zip(*row[4])
            predicted = list(r.trace(self.models, row[3], keys))
            values = {a:list(source.forecasts(row, source.compile_model(self.models, a)))
                      for a in r.ARMS}
            for arm, probs in values.items():
                for q, (z, _) in zip(probs, predicted, strict=True):
                    self.assertAlmostEqual(q, z[arm], places=12)
                hit = False
                for ref in r.ANCHORS:
                    diff = [(z-y)**2-(q-y)**2 for z,q,y in zip(probs, values[ref], labels)]
                    crosses = any(fsum(diff[:j+1]) > .008+1.e-12 for j in range(len(diff)))
                    expected[arm][ref] += int(crosses)
                    hit |= crosses
                expected[arm]["any"] += int(hit)
        actual = r.compare(self.train, self.test, self.models, self.scores)["breaches"]
        self.assertEqual(expected, actual)
        self.assertEqual(actual["reserve"]["memory"], 0)
        self.assertGreater(actual["known"]["any"], 0)

    def test_at_every_position_past_current_future_labels_hidden_and_no_next_key(self):
        def stop(values):
            yield from values
            raise AssertionError("consulted a later key")

        for row in self.test["rows"]:
            keys = [k for k, _ in row[4]]
            oracle = list(r.trace(self.models, row[3], keys))
            for j in range(len(keys)):
                # Only prior/current keys, no labels anywhere or future length.
                blind = stop(keys[:j+1])
                seen = r.trace(self.models, row[3], blind)
                for _ in range(j+1):
                    current = next(seen)
                self.assertEqual(current, oracle[j])
            for arm in r.ARMS:
                head = source.compile_model(self.models, arm)
                expected = list(source.forecasts(row, head))
                for j in range(len(keys)):
                    blind = [None, None, None, row[3], stop([[k] for k in keys[:j+1]])]
                    it = source.forecasts(blind, head)
                    for _ in range(j+1):
                        prob = next(it)
                    self.assertEqual(prob, expected[j])
                    # Every single label flip leaves the entire trajectory invariant.
                    alternate = [(k, y ^ (i == j)) for i, (k, y) in enumerate(row[4])]
                    self.assertEqual(expected, list(source.forecasts(row[:4]+[alternate], head)))

    def test_known_correction_requires_target_support(self):
        key_only = dict((tuple(k), b) for k, b in self.models["known"]["offsets"])
        self.assertNotIn(H, key_only)
        self.assertIn(list(H), self.models["logit_center"]["fine"]["keys"])
        a, h, u = [x[0] for x in r.trace(self.models, [], [A, H, U])]
        self.assertNotEqual(a["known"], a["student"])
        self.assertEqual(h["known"], h["student"])
        self.assertEqual(u["known"], u["student"])
        self.assertEqual(u["logit"], .5)
        self.assertNotEqual(u["logit_center"], .5)

    def test_empty_history_single_target_and_missing_subject(self):
        for history in ([], [(A, 1)], [(A, 1), (A, 0)]):
            train = packet([(history, [(A, 0)])], True)
            test = packet([([], [(D, 1)]), ([(A, 1)], [(A, 0)])], False)
            models = source.fit(train)
            result = r.compare(train, test, models, score(test, models))
            self.assertLessEqual(max(result["coefficient_max_abs"].values()), 1.e-13)
            x, _ = next(r.trace(models, [], [D]))
            self.assertEqual(x["logit_center"], .5)
            self.assertEqual(x["known"], .5)
            self.assertEqual(x["student"], .5)

    def test_pseudoreplication_and_cross_subject(self):
        x = dict(mean=[.5, .5], variance=[.1, .1], shared=.08, rho=[.5, .5], noise=[.15, .15])
        repeated = [(A, 1)]*6
        mass = 6/(1+5*.5)
        v = r._effects(repeated, x, "student")
        self.assertAlmostEqual(v[0], .5*mass*.1/(.15+mass*.1))
        self.assertAlmostEqual(v[1], .8*v[0])
        self.assertEqual(r._effects(repeated, x, "own")[1], 0.)
        self.assertGreater(r._effects(repeated, x, "iid")[0], v[0])
        self.assertEqual(r._effects(repeated, x, "flat")[0],
                         r._effects(repeated, x, "flat")[1])

    def test_known_and_legacy_brier_tampering(self):
        for arm in r.ARMS:
            edited = deepcopy(self.scores)
            edited[arm][0] += .0001
            with self.assertRaises(ValueError):
                r.compare(self.train, self.test, self.models, edited)
        for arm in ("logit_center", "memory", "known", "student", "own", "flat", "iid"):
            models = deepcopy(self.models)
            if "fine" in models[arm]:
                models[arm]["fine"]["beta"][0] += .005
            elif arm == "known":
                models[arm]["offsets"][0][1] += .005
            else:
                models[arm]["coefficients"][0][0] += .005
            with self.assertRaises(ValueError):
                r.compare(self.train, self.test, models, self.scores)

    def test_malformed_packets(self):
        for key in ((True, 0, -1, 1), (0, 0, 0, 1), (2, 0, -1, 0), (1, 1, -1, -1)):
            with self.assertRaises(ValueError):
                next(r.trace(self.models, [], [key]))
        for data in (dict(self.test, stage="test"), dict(self.test, counts={"scored": 0}),
                     packet([([], [])], False), packet([([], [(A, True)])], False)):
            with self.assertRaises(ValueError):
                r.compare(self.train, data, self.models, self.scores)
        with self.assertRaises(ValueError):
            r.compare(self.test, self.train, self.models, self.scores)

    def test_same_key_different_old_bits_without_subject_lookup(self):
        repeated = [(C, 0)]*6
        x, y = [next(r.trace(self.models, h, [A]))[0] for h in (repeated, [(C, 1)]*6)]
        self.assertEqual(x["own"], y["own"])
        self.assertNotEqual(x["student"], y["student"])

    def test_absent_and_short_reserve_inactive(self):
        for n in (0, 1, 2, 3, 4, 12):
            for x, left in r.trace(self.models, [(A, 1)]*n, ([U] if n > 4 else [A, B, C])):
                self.assertEqual(left, r.B)
                self.assertEqual(x["reserve"], x["memory"])


class PriceTests(TestCase):
    def test_binary_search_against_fractions_and_fractional_remaining(self):
        rng = Random(7535)
        for _ in range(200):
            q = rng.uniform(.01, .99)
            offer = r._clip(q+rng.uniform(-.004, .004))
            left = rng.choice([0, 1, r.B, rng.randrange(r.B)])
            p, after = r._step(q, offer, left)
            actual = max((Fraction(p)-y)**2-(Fraction(q)-y)**2 for y in (0, 1))
            self.assertEqual(ceil(actual*r.SCALE), left-after)
            self.assertLessEqual(0, after)
            primary, _ = source.reserve.admit(q, offer, left)
            self.assertAlmostEqual(primary, p, places=13)
