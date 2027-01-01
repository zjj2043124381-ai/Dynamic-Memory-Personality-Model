import copy
import json
from pathlib import Path
import random
import unittest

try:
    import numpy as np
    import psutil
except ImportError:
    raise unittest.SkipTest("R42 requires NumPy and psutil")

from dmpm.repair import (ARMS, GATE, WARM, brier, cell, choose, clip, features,
                         frames, legacy, ridge, route, score, student, teacher)
from research.round41.source import compress
from research.round42.checks import align, compact, compressed, cases
from research.round42.cost import training
from research.round42.evaluate import (block_summary, compare, incidence, rollout,
                                       verify_cost, writing)
from research.round42.source import SPLITS

DIR = Path(__file__).resolve().parents[1]/"research"/"round42"
CO = [.05, .81, .3, .6, .2, .04, -.013, .21, .12, .03]
MODEL = dict(co=CO, table=[[k % 2, (k+1)/12] for k in range(8)])


def sample(seed=0, n=73):
    rng = random.Random(seed)
    return [compress([(rng.randrange(2), rng.randrange(2))
                      for _ in range(rng.randint(1, 6))]) for _ in range(n)]


def read(name):
    return json.loads((DIR/(name+".json")).read_bytes())


class Causal(unittest.TestCase):
    def test_splits_disjoint(self):
        seen = set()
        for era, i, j in SPLITS.values():
            ids = {(era, k) for k in range(i, j)}
            self.assertFalse(seen & ids)
            seen.update(ids)
        self.assertEqual(len(seen), 4800+1860+184)

    def test_batch_loss(self):
        self.assertAlmostEqual(brier((1, 2, 1, 1), .1, .8), (.81+.01+.04)/3)

    def test_future_replacement(self):
        h = sample()
        for t in (10, 13, 14, 29, 30, 48, 71):
            a, b = [], []
            score(h, "repair", MODEL, trace=a)
            score(h[:t]+[(0, 1, 0, 0)]*(len(h)-t), "repair", MODEL, trace=b)
            i = t-WARM
            self.assertEqual(a[:i], b[:i])
            self.assertEqual(a[i][:2]+a[i][3:], b[i][:2]+b[i][3:])

    def test_window_and_q_match_legacy(self):
        h = sample(12)
        for k, p in ((6, "dynamic_q"), (7, "window8")):
            loss = np.mean([brier(h[r[0]], r[k], r[k]) for r in frames(h)])
            self.assertAlmostEqual(loss, legacy(h, p))

    def test_basis_matches_fast_path(self):
        for state in frames(sample()):
            for j, v in enumerate(student(state, CO)):
                self.assertAlmostEqual(v, clip(np.dot(features(state, j), CO)))

    def test_fixed_commitment_and_protection(self):
        h = sample()
        a, b = [], []
        score(h, "repair", MODEL, trace=a)
        score(h, "unprotected", MODEL, trace=b)
        for j, state in enumerate(frames(h)):
            t, s, f = state[:3]
            base = clip(.055+.91*s+.68*(f-s))
            self.assertEqual(a[j][3:6], a[j-j % 4][3:6])
            if j % 4 == 0:
                self.assertEqual(a[j][3], cell(state))
            for k in range(2):
                self.assertAlmostEqual(a[j][k]-base, (.75 if t < 30 else 1)*(b[j][k]-base))

    def test_zero_route_and_bad_fit(self):
        h = sample()
        zero = dict(co=CO, table=[[0, 0.]]*8)
        self.assertEqual(score(h, "repair", zero), score(h, "protected", zero))
        for m in (dict(co=CO, table=[[0, .751]]*8), dict(co=CO[:-1]), dict(co=[np.nan]*10)):
            with self.assertRaises(ValueError):
                score(h, "repair", m)
        with self.assertRaises(ValueError):
            score(h[:10], "repair", MODEL)

    def test_skip_only_fast_write(self):
        h = sample(3)
        left, right = list(frames(h)), list(frames(h, 14))
        self.assertEqual(left[:5], right[:5])
        self.assertNotEqual(left[5][2], right[5][2])
        for a, b in zip(left, right):
            self.assertEqual(a[:2]+a[3:], b[:2]+b[3:])

    def test_omission_no_surprise_and_censoring(self):
        params = {"student": MODEL}
        for h, expected in (([(1, 2, 0, 0)]*18, "no_surprise"),
                            ([(1, 2, 0, 0)]*10+[(0, 1, 0, 0)]*4, "censored")):
            self.assertEqual(writing(h, rollout(h, "student", params), params), expected)
        h = [(1, 2, 0, 0)]*10+[(0, 1, 0, 0)]*5
        self.assertEqual(len(writing(h, rollout(h, "student", params), params)), 4)

    def test_complete_blocks(self):
        s = block_summary([[1, 0, 0, -2], [-1, 1, 1, 0], [0, 0, 0, 1]])
        self.assertEqual((s["first_gain_reverses"], s["first_misses_gain"]), (1, 2))
        self.assertAlmostEqual(s["mean4"], 1/12)


class Fitting(unittest.TestCase):
    def test_expert_tie_zero_clip(self):
        self.assertEqual(choose([(-1, 2), (-1, 2)]), [0, 0])
        self.assertEqual(choose([(1, 0), (1, 0)]), [0, .75])
        self.assertEqual(choose([(0, 1), (1, 1)]), [1, .75])

    def test_ridge_equal_account_weight(self):
        h = [sample(3, 11), sample(90)]
        a = ridge(h)
        np.testing.assert_allclose(a, ridge(h+h), atol=1.e-10)
        self.assertFalse(np.allclose(a, ridge(h, [0.]*11)))
        self.assertEqual(training("hard"), ("student",))
        self.assertEqual(training("repair"), ("fit", "student", "router"))
        self.assertFalse(training("window8"))

    def test_route_opening_and_later_targets(self):
        h = [sample(i, 11) for i in range(32)]
        self.assertEqual(route(h, CO), route(h, CO, True))
        extra = [x+[(0, 1, 0, 0)]*3 for x in h]
        self.assertNotEqual(route(extra, CO), route(extra, CO, True))
        self.assertNotEqual(align(extra, CO), route(extra, CO))

    def test_empty_fit_refused(self):
        for f in (lambda: ridge([]), lambda: route([], CO)):
            with self.assertRaises(ValueError):
                f()

    def test_no_silent_fallback_on_missing_development_data(self):
        for panel in ([], [sample(n=10)]):
            with self.assertRaises(ValueError):
                align(panel, CO)
            with self.assertRaises(ValueError):
                compressed(panel, [0.]*11)

    def test_compact_reference(self):
        h = sample(78)
        soft, hard = compressed([sample(i) for i in range(6)], [0.]*11)
        for co in (soft, hard):
            for protect in (False, True):
                v = score(h, "protected" if protect else "student", dict(co=co+[0., 0.]))
                self.assertAlmostEqual(v, compact(h, co, protect), places=14)

    def test_student_information_collision(self):
        histories = []
        for j in (0, 2):
            h = [(int(t in (0, 2)), 1, 0, 0) for t in range(11)]
            h[j] = (11, 11, 0, 0)
            histories.append(h)
        x, y = [features(next(frames(h)), 0) for h in histories]
        self.assertEqual(x[:9], y[:9])
        self.assertAlmostEqual(y[9]-x[9], .4)
        coef = read("results")["parameters"]["teacher"]
        a, b = [teacher(h, coef)[0][0] for h in histories]
        self.assertAlmostEqual(((a-b)/2)**2, .00001964705625, places=13)

    def test_rolling_mean_sign(self):
        example = cases()
        self.assertLess(example["mean"]["loss"], example["mean"]["equal"])
        self.assertGreater(example["sum"]["loss"], example["sum"]["equal"])
        self.assertAlmostEqual(example["mean"]["threshold"], .0069560533)


class Audit(unittest.TestCase):
    def test_complete_contrasts(self):
        self.assertEqual(len(set(ARMS)), 16)
        self.assertEqual(len(GATE), 12)
        with self.assertRaises(ValueError):
            compare({"repair": [0., 1.]}, 42)

    def test_harm_pairs(self):
        z = np.zeros(4)
        d = incidence(np.array([0., .4, .1, 1.e-15]), np.array([.1, 0., .3, 0.]), z)
        self.assertEqual((d["new"], d["spared"], d["difference"]), (1, 1, 0))

    def test_counter_tampering_and_overlap(self):
        budget = read("budget")
        verify_cost(budget)
        for name, v in read("checks")["scores"].items():
            if name in ARMS:
                self.assertEqual(v, budget["scores"][name])
        bad = copy.deepcopy(budget)
        bad["serve"]["arms"]["repair"]["runs"][0]["units"] = 0.
        with self.assertRaises(ValueError):
            verify_cost(bad)

    def test_support_and_status(self):
        result = read("results")
        self.assertEqual((result["status"], result["release"]), ("PARTIAL", "BLOCKED"))
        self.assertFalse(result["all_numeric_checks"])
        for k, n in (("late", 1860), ("small", 184)):
            d = result[k]["diagnostics"]
            self.assertEqual(d["normal_vs_skip"]["n"]+d["counts"]["censored"]+
                             d["counts"]["no_surprise"], n)
            self.assertEqual(sum(d["choices"]["repair"].values()),
                             d["blocks"]["n"]+d["counts"]["incomplete_blocks"])
        for row in result["synthetic"]["divergence"].values():
            self.assertEqual(row["offsets"]["0"]["changed"], 0)
