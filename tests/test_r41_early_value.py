from itertools import product
import random
import unittest

try:
    import numpy as np
    import psutil
except ImportError:
    raise unittest.SkipTest("R41 requires numpy and psutil")

from dmpm.early_value import (forecast, legacy, NEW, OLD, POLICIES, LIMIT,
                              WARM, action)
from dmpm.gain_cells import ACTIONS, ARMS, REQUIRED, predict, train, frames, fused
from dmpm.matched_exit import account
from research.round41.cost import summarize, extra_score
from research.round41.development import expand
from research.round41.evaluate import confirmation, harm_delta, warning_counts
from research.round41.extension import cells
from research.round41.source import BATCH, SIZE, compress, encode, decode


def sample(seed, n=70):
    rng = random.Random(seed)
    return [compress([(rng.randrange(2), rng.randrange(2))
                      for _ in range(rng.randint(1, 7))]) for _ in range(n)]


def changes(n=70):
    return [(int(t >= 38), 1, 0, 0) for t in range(n)]


class Codec(unittest.TestCase):
    def test_complete_roundtrip(self):
        examples = [sample(3, 11), sample(7, 110)]
        self.assertEqual(list(decode(encode(map(expand, examples)))), examples)

    def test_refuse_short_or_malformed(self):
        for bad in (b"", b"x", SIZE.pack(11)+b"short", SIZE.pack(10)+b"x"*80,
                    SIZE.pack(11)+BATCH.pack(0, 0, 0, 0)*11,
                    SIZE.pack(11)+BATCH.pack(2, 1, 0, 0)*11):
            with self.assertRaises(ValueError):
                list(decode(bad))

    def test_input_limits(self):
        for batch in ([], [(1, 2)], [(2, 0)]):
            with self.assertRaises(ValueError):
                compress(batch)
        for n in (10, 111):
            with self.assertRaises(ValueError):
                encode([expand(sample(5, n))])

    def test_incomplete_extension(self):
        with self.assertRaises(ValueError):
            extra_score({"extension": encode([expand(sample(2))])}, "safe", ())


class Online(unittest.TestCase):
    def test_controls_match_original(self):
        co = (.05, -.1, .03, .2, .02, .12, -.15, -.1, .14, .01, .05)
        for h in [changes(), *[sample(i) for i in range(9)]]:
            for p in OLD:
                self.assertAlmostEqual(legacy(h, p, co), account(expand(h), p, co)[0], places=13)

    def test_bad_settings(self):
        with self.assertRaises(ValueError):
            legacy(sample(5), "calibrated")
        with self.assertRaises(ValueError):
            forecast(sample(1), "calibrated")
        with self.assertRaises(ValueError):
            forecast(sample(1, 10), "safe")

    def test_batch_probability_before_outcomes(self):
        h = sample(12)
        for p in NEW:
            a, b = [], []
            forecast(h, p, a)
            forecast(h[:20]+[(100, 100, 0, 1)], p, b)
            self.assertEqual(a[:10], b[:10])
            self.assertEqual(a[10][0], b[10][0])

    def test_label_level_scores(self):
        for h in (sample(11), sample(23, 110), changes()):
            for name in NEW:
                rows = []
                score = forecast(h, name, rows)
                losses = [sum((p-y)**2 for _, y in batch)/len(batch)
                          for (p, *_), batch in zip(rows, expand(h)[WARM:], strict=True)]
                self.assertAlmostEqual(score, sum(losses)/len(losses), places=13)

    def test_dynamic_bound_both_directions(self):
        for p, q, slack in product((.01, .4, .99), (.01, .6, .99), (0., .03, .12, 1., 3.)):
            d, estimate = action(p, q, slack)
            self.assertAlmostEqual(estimate, (q-p)**2-(q-p-d)**2)
            for y in (0, 1):
                self.assertLessEqual((p+d-y)**2-(p-y)**2, slack+1.e-14)

    def test_path_guard_resets(self):
        h = sample(1, 110)
        a = []
        s = forecast(h, "safe", a)
        self.assertAlmostEqual((s-forecast(h, "anchor"))*100, a[-1][4])
        self.assertLessEqual(max(z[4] for z in a), LIMIT)
        forecast(changes(), "safe")
        self.assertEqual(s, forecast(h, "safe"))

    def test_plugin_disagreement_trap(self):
        for p in (.45, .55):
            d, gain = action(p, .5, LIMIT)
            self.assertAlmostEqual(gain, .0025)
            self.assertAlmostEqual(d*(2*(p-p)-d), -.0025)

    def test_small_disagreement_abstains(self):
        self.assertEqual(action(.5, .519), (0., 0.))
        self.assertGreater(action(.5, .521)[1], .0004)

    def test_first_confirmation(self):
        for h in [changes(), changes(43), *[sample(i, 110) for i in range(8)]]:
            t = account(expand(h), "exit", (0.,)*11)[2]
            self.assertEqual(confirmation(h), t if t >= 0 else None)

    def test_survival_denominator(self):
        rows = [(0., 0., 0., 0., 0., .04)]*25
        self.assertEqual(warning_counts(rows, None)[1], [1, 0, 4])
        self.assertEqual(warning_counts(rows, 34)[1], [0, 4, 0])
        self.assertEqual(warning_counts(rows, 30)[1], [0, 0, 0])

    def test_paired_transitions(self):
        base = np.full(4, .2)
        r = harm_delta(np.array([.1, .2, .4, .5]), np.array([.5, .2, .1, .4]), base)
        self.assertEqual((r["new"], r["spared"], r["difference"]), (1, 1, 0.))


class ValueCells(unittest.TestCase):
    def setUp(self):
        self.weights = train([sample(0), sample(1), changes()])

    def test_fit_support(self):
        self.assertEqual(len(self.weights), 9)
        self.assertAlmostEqual(sum(w[2] for w in self.weights[:8]), 3.)
        for w, _, _ in self.weights:
            self.assertTrue(0 <= w <= 1)
        with self.assertRaises(ValueError):
            train([])
        with self.assertRaises(ValueError):
            train([changes(10)])

    def test_counterfactual_identity(self):
        h = sample(1, 110)
        for key in ACTIONS:
            rows = []
            actual = predict(h, key, self.weights, rows)
            self.assertAlmostEqual(actual+sum(r[-1] for r in rows)/len(rows), forecast(h, "anchor"))

    def test_pooled_extremes(self):
        h = sample(1)
        self.assertAlmostEqual(predict(h, "pooled", [[0]]*9), forecast(h, "anchor"))
        self.assertEqual(predict(h, "pooled", [[1]]*9), predict(h, "cue"))

    def test_fused_stays_exact(self):
        for i in range(10):
            for key in ACTIONS:
                self.assertEqual(fused(sample(i), key, self.weights), predict(sample(i), key, self.weights))
        for f in (predict, fused):
            with self.assertRaises(ValueError):
                f(sample(1), "cells", [[float("nan")]]*9)

    def test_cell_no_feedback_leakage(self):
        h = sample(11)
        left = list(frames(h[:33]+[(0, 1, 0, 1)]))
        right = list(frames(h[:33]+[(2, 2, 1, 1)]))
        self.assertEqual(left[-1][:-1], right[-1][:-1])

    def test_summarized_support(self):
        result = cells([sample(1), sample(9)], self.weights)
        self.assertEqual(sum(c["batches"] for c in result["groups"]), 120)
        with self.assertRaises(ValueError):
            cells([sample(1)], self.weights, [.7])

    def test_independent_cost_pairs(self):
        row = dict(elapsed_ns=10**9, cpu_ns=10, peak_rss_bytes=12,
                   read_bytes=23, write_bytes=5, payload_bytes=12, persisted_bytes=3)
        for keys, gate in ((POLICIES, OLD), (ARMS, REQUIRED)):
            runs = {p: [dict(row, trial=i, position=(j-4*i) % len(keys)) for i in range(3)]
                    for j, p in enumerate(keys)}
            self.assertTrue(summarize(runs, keys, gate)["strict_cost"])
            runs["adaptive"][0]["elapsed_ns"] -= 1
            self.assertFalse(summarize(runs, keys, gate)["strict_cost"])
            runs["uniform"][0]["write_bytes"] = None
            self.assertFalse(summarize(runs, keys, gate)["within_caps"])
            runs["uniform"].pop()
            with self.assertRaises(ValueError):
                summarize(runs, keys, gate)


class Counterexamples(unittest.TestCase):
    @staticmethod
    def series(text):
        return [(int(y), 1, 0, 0) for y in text]

    def test_cap_can_prevent_recovery(self):
        h = self.series("110001100101000111")
        anchor = forecast(h, "anchor")
        self.assertLess(forecast(h, "value"), anchor)
        self.assertGreater(forecast(h, "safe"), anchor)
        from research.round41.checks import decompose
        result = decompose([h])
        self.assertAlmostEqual(result["skipped_delta"]+result["partial_delta"],
                               result["total"])

    def test_same_warning_different_future(self):
        prefix = "001010011111100010111111110000"
        a, b = [self.series(prefix+tail) for tail in ("00000", "11110")]
        left, right = [], []
        forecast(a, "safe", left)
        forecast(b, "safe", right)
        self.assertEqual(left[20][5], right[20][5])
        self.assertGreater(abs(left[20][5]), .04)
        self.assertEqual(confirmation(a), 34)
        self.assertIsNone(confirmation(b))

    def test_equal_start_cyclic_feedback(self):
        from research.round41.checks import chase
        self.assertAlmostEqual(chase(0), .24824)
        self.assertTrue(chase(0) < chase(1) < chase(5) < chase(10))

    def test_fair_outcome_gain_sign(self):
        trace = []
        forecast(self.series("01010101010"), "safe", trace)
        x, _, p, expected = trace[0][:4]
        self.assertGreater(expected, 0)
        self.assertLess((x-p)*(1-x-p), 0)

    def test_oracle_bound_and_equal_blend(self):
        from research.round41.checks import headroom
        scores = headroom([sample(9), sample(10)], (0.,)*11)
        self.assertGreaterEqual(scores["oracle_gain_vs_cue"], 0)
        self.assertAlmostEqual(scores["half"], (scores["cue"]+scores["calibrated"])/2
                               -scores["mean_square_disagreement"]/4)
