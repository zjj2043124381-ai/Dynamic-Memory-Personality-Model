import math
import unittest

from dmpm.memory import Memory, decay, predict, sigmoid


class DecayTests(unittest.TestCase):
    def test_initial_value_half_life_and_composition(self):
        for h in (0.5, 2, 30):
            with self.subTest(h=h):
                self.assertEqual(decay(0.8, 0, h), 0.8)
                self.assertEqual(decay(0.8, h, h), 0.4)
                self.assertAlmostEqual(decay(decay(0.8, 3, h), 7, h), decay(0.8, 10, h))

    def test_existing_web_demo_defaults(self):
        self.assertEqual(f"{decay(0.6, 7, 30):.3f}", "0.510")
        self.assertEqual(f"{decay(1, 7, 2):.3f}", "0.088")

    def test_invalid_inputs(self):
        for args in ((-1, 0, 1), (1, -1, 1), (1, 0, 0), (1, 0, -1),
                     (math.inf, 1, 1), (1, math.nan, 1), (1, 0, math.inf)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                decay(*args)

    def test_stable_sigmoid(self):
        self.assertEqual(sigmoid(0), 0.5)
        self.assertEqual(sigmoid(-1000), 0)
        self.assertEqual(sigmoid(1000), 1)


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.a = Memory("a", 0, -1, 0)
        self.b = Memory("b", 0, 1, 1)
        self.history = (self.a, self.b)

    def test_mixture_and_normalization_by_hand(self):
        item = Memory("a", 0, 0.8, slow_share=0.5, confidence=0.5)
        result = predict([item], 2, fast_days=1, slow_days=2, matches={"a": 0.5},
                         cue="a", multiplier=2, baseline=0.1, gain=2)
        w = 0.5 * 0.5 * 2 * (0.25 + 0.5) / 2
        self.assertEqual(result.weights, (("a", w),))
        self.assertAlmostEqual(result.evidence, w * 0.8 / (1 + w))
        self.assertAlmostEqual(result.probability, 1 / (1 + math.exp(-0.1 - 2 * result.evidence)))

    def test_empty_or_irrelevant_history_returns_baseline(self):
        for history in ([], [self.a], [self.b]):
            result = predict(history, 0, matches={x.key: 0 for x in history}, baseline=-1)
            self.assertEqual(result.evidence, 0)
            self.assertEqual(result.probability, sigmoid(-1))
        self.assertAlmostEqual(predict(self.history, 1e6).probability, 0.5)

    def test_conflicting_events_need_not_cancel_after_a_delay(self):
        self.assertEqual(predict(self.history, 0).probability, 0.5)
        self.assertGreater(predict(self.history, 2).probability, 0.5)

    def test_cue_is_local_and_does_not_change_later_reads(self):
        neutral = predict(self.history, 0)
        self.assertEqual(predict(self.history, 0, cue="a"), neutral)
        down = predict(self.history, 0, cue="a", multiplier=3)
        self.assertEqual(dict(down.weights), {"a": 3.0, "b": 1.0})
        self.assertLess(down.probability, neutral.probability)
        self.assertGreater(predict(self.history, 0, cue="a", multiplier=0.5).probability, 0.5)
        self.assertEqual(predict(self.history, 0), neutral)

    def test_time_shift_and_order_invariance(self):
        shifted = [Memory("b", 12, 1, 1), Memory("a", 12, -1, 0)]
        self.assertEqual(predict(self.history, 4).probability, predict(shifted, 16).probability)

    def test_future_or_duplicate_history_rejected(self):
        with self.assertRaisesRegex(ValueError, "future"):
            predict(self.history, -1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            predict([self.a, self.a], 0)

    def test_invalid_memories_rejected(self):
        for args in ((" ", 0, 1, 1), ("a", math.nan, 1, 1), ("a", 0, -1.1, 0),
                     ("a", 0, 1, 1.1), ("a", 0, 1, 1, -0.1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Memory(*args)

    def test_bad_probe_cannot_silently_drop_evidence(self):
        for kwargs in ({"fast_days": 45}, {"slow_days": 0}, {"cue": "missing"},
                       {"cue": "b", "multiplier": 0}, {"multiplier": 2},
                       {"matches": {"typo": 0}}, {"matches": {"a": math.nan}},
                       {"gain": math.inf}, {"baseline": math.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                predict(self.history, 0, **kwargs)
