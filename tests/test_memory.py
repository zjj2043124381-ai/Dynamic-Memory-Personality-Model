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

    def test_cue_effect_depends_on_relative_evidence(self):
        # Rounded probabilities independently calculated from each fraction.
        cases = (
            (((1, 0.25), (1, 1), (1, 1)), 3, 9/16, 11/24, 0.883397, 0.838891),
            (((1, 0), (1, 1)), 3, 1/3, 1/5, 0.768525, 0.672607),
            (((0, 1), (1, -1)), 10, -1/2, -1/2, 0.141851, 0.141851),
            (((1, -1), (1, 1)), 0.5, 0, 1/5, 0.500000, 0.672607),
            (((1, 0.5), (1, 1)), 4, 1/2, 1/2, 0.858149, 0.858149),
            (((0.25, 1), (0.75, -1)), 2.5, -1/4, -1/19, 0.289050, 0.452773),
        )
        for events, r, m0, m1, p0, p1 in cases:
            with self.subTest(events=events):
                hist = [Memory(str(i), 0, v, 0.5, q) for i, (q, v) in enumerate(events)]
                before = predict(hist, 0)
                after = predict(hist, 0, cue="0", multiplier=r)
                self.assertAlmostEqual(before.evidence, m0)
                self.assertAlmostEqual(after.evidence, m1)
                self.assertAlmostEqual(before.probability, p0, delta=5e-7)
                self.assertAlmostEqual(after.probability, p1, delta=5e-7)
                w, v = events[0]
                delta = (r - 1) * w
                total = 1 + sum(q for q, _ in events) + delta
                self.assertAlmostEqual(after.evidence - before.evidence, delta * (v - m0) / total)

    def test_invalid_types_are_rejected_even_without_history(self):
        for bad in (True, "0", 10**1000, None):
            with self.assertRaises(ValueError):
                decay(bad, 0, 1)
        for kwargs in ({"matches": []}, {"matches": False}, {"cue": []}):
            with self.assertRaises(ValueError):
                predict([], 1, **kwargs)
        with self.assertRaises(ValueError):
            predict([object()], 0)

    def test_extreme_factors_must_not_erase_recoverable_signal(self):
        small, large = 2.0**-600, 2.0**600
        item = Memory("a", 0, 1, 0.5, small)
        result = predict([item], 0, cue="a", matches={"a": small}, multiplier=large, gain=large)
        self.assertEqual(result.weights[0][1], small)
        self.assertAlmostEqual(result.probability, sigmoid(1))
        self.assertEqual(decay(large, 1200, 1), small)
        self.assertEqual(decay(1, 1e308, 1e-308), 0)

    def test_delayed_entries_match_four_state_recursion(self):
        # Two masses and two signed masses suffice for fixed context, no cue.
        releases = [(0, Memory("a", 0, 1, .1)),
                    (3, Memory("b", 3, .7, .3, .8)),
                    (6, Memory("c", 1, -1, .9)),  # Arrives after b.
                    (6, Memory("d", 4, -.5, .4, .3))]
        z, seen, last = [0.] * 4, [], 0
        for day in (0, 2, 3, 4, 6, 8, 45, 90):
            new = [event for date, event in releases if date == day]
            for j, h in enumerate((2, 45)):
                z[j] *= 2**(-(day-last)/h)
                z[j+2] *= 2**(-(day-last)/h)
                for event in new:
                    part = (1-event.slow_share, event.slow_share)[j]
                    mass = part * event.confidence * 2**(-(day-event.day)/h)
                    z[j] += mass
                    z[j+2] += mass * event.value
            seen.extend(new)
            expected = (z[2]+z[3]) / (1+z[0]+z[1])
            self.assertAlmostEqual(predict(seen, day).evidence, expected, places=13)
            last = day

    def test_same_neutral_totals_can_hide_opposite_cue_effects(self):
        for sign in (-1, 1):
            events = [Memory("a", 0, sign, .5), Memory("b", 0, -sign, .5)]
            self.assertEqual(predict(events, 0).evidence, 0.)
            cued = predict(events, 0, cue="a", multiplier=3)
            self.assertAlmostEqual(cued.evidence, .4*sign)
            self.assertEqual(predict(events, 0).evidence, 0.)

    def test_predictive_separation_is_not_the_true_expected_gain(self):
        # A fitted model can confidently select a contrast that barely
        # exists. Integrate over the generator and not the model itself.
        history = [Memory("a", 0, 1., 0.)]

        def forecast(half):
            return tuple(predict(history, age, fast_days=half).probability for age in (10, 90))

        actual, fitted = forecast(2), forecast(12)
        self.assertGreater(fitted[0] - fitted[1], .12)
        self.assertLess(actual[0] - actual[1], .03)

        def expected_gain(truth):
            return math.fsum(p * math.log(q / .5) + (1-p) * math.log((1-q) / .5)
                             for p, q in zip(truth, fitted)) / 2

        self.assertAlmostEqual(expected_gain(fitted), .08624448751285553, places=13)
        self.assertAlmostEqual(expected_gain(actual), -.08048751561680684, places=13)
