"""Clock, information flow and paired accounting tests for experiment 03."""

import itertools
import json
import random
import unittest
from unittest.mock import Mock, patch

from six_rounds import exp03 as exp


class RestoreTest(unittest.TestCase):
    def test_exact_clock_no_retrigger_and_clipped_last_block(self):
        spans, forced = exp.schedule([True] * 20, 3, 4)
        self.assertEqual(spans, [(0, 3), (7, 10), (14, 16)])
        self.assertEqual(forced, 0)
        self.assertEqual(exp.schedule([True] * 9, 1, 2, 3)[0], [(0, 1), (3, 4), (6, 7)])
        self.assertEqual(exp.schedule([False] * 9, 1, 2, 3), ([(2, 3), (5, 6), (8, 9)], 3))
        with self.assertRaises(ValueError):
            exp.schedule([True] * 6, 1, 2, 3)

    def test_uniform_random_support(self):
        # Exhaust all feasible placements of two blocks of lengths 2 and 1.
        actual = []
        rng = Mock()
        for bars in itertools.combinations(range(5), 2):
            rng.sample.return_value = bars
            actual.append(exp.random_schedule(rng, 2, 1, 7, 3))
        rng.sample.assert_called_with(range(5), 2)
        expected = [[(i, i + 2), (j, j + 1)] for i in range(7) for j in range(i + 3, 7)]
        self.assertCountEqual(actual, expected)

    def test_all_schedules_match_by_person(self):
        rng = random.Random(3)
        for duration, cooldown in (*exp.GRID, (1, 0), (exp.BUDGET, 0)):
            for path in exp.trajectories():
                signals = [s for s, _ in exp.forecasts(*path[:2])]
                policy, _ = exp.schedule(signals, duration, cooldown)
                control = exp.random_schedule(rng, duration, cooldown)
                self.assertEqual([e - s for s, e in policy], [e - s for s, e in control])
                for spans in (policy, control):
                    self.assertEqual(sum(e - s for s, e in spans), exp.BUDGET)
                    self.assertTrue(0 <= spans[0][0] < spans[-1][1] <= exp.TEST)
                    for (_, end), (start, _) in zip(spans, spans[1:]):
                        self.assertGreaterEqual(start - end, cooldown)

    def test_blind_to_current_future_and_latent_state(self):
        train, outcomes, p = next(exp.trajectories())
        a = list(exp.forecasts(train, outcomes))
        for cut in range(exp.TEST):
            changed = outcomes[:cut] + tuple(1 - v for v in outcomes[cut:])
            b = list(exp.forecasts(train, changed))
            self.assertEqual(a[:cut + 1], b[:cut + 1])
            for d, c in exp.GRID:
                def prefix(rows):
                    spans, _ = exp.schedule([s for s, _ in rows], d, c)
                    return [span for span in spans if span[0] <= cut]
                self.assertEqual(prefix(a), prefix(b))
        signals, score, audit, refs = exp.replay(train, outcomes, p)
        other, alt, new_audit, new_refs = exp.replay(train, outcomes, [1 - v for v in p])
        self.assertEqual((signals, refs), (other, new_refs))
        self.assertEqual(score([(1, 4)]), alt([(1, 4)]))
        self.assertNotEqual(audit, new_audit)

    def test_expected_harm_misses_and_pause(self):
        stats = exp.evaluate([(0, 2), (5, 7)], 2, [2, -1, -1, 0, -1, 1, -2, -3])
        self.assertEqual(stats, dict(reads=4, starts=2, false_blocks=1, false_reads=2,
                                     missed=3, paused=2, missed_paused=1, missed_exhausted=1,
                                     expected_excess=0))

    def test_pairing_and_replay(self):
        self.assertEqual(exp.comparison([2, 12], [1, 11]),
                         dict(delta_ci95=[1, 1, 1], harmed=2))
        with patch.object(exp, "trajectories", wraps=exp.trajectories) as paths:
            result = exp.run()
            paths.assert_called_once_with()
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), exp.run())
        self.assertEqual([(x["duration"], x["cooldown"]) for x in result["grid"]], list(exp.GRID))
        for cell in [result["probe"], result["durable"], *result["grid"]]:
            self.assertEqual(cell["reads"], exp.N * exp.BUDGET)
            self.assertEqual(cell["paused"], (cell["starts"] - exp.N) * cell["cooldown"])
            self.assertGreaterEqual(cell["missed"], cell["missed_paused"] + cell["missed_exhausted"])
            delta, low, high = cell["vs_random"]["delta_ci95"]
            self.assertAlmostEqual(delta, cell["logloss"] - cell["random_logloss"], places=6)
            self.assertLessEqual(low, delta)
            self.assertGreaterEqual(high, delta)


if __name__ == "__main__":
    unittest.main()
