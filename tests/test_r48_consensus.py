"""Synthetic prequential checks for the exploratory R48 median rule.

Use the frozen uncombined traces and solve both label inequalities directly.
Neither the new forecaster's internal state nor its projection is reused.
"""
from copy import deepcopy
from math import sqrt
from random import Random
from statistics import fmean
import unittest

from dmpm.consensus_strength import predict
from dmpm.safe_strength import predict as original


ARMS = ("consensus", "q_only", "window_only", "unprotected")


def _legacy(h, fit, key):
    trace = []
    original(h, key, fit, trace=trace)
    if key in ("q", "window"):
        return [[v[0] for v in batch] for batch in trace]
    return trace


def _bounds(i, a, w):
    # y=1 gives the lower endpoint, y=0 the upper.
    if a == i:
        return i, i
    return (1-sqrt((1-w)*(1-i)**2+w*(1-a)**2), sqrt((1-w)*i*i+w*a*a))


def _packet(labels):
    return [[[], [[j, 0, y] for j, y in enumerate(labels)]], [[[0, 1]], []]]


class ConsensusTests(unittest.TestCase):
    def _check(self, h, fit):
        old = {k: _legacy(h, fit, k) for k in ("anchor", "person48", "q", "window")}
        traces = {}
        for arm in ARMS:
            trace = []
            loss = predict(h, arm, fit, trace=trace)
            days = [t for t, _ in h if t]
            self.assertEqual(len(trace), len(days))
            computed = fmean(fmean((p-y)**2 for p, (_, y) in zip(ps, ts, strict=True))
                             for ps, ts in zip(trace, days, strict=True))
            self.assertAlmostEqual(computed, loss, places=13)
            traces[arm] = trace
        first, d = {}, 0
        for targets, context in h:
            if targets:
                self.assertGreaterEqual(len(first), 3)
                w = .72 if all(list(first.values())[:3]) else .85
                by_topic = {}
                for j, (k, _) in enumerate(targets):
                    i = min(.99, max(.01, fit[k]))
                    a, m, q, window = (old[key][d][j] for key in old)
                    self.assertAlmostEqual(m, i+w*(a-i))
                    lo, hi = _bounds(i, a, w)
                    # Use sign agreement, not a sorting implementation.
                    proposal = (min(q, window) if min(q, window) > m else
                                max(q, window) if max(q, window) < m else m)
                    observed = tuple(traces[key][d][j] for key in ARMS)
                    self.assertEqual(by_topic.setdefault(k, observed), observed)
                    for arm, p, raw in zip(ARMS, observed, (proposal, q, window, proposal)):
                        self.assertIsInstance(p, float)
                        self.assertGreaterEqual(p, .01)
                        self.assertLessEqual(p, .99)
                        if arm == "unprotected":
                            self.assertAlmostEqual(p, raw, places=12)
                        else:
                            self.assertAlmostEqual(p, max(lo, min(hi, raw)), places=12)
                            for b in (0, 1):
                                limit = (1-w)*(i-b)**2+w*(a-b)**2
                                self.assertLessEqual((p-b)**2, limit+1e-14)
                d += 1
            for src, _, y in context:
                first.setdefault(src, y)
        return traces

    def test_no_target_feedback_or_within_day_release(self):
        h = _packet([1, 1, 1])
        h[1] = [[[0, 1], [1, 0], [0, 0]], [[3, 0, 0]]*9]
        h += [[[], []], [[[1, 0]], []]]
        fit = [.5, .65]
        expected = self._check(h, fit)
        altered = deepcopy(h)
        for ts, _ in altered:
            for t in ts:
                t[1] = 1-t[1]
        self.assertEqual(expected, self._check(altered, fit))
        altered[1][1] = [[3, 0, 1]]*9
        updated = self._check(altered, fit)
        for arm in ARMS:
            self.assertEqual(expected[arm][0], updated[arm][0])
            self.assertNotEqual(expected[arm][-1], updated[arm][-1])

    def test_ninth_step_drops_first_even_across_day_boundary(self):
        h = _packet([1]+[0]*7)
        h[1][1] = [[8, 0, 0]]
        h.append([[[0, 1]], []])
        obs = self._check(h, [.5])
        window = _legacy(h, [.5], "window")
        self.assertAlmostEqual(window[0][0], .2)
        self.assertAlmostEqual(window[1][0], .1)
        self.assertAlmostEqual(obs["unprotected"][1][0], .1)
        self.assertGreater(obs["window_only"][1][0], .1)

    def test_disagreement_and_clipping_both_directions(self):
        h = _packet([1, 1, 0])
        m = _legacy(h, [.5], "person48")
        obs = self._check(h, [.5])
        self.assertEqual(obs["unprotected"], m)
        self.assertLess(obs["q_only"][0][0], m[0][0])
        self.assertGreater(obs["window_only"][0][0], m[0][0])
        for y in (0, 1):
            obs = self._check(_packet([y]*11), [.5])
            p = obs["consensus"][0][0]
            self.assertLess((p-obs["unprotected"][0][0])*(2*y-1), 0.)

    def test_zero_activation_roundoff_and_fifty_steps(self):
        for i, ys in ((.09, [1, 0, 0, 0, 0]), (.5, [0, 0, 1, 1]),
                      (.001, [0]*10), (.999, [1]*10)):
            obs = self._check(_packet(ys), [i])
            for arm in ARMS[:-1]:
                self.assertAlmostEqual(obs[arm][0][0], max(.01, min(.99, i)))
        h = _packet([1]*25+[0]*24)
        h[1][1] = [[49, 0, 1]]
        h.append([[[0, 0]], []])
        obs = self._check(h, [.5])
        for arm in ARMS[:-1]:
            self.assertAlmostEqual(obs[arm][0][0], .5)
            self.assertGreater(obs[arm][1][0], .5)

    def test_random_prefixes_unequal_days_and_repeated_sources(self):
        rng = Random(48144)
        fit = [.002, .09, .3, .5, .6, .7, .995]
        for j in range(24):
            # A repeated exercise after its first response cannot set w twice.
            h = [[[], [[0, 0, 1], [0, 0, 0], [1, 1, 1], [2, 2, j % 2]]]]
            for _ in range(18):
                topics = [rng.randrange(7) for _ in range(rng.randrange(8))]
                t = [[k, rng.randrange(2)] for k in topics + topics[:1]]
                sources = [rng.randrange(3, 24) for _ in range(rng.randrange(9))]
                c = [[s, s % 7, rng.randrange(2)] for s in sources]
                h.append([t, c])
            self._check(h, fit)

    def test_invalid_arm_or_unreleased_history(self):
        with self.assertRaises(ValueError):
            predict(_packet([1, 1, 1]), "other", [.5])
        for arm in ARMS:
            for h in ([], _packet([1, 0]), [[[], [[0, 0, 0]]*5], [[[0, 1]], []]]):
                with self.assertRaises(ValueError):
                    predict(h, arm, [.5])


if __name__ == "__main__":
    unittest.main()
