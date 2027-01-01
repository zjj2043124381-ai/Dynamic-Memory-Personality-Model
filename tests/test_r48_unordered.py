"""Synthetic sequence checks for the post-hoc R48 unordered-source rules."""
from copy import deepcopy
from itertools import combinations
from math import fsum, prod, sqrt
from random import Random
from statistics import fmean
import unittest

from dmpm.unordered_strength import predict


ARMS = ("unordered", "unordered_fixed", "unordered_static")


def _coefficient(past):
    rates = [fmean(y for src, _, y in past if src == s)
             for s in sorted({src for src, _, _ in past})]
    if len(rates) >= 3:
        return .85-.13*fmean(prod(triple) for triple in combinations(rates, 3))
    return None


def _reference(history, fit, arm):
    """Rebuild from previous days; enumerate triples instead of a recurrence."""
    def clip(p):
        return min(.99, max(.01, p))

    past, w, last = [], None, None
    for targets, context in history:
        if targets:
            if w is None:
                raise ValueError("missing previous-day support")
            shifts = []
            for k, _ in targets:
                local = [y-fit[k] for _, j, y in past if j == k]
                global_sum = fsum(y-fit[j] for _, j, y in past)
                d = .75*global_sum/(len(past)+6)+.25*fsum(local)/(len(local)+6)
                i = clip(fit[k])
                a = i if len(past) < 50 and abs(d) <= .05+1e-14 else clip(fit[k]+d)
                m = i+w*(a-i)
                if i == a or arm == "unordered_fixed":
                    p = m
                else:
                    ends = (1-sqrt((1-w)*(1-i)**2+w*(1-a)**2),
                            sqrt((1-w)*i*i+w*a*a))
                    preferred = a if (a-i)*(last-w*(a-i)) > 0 else i
                    p = min(ends, key=lambda z: abs(z-preferred))
                shifts.append((p, i, a, w))
            yield shifts
        if context:
            past.extend(context)
            last = fmean(y-fit[k] for _, k, y in context)
            if w is None:
                w = _coefficient(past)
                if w is not None and arm == "unordered_static":
                    w = .85


class UnorderedTests(unittest.TestCase):
    def _check(self, h, fit, arm):
        before = deepcopy(h)
        trace = []
        score = predict(h, arm, fit, trace=trace)
        self.assertEqual(h, before)
        targets = [t for t, _ in h if t]
        losses = []
        for day, expected, observed in zip(trace, _reference(h, fit, arm), targets, strict=True):
            brier = []
            for x, (p, i, a, w), (_, y) in zip(day, expected, observed, strict=True):
                self.assertAlmostEqual(x, p, delta=1e-12)
                self.assertLessEqual(min(i, a)-1e-14, x)
                self.assertLessEqual(x, max(i, a)+1e-14)
                for z in (0, 1):
                    self.assertLessEqual((x-z)**2, (1-w)*(i-z)**2+w*(a-z)**2+1e-14)
                brier.append((x-y)**2)
            losses.append(fmean(brier))
        self.assertAlmostEqual(score, fmean(losses), delta=1e-14)
        return trace

    def test_completed_day_all_sources_and_later_changes_cannot_reselect_w(self):
        h = [[[], [[1, 0, 1], [2, 0, 1]]],
             [[], [[3, 0, 1], [1, 0, 0], [4, 0, 1]]],
             [[[0, 1]], [[1, 0, 1], [5, 0, 0], [2, 0, 0]]],
             [[[0, 0]], []]]
        # Warm-up source rates (.5, 1, 1, 1) yield (3*.5+1)/4.
        w = .85-.13*.625
        p, q = self._check(h, [.25], "unordered_fixed")
        self.assertAlmostEqual(p[0], .25+w*(4-5*.25)/11)
        self.assertAlmostEqual(q[0], .25+w*(5-8*.25)/14)
        for arm in ARMS:
            self._check(h, [.25], arm)

    def test_release_clock_and_target_blindness(self):
        h = [[[], [[j, 0, 1] for j in range(5)]],
             [[[0, 0], [0, 1]], []], [[], []], [[[0, 1]], [[6, 0, 0]]],
             [[[0, 1]], []], [[[0, 1]], []]]
        for arm in ARMS:
            trace = self._check(h, [.5], arm)
            self.assertEqual(trace[0], trace[1]*2)
            self.assertEqual(trace[2], trace[3])
            flipped = deepcopy(h)
            for targets, _ in flipped:
                for row in targets:
                    row[1] = 1-row[1]
            self.assertEqual(trace, self._check(flipped, [.5], arm))
            altered = deepcopy(h)
            altered[3][1][0][2] = 1
            other = self._check(altered, [.5], arm)
            self.assertEqual(trace[:2], other[:2])
            self.assertNotEqual(trace[2], other[2])

    def test_old_first_three_flip_is_absent_and_full_day_membership_matters(self):
        prior = [.5]
        cs = [[j, 0, int(j < 3)] for j in range(4)]
        t = [[0, int(j < 7)] for j in range(13)]
        h = [[[], cs], [t, []]]
        rev = [[[], cs[::-1]], [t, []]]
        # Only one of four triples is perfect. Splitting the fourth observation
        # off into the next day changes the coefficient despite the same counts.
        split = [[[], cs[:3]], [[], cs[3:]], [t, []]]
        for arm in ARMS:
            day = self._check(h, prior, arm)
            self.assertEqual(day, self._check(rev, prior, arm))
            w = .85 if arm == "unordered_static" else .85-.13/4
            expected = .5+w*.1 if arm == "unordered_fixed" else sqrt(.25+.11*w)
            self.assertAlmostEqual(day[0][0], expected)
            self.assertEqual(len(set(day[0])), 1)
            if arm == "unordered_fixed":
                self.assertAlmostEqual(self._check(split, prior, arm)[0][0], .572)

    def test_strict_threshold_and_negative_shift(self):
        # 78 correct over 102 steps. D=.25 and latest L=17/80=.85*D.
        # Equality goes to I; the mirrored case checks a negative shift.
        prefix = [[0, 0, 0]]+[[1+j%2, 0, 1] for j in range(21)]
        last = [[3, 0, int(j < 57)] for j in range(80)]
        for flip in (0, 1):
            h = [[[], [[s, k, y^flip] for s, k, y in ctx]] for ctx in (prefix, last)]
            h.append([[[0, 1]], []])
            p = self._check(h, [.5], "unordered")[0][0]
            self.assertAlmostEqual(p if flip else 1-p, sqrt(.15*.25+.85*.25**2))

    def test_dead_zone_and_unclipped_residuals(self):
        h = [[[], [[j, 0, int(j == 0)] for j in range(5)]], [[[0, 1]], []]]
        for arm in ARMS:
            for base in (.09, .09-1e-14, .09-1e-12, .001, .999):
                p = self._check(h, [base], arm)[0][0]
                if base in (.09, .09-1e-14):
                    self.assertEqual(p, base)
                if base == .09-1e-12:
                    self.assertGreater(p, base)
            h50 = [[[], [[j%4, 0, int(j < 25)] for j in range(49)]],
                   [[[0, 1]], [[1, 0, 1]]], [[[0, 1]], []]]
            x, y = self._check(h50, [.5], arm)
            self.assertEqual(x, [.5])
            self.assertGreater(y[0], .5)

    def test_random_multitopic_histories_and_within_day_permutations(self):
        rng = Random(48319)
        fit = [.07, .31, .543, .79, .989]
        for _ in range(20):
            h = [[[], [[j, j%4, rng.randrange(2)] for j in range(5)]]]
            for day in range(10):
                ts = [[rng.randrange(5), rng.randrange(2)] for _ in range(day%4)]
                cs = [[rng.randrange(10), rng.randrange(5), rng.randrange(2)]
                      for _ in range(rng.randrange(15))]
                h.append([ts, cs])
            shuffled = deepcopy(h)
            for _, cs in shuffled:
                rng.shuffle(cs)
            for arm in ARMS:
                self.assertEqual(self._check(h, fit, arm), self._check(shuffled, fit, arm))

    def test_no_scoring_before_third_source_or_without_targets(self):
        early = [[[], [[1, 0, 1], [2, 0, 1], [2, 0, 0]]],
                 [[[0, 1]], [[3, 0, 1]]]]
        for arm in ARMS:
            for h in (early, early[:1]):
                with self.assertRaises(ValueError):
                    predict(h, arm, [.5])
        with self.assertRaises(ValueError):
            predict([[[], [[j, 0, 1] for j in range(3)]], [[[0, 1]], []]], "missing", [.5])

    def test_endpoint_can_cross_prior_despite_fixed_w_and_valid_envelope(self):
        # No ordering ambiguity. Both methods share I=.43, A=.62 and w=.72.
        h = [[[], [[j, 0, 1] for j in range(3)]], [[[0, 0], [0, 1]], []]]
        fixed = self._check(h, [.43], "unordered_fixed")[0][0]
        dynamic = self._check(h, [.43], "unordered")[0][0]
        self.assertAlmostEqual(fixed, .5668)
        self.assertAlmostEqual(dynamic, sqrt(.28*.43**2+.72*.62**2))
        # Opposite answers give Brier .25+(p-.5)^2, tied at p=.43 or .57.
        self.assertLess(predict(h, "unordered_fixed", [.43]), .2549)
        self.assertGreater(predict(h, "unordered", [.43]), .2549)


if __name__ == "__main__":
    unittest.main()
