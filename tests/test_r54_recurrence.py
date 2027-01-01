"""Matured-feedback controls. Tests use the locked coefficients and synthetic paths."""
from copy import deepcopy
import json
from math import exp, log
from pathlib import Path
from random import Random
from unittest import TestCase

from dmpm import stop_memory as sm
from research.round54 import independent


class TestMaturedFeedback(TestCase):
    @classmethod
    def setUpClass(cls):
        file = Path(independent.__file__).with_name('lock.json')
        cls.model = json.loads(file.read_bytes())['models']['1']

    def test_both_feedback_bits_are_used_in_the_index(self):
        # Indexing can represent disagreement, even if the test panel cannot.
        for s in (-1, 1):
            for fast in (0, 1):
                for trace in (0, 1):
                    latest = s*(sm.COST+1e-6*fast)
                    smooth = s*(sm.COST+1e-6*trace)
                    code = sm.index('dual', s, latest, smooth)
                    self.assertEqual(code, 4*(s > 0)+2*fast+trace)

    def test_locked_two_feedback_separation_is_empty(self):
        # r is recent, s is slow and b=.65r+.35s. At most two matured
        # labels y1,y2 exist. Equal y imply equal signed evidence bits
        # since every base is farther from 0 and 1 than the payoff threshold.
        def p(key, x):
            a, slope = self.model[key]
            self.assertGreater(slope, 0.)
            return 1/(1+exp(-a-slope*x))

        def inv(key, v):
            a, slope = self.model[key]
            return (log(v/(1-v))-a)/slope

        def base(x):
            return .65*p('recent', x)+.35*p('slow', x)

        cutoff = sm.COST/.008
        self.assertTrue(cutoff < .03 < base(-.5) < base(.5) < .97 < 1-cutoff)
        self.assertTrue(.486 < p('recent', 0.) < .487)
        # A second continuation requires the previous forecast p1 to have
        # passed both anchors. For y1=1, p1+h1 >= 1.15*.486-.004;
        # for y1=0 apply the same bound to 2-p1-h1. This controls the
        # one-sided r1-s1 discrepancy in either case.
        self.assertGreater(1.15*min(.486, 1-.487)-.004, .55)
        self.assertLess((.004+(.008-.000025)/.55)/.15, .125)
        # If y1=1,y2=0 and the evidence bits disagreed, the signed
        # half-weighted residual would imply b1+.5*b0 <= .5+1.5*cutoff.
        self.assertLess(.5+1.5*cutoff, .508)
        lower_b1 = .486-.35*.125
        lower_x0 = 2*inv('slow', .486-.125)-inv('recent', .508+.35*.125)
        self.assertGreater(lower_x0, -.20)
        self.assertGreater(lower_b1+.5*base(-.20), .508)
        # If y1=0,y2=1, disagreement instead requires b1+.5*b0 >=
        # 1-1.5*cutoff. Both contradictions use x0=2*mean(x0,x1)-x1.
        self.assertGreater(1-1.5*cutoff, .992)
        upper_b1 = .487+.35*.125
        upper_x0 = 2*inv('slow', .487+.125)-inv('recent', .492-.35*.125)
        self.assertLess(upper_x0, .20)
        self.assertLess(upper_b1+.5*base(.20), .992)

    def test_signed_payoff_recurrence_and_absorbing_stops(self):
        # Recompute realized net changes by differencing squared losses.
        # Fit-free artificial cells differentiate sign-only vs feedback gates.
        model = deepcopy(self.model)
        for name, n in zip(('dual', 'fast', 'trace', 'sign'), (8, 4, 4, 2)):
            model[name] = [[.001*(j % 2), 0., 1] for j in range(n)]
        rng = Random(54004)
        seen = set()
        for _ in range(240):
            middle = rng.random()
            row = [min(.99, max(.01, middle+rng.uniform(-.03, .03))) for _ in range(5)]
            raw = sm.stream(row, 'dynamic', model)
            ref = sm.stream(row, 'base', model)
            for name in ('dual', 'fast', 'trace', 'sign', 'agree', 'contrary'):
                actual = sm.stream(row, name, model)
                history = []
                active = True
                for t, (_, direction) in enumerate(raw):
                    if t and direction:
                        y = int(row[t] >= .5)
                        history.append((ref[t-1][0]-y)**2-(raw[t-1][0]-y)**2-.000025)
                        recent = history[-1] > 0
                        smoothed = sum(x*2**i for i, x in enumerate(history)) > 0
                        accept = dict(agree=recent, contrary=not recent, fast=recent,
                                      trace=smoothed, dual=smoothed, sign=direction > 0)[name]
                        seen.add((direction, recent))
                        active &= accept
                    self.assertEqual(actual[t], raw[t] if active else ref[t])
        self.assertEqual(seen, {(s, v) for s in (-1, 1) for v in (False, True)})

    def test_first_possible_discount_disagreement_and_longer_witness(self):
        # A single matured payoff is the same for every discount. At two
        # observations, a different discount suffices on a feasible path.
        for prefix, decay, expected in [
            ([.451, .501, .461], .8, -61.473399036),
            ([.4503, .5001, .5001, .5001, .47], .5, -8.011405456)
        ]:
            row = prefix+[None]
            path = sm.stream(row, 'dynamic', self.model)
            self.assertTrue(all(d == -1 for _, d in path))
            base = sm.stream(row, 'base', self.model)
            half = sm.stream(row, 'half', self.model)
            for (p, _), (b, _), (h, _) in zip(path, base, half, strict=True):
                worst = max((p-y)**2-(v-y)**2 for y in (0, 1) for v in (b, h))
                self.assertLess(worst+.000025, .008)
            residuals = [.008*(int(x >= .5)-b) for x, (b, _) in zip(prefix[1:], base)]
            weights = [decay**j for j in range(len(residuals))]
            ew = sum(x*w for x, w in zip(reversed(residuals), weights))/sum(weights)
            self.assertAlmostEqual((-ew-sm.COST)*1e6, expected, places=6)
            self.assertEqual(sm.index('dual', -1, residuals[-1], ew), 2)
            if len(residuals) == 2:
                half_ew = (residuals[0]/2+residuals[1])/1.5
                self.assertEqual(sm.index('dual', -1, residuals[-1], half_ew), 3)
