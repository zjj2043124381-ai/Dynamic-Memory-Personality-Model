"""R48 finite-support certificate tests. All accounts below are synthetic."""
from itertools import product
from math import fsum, sqrt
from statistics import fmean
from unittest.mock import patch
from importlib.util import find_spec
import unittest

if find_spec("numpy") is None:
    raise unittest.SkipTest("R48 bounds checks require NumPy")
if find_spec("psutil") is None:
    raise unittest.SkipTest("R48 bounds checks require psutil")

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.safe_strength import GATE, MAIN, predict
from research.round48 import bounds


def _interval(i, a, w):
    # Independent roots of each binary loss constraint. No endpoint helper.
    return (1-sqrt((1-w)*(1-i)**2+w*(1-a)**2),
            sqrt((1-w)*i**2+w*a**2))


def _history(y=0):
    c = [[0, 0, 1]]*9+[[1, 0, 0], [2, 0, 0]]
    return [[[], c], [[[0, y], [0, 1-y]], [[3, 1, 1]]], [[[1, y]], []]]


def _tail(deltas):
    # Upper 5% using integer weights: each account has 20 units and
    # the tail contains exactly n units, possibly splitting an account.
    ordered = sorted(deltas, reverse=True)
    return fmean(ordered[j//20] for j in range(len(ordered)))


class BoundsTests(unittest.TestCase):
    def test_all_binary_endpoints_and_optional_mute(self):
        grid = (0., .01, .45, .6, .99, 1.)
        for i, u, w, mute, y in product(grid, grid, (0., .72, .85, 1.),
                                        (False, True), (0, 1)):
            a = i if mute else u
            locked, unmuted, free = bounds.limits(i, a, u, w, y)
            for x, v in ((locked, a), (unmuted, u)):
                self.assertAlmostEqual(x, _interval(i, v, w)[y], places=13)
                for label in (0, 1):
                    cap = (1-w)*(i-label)**2+w*(v-label)**2
                    self.assertLessEqual((x-label)**2, cap+1e-14)
                for j in range(21):
                    z = i+j/20*(v-i)
                    if all((z-b)**2 <= (1-w)*(i-b)**2+w*(v-b)**2 for b in (0, 1)):
                        self.assertLessEqual((x-y)**2, (z-y)**2+1e-14)
            self.assertAlmostEqual(free, sorted((i, u))[y])
            self.assertLessEqual((free-y)**2, min((locked-y)**2, (unmuted-y)**2)+1e-14)

    def test_locked_unmuted_are_not_nested(self):
        zero, one = [bounds.limits(.5, .5, .54, .72, y) for y in (0, 1)]
        self.assertLess(zero[0]**2, zero[1]**2)
        self.assertGreater((1-one[0])**2, (1-one[1])**2)

    def test_hindsight_accounts_for_days_and_repeated_topics(self):
        # First day: eleven steps, but three equal sources. Second day:
        # an extra positive on topic 1 released after the first forecasts.
        fit = [.5, .5]
        for y in (0, 1):
            result = bounds.lower_bound(_history(y), fit)
            first = (.5+3.5/17, .5-.5/9)
            second = (.5+.75*4/18+.25*.5/7, .5+.5*(0+.5/7))
            def support(pair, b):
                u, equal = pair
                p = _interval(.5, u, .85)[b]
                return (p, p, sorted((.5, u))[b], (min, max)[b](.5, u, equal))
            choices = [support(first, y), support(first, 1-y), support(second, y)]
            for col, oracle in enumerate(result):
                expected = fsum(q*(v[col]-b)**2 for q, v, b in
                                zip((.25, .25, .5), choices, (y, 1-y, y)))
                self.assertAlmostEqual(oracle, expected, places=13)
            self.assertLess(result[3], result[2])
            # Independent minimization even for identical topics is optimistic.
            for grid in (i/8 for i in range(9)):
                for g in (j/8 for j in range(9)):
                    a = .5+grid*(first[0]-.5)
                    b = .5+g*(second[0]-.5)
                    feasible = ((a-y)**2+(a-1+y)**2)/4+(b-y)**2/2
                    self.assertLessEqual(result[2], feasible+1e-14)

    def test_paired_tail_direction_fraction_and_permutation(self):
        fit = [.5, .5]
        panel = [_history(0)]*18+[_history(1)]*2
        panel.append([[[], [[j, 0, 1] for j in range(5)]], [[[0, 0]], []]])
        controls = (MAIN, *GATE, "full_signal", "item")
        losses = {arm: [predict(h, arm, fit) for h in panel] for arm in controls}
        budget = dict(manifest={}, protocol=bounds.LOCK,
                      scores={a: digest(encode(v)) for a, v in losses.items()})
        with (patch.object(bounds, "validate", return_value={}),
              patch.object(bounds, "fit", return_value=fit),
              patch.object(bounds, "histories", return_value=iter(panel))):
            data = bounds.proof(None, budget)
        self.assertEqual(data["status"], "PARTIAL")
        self.assertEqual(data["release"], "BLOCKED")
        self.assertAlmostEqual(_tail([1., .5]+[0.]*19), 20.5/21)
        floors = list(zip(*(bounds.lower_bound(h, fit) for h in panel)))
        for name, col in zip(bounds.CLASSES, floors, strict=True):
            report = data["hindsight"][name]
            incompatible = []
            for arm in GATE:
                diffs = [x-y for x, y in zip(col, losses[arm])]
                expected = _tail(diffs)
                self.assertAlmostEqual(report["paired_cvar95_floor"][arm], expected)
                if expected > .01+1e-12:
                    incompatible.append(arm)
                if name == "locked":
                    measured = _tail([x-y for x, y in zip(losses[MAIN], losses[arm])])
                    self.assertLessEqual(expected, measured+1e-14)
            self.assertEqual(report["incompatible"], incompatible)
        x, y = [.1, .7], [.7, .1]
        self.assertAlmostEqual(_tail(x)-_tail(y), 0.)
        self.assertAlmostEqual(_tail([a-b for a, b in zip(x, y)]), .6)

    def test_invalid_domains_and_warmup(self):
        for args in ((2, .1, .7), (0, .7, .1), (1, -.1, .1), (0, .1, float("nan"))):
            with self.assertRaises(ValueError):
                bounds.nearest(*args)
        for h in ([], [[[[0, 0]], [[1, 0, 0]]]]):
            with self.assertRaises(ValueError):
                bounds.lower_bound(h, [.5])


if __name__ == "__main__":
    unittest.main()
