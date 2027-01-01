"""Sharp account-level bounds with frozen comparators and unknown C tie order."""
from itertools import product
from math import fsum, sqrt
import unittest

from research.round48 import ties


CONTROLS = ("switch", "q", "window", "person48")


def _row(v72, v85, original):
    # The midpoint and minimax columns are decisions, not realizable orders.
    return ([original, v72, v85, .001, .95], [0]*5, [0.]*5)


def _scores(rows):
    return {k: [r[0][0] if k == "switch" else .023*((i+3*j) % 17)
                for i, r in enumerate(rows)] for j, k in enumerate(CONTROLS)}


def _metrics(loss, scores, prior, cut):
    def cvar(values):
        # Discrete upper tail via the threshold optimization, not a sorted cut.
        return min(z+20*fsum(max(x-z, 0.) for x in values)/len(values) for z in values)

    out = {"A": fsum(loss[:cut])/cut, "B": fsum(loss[cut:])/(len(loss)-cut),
           "mean": fsum(loss)/len(loss), "above_prior": sum(
               x-y > 1e-14 for x, y in zip(loss, prior, strict=True))}
    for name in CONTROLS:
        out[name] = cvar([x-y for x, y in zip(loss, scores[name], strict=True)])
    return out


class PartialOrderTests(unittest.TestCase):
    def test_each_extreme_is_attained_jointly_by_a_single_assignment(self):
        rows = [_row(.25, .02, .02), _row(.06, .37, .06), _row(.22, .18, .22)]
        rows += [_row(.1, .1, .1) for _ in range(18)]
        rows += [_row(.26, .07, .26), _row(.05, .29, .29)]
        scores = _scores(rows)
        prior = [.1]*len(rows)
        split = 7
        # 23 accounts require 1 full and 0.15 of another account for CVaR95.
        values = [_metrics(col, scores, prior, split)
                  for col in product(*(set(r[0][1:3]) for r in rows))]
        self.assertEqual(len(values), 32)
        bounds = ties.partial_order(rows, scores, prior, split)
        for key, extreme in (("lower", min), ("upper", max)):
            result = bounds[key]
            self.assertEqual(set(result["paired_tail"]), set(CONTROLS))
            observed = {m: result[m] for m in ("mean", "A", "B", "above_prior")}
            observed.update(result["paired_tail"])
            for m, value in observed.items():
                self.assertAlmostEqual(value, extreme(v[m] for v in values), places=13)
            self.assertTrue(any(all(abs(v[m]-x) < 1e-13 for m, x in observed.items())
                                for v in values))

    def test_no_ambiguity_and_threshold(self):
        rows = [_row(x, x, x) for x in (.1, .2, .3)]
        bounds = ties.partial_order(rows, _scores(rows), [.1-5e-15, .2-2e-14, .3], 1)
        self.assertEqual(bounds["lower"], bounds["upper"])
        self.assertEqual(bounds["upper"]["above_prior"], 1)
        self.assertEqual(bounds["upper"]["paired_tail"]["switch"], 0.)

    def test_both_uniform_orders_pass_but_joint_worst_fails(self):
        # A single C timestamp with 4 distinct sources. Both orders are legal.
        # With prior .5, three successes and one error yield A=.6, strong=True.
        s72, s85 = (sqrt(.25+.11*w) for w in (.72, .85))
        rows = []
        for labels, y in (((1, 1, 1, 0), 0), ((0, 1, 1, 1), 1)):
            context = [[j, 0, z] for j, z in enumerate(labels)]
            options = ties.possible([context])
            self.assertEqual(options, {.72, .85})
            ties.stress([[[], context], [[[0, y]], []]], {0: .5}, options, rows)
            for j, p in enumerate((s72, s85), 1):
                self.assertAlmostEqual(rows[-1][0][j], (p-y)**2)
        rows.extend(_row(.2, .2, .2) for _ in range(38))
        scores = _scores(rows)
        prior = [.25]*40
        for j in (1, 2):
            tail = _metrics([r[0][j] for r in rows], scores, prior, 20)["switch"]
            self.assertLess(tail, .01)
        gap = ((s85*s85-s72*s72)+((1-s72)**2-(1-s85)**2))/2
        bounds = ties.partial_order(rows, scores, prior, 20)
        self.assertAlmostEqual(bounds["upper"]["paired_tail"]["switch"], gap)
        self.assertAlmostEqual(gap, .0123291989724621)
        self.assertGreater(gap, .01)
        self.assertAlmostEqual(bounds["lower"]["paired_tail"]["switch"], 0.)

    def test_fix_weight_for_whole_account_even_on_conflicting_targets(self):
        context = [[j, 0, z] for j, z in enumerate((1, 1, 1, 0))]
        rows = []
        ties.stress([[[], context], [[[0, 0], [0, 1]], []]], {0: .5},
                    ties.possible([context]), rows)
        rows.append(_row(.1, .1, .1))
        bounds = ties.partial_order(rows, _scores(rows), [.25, .25], 1)
        p, q = (sqrt(.25+.11*w) for w in (.72, .85))
        self.assertAlmostEqual(bounds["upper"]["A"], (q*q+(1-q)**2)/2)
        self.assertAlmostEqual(bounds["lower"]["A"], (p*p+(1-p)**2)/2)
        self.assertLess(bounds["upper"]["A"], (q*q+(1-p)**2)/2)
        self.assertGreater(bounds["lower"]["A"], (p*p+(1-q)**2)/2)

    def test_invalid_lengths_and_empty_bank(self):
        rows = [_row(.1, .2, .1), _row(.3, .1, .3)]
        scores = _scores(rows)
        prior = [.2, .2]
        for bad in (-1, 0, 2, 3):
            with self.subTest(split=bad), self.assertRaises(ValueError):
                ties.partial_order(rows, scores, prior, bad)
        with self.assertRaises(ValueError):
            ties.partial_order([], _scores([]), [], 0)
        for n in (1, 3):
            with self.assertRaises(ValueError):
                ties.partial_order(rows, scores, [.2]*n, 1)
            for key in CONTROLS:
                with self.subTest(arm=key, n=n), self.assertRaises(ValueError):
                    ties.partial_order(rows, {**scores, key: [.2]*n}, prior, 1)

    def test_missing_control_or_impossible_original_are_rejected(self):
        rows = [_row(.1, .2, .1), _row(.3, .1, .3)]
        scores = _scores(rows)
        for name in CONTROLS:
            subset = {k: v for k, v in scores.items() if k != name}
            with self.subTest(missing=name), self.assertRaises(ValueError):
                ties.partial_order(rows, subset, [.2, .2], 1)
        with self.assertRaises(ValueError):
            ties.partial_order(rows, {**scores, "switch": [.15, .3]}, [.2, .2], 1)


if __name__ == "__main__":
    unittest.main()
