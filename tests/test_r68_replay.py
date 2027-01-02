"""Synthetic replay, including adversarial balances and unknown aliases."""
from copy import deepcopy
from math import nextafter, sqrt
from unittest import TestCase

from research.round68 import replay as r


A, B, U = [0, 1, -1, 0], [0, 1, -1, 1], [0, 5, -1, 1]


def models():
    all_heads = {}
    for arm in r.ARMS:
        name = arm if arm in ("logit", "subject", "pooled") else "memory"
        width = dict(subject=2, pooled=1).get(arm, 5)
        offsets = [0., 0.] if arm == "logit" else [.5, .6]
        fine = dict(arm=name, keys=[A, B], prior=[.5, .5], offset=offsets, beta=[0.]*width, frozen=True)
        all_heads[arm] = dict(arm=arm, fine=fine)
        if arm == "mix_cap":
            all_heads[arm]["coarse"] = dict(fine, keys=[A], prior=[.5], offset=[.2])
    return all_heads


def packet(*pairs):
    return dict(schema="r66-frozen-v1", stage="validation",
                rows=[[i, str(i), "first", old, test] for i, (old, test) in enumerate(pairs)])


class ReplayTests(TestCase):
    def test_exact_debit_both_directions_and_endpoint_rounding(self):
        self.assertEqual(r._debit(.75, .5), 5*r.TICKS//16)
        self.assertEqual(r._debit(.25, .5), 5*r.TICKS//16)
        self.assertEqual(r._debit(.75, .75), 0)
        self.assertEqual(r._debit(nextafter(.5, 1.), .5), 1)
        for q, p in ((.5, .6), (.5, .4), (.01, .4), (.99, .5), (0., 1.), (1., 0.)):
            for fixed in (True, False):
                for balance in (0, 1, 5, 55555, r.INITIAL):
                    x, left = r._step(q, p, balance, fixed)
                    cost = r._debit(x, q)
                    limit = min(balance, r.INITIAL//20) if fixed else balance
                    self.assertEqual(left+cost, balance)
                    self.assertLessEqual(cost, limit)
                    self.assertLessEqual(min(q, p), x)
                    self.assertLessEqual(x, max(p, q))
                    self.assertGreater(r._debit(nextafter(x, p), q), limit)

    def test_exact_one_tick_charged_without_refund(self):
        offer = nextafter(.5, .6)
        self.assertEqual(r._step(.5, offer, 1, False), (offer, 0))
        self.assertEqual(r._step(.5, offer, 0, False), (.5, 0))

    def test_same_query_different_remaining_balance(self):
        prepared = r._prepare(models())
        old = [(r._key(B), 1)]*5
        for name in ("fixed", "reserve"):
            series = list(r._stream(old, [r._key(A)]*40, name, prepared[name]))
            self.assertLessEqual(sum(r._debit(p, .5) for p in series), r.INITIAL)
            self.assertEqual(series[-1], .5)
            if name == "reserve":
                self.assertEqual(series[0], .504)
                self.assertLess(series[1], series[0])
            else:
                self.assertAlmostEqual(series[0], sqrt(.25+.0004))
                self.assertEqual(series[0], series[19])
        data = packet(([[B, 1]]*5, [[A, 1]]*40), ([[B, 1]]*5, [[A, 1]]*40))
        scores, _ = r.report(data, models())
        for name in r.ARMS:
            self.assertEqual(scores[name][0], scores[name][1])

    def test_unknown_key_never_buys_an_action(self):
        fitted = models()
        for a in ("reserve", "fixed", "selective", "memory"):
            fitted[a]["fine"]["beta"][-1] = .3
        data = packet(([[B, 1]]*4+[[U, 1]], [[U, 0]]))
        p, _ = r.report(data, fitted)
        self.assertAlmostEqual(p["memory"][0], .55**2)
        self.assertAlmostEqual(p["selective"][0], .546**2)
        self.assertEqual(p["memory"], p["fixed"])
        self.assertEqual(p["memory"], p["reserve"])

    def test_short_freeze_coarse_and_subject(self):
        fitted = models()
        fitted["subject"]["fine"]["beta"] = [.1, .1]
        old = [[A, 1]]*4
        data = packet((old, [[A, 0]]), (old+[[B, 0]], [[A, 0]]))
        p, _ = r.report(data, fitted)
        self.assertAlmostEqual(p["subject"][0], (.5+.1*(2/12+2/8))**2)
        self.assertAlmostEqual(p["mix_cap"][1], .496**2)
        for arm in ("reserve", "fixed", "selective", "mix_cap"):
            self.assertEqual(p[arm][0], .25)

    def test_prefix_union_accumulates_and_survives_recovery(self):
        fitted = models()
        fitted["pooled"]["fine"]["offset"][0] = .496
        early = [[A, 0]]*3+[[A, 1]]*4
        p, counts = r.report(packet(([], early), ([], early[::-1])), fitted)
        self.assertLess(p["reserve"][0], p["pooled"][0])
        self.assertEqual(counts, dict(memory=0, logit=0, pooled=1, any=1))

    def test_tolerance_and_comparison(self):
        data = packet(([], [[A, 0]]))
        for delta, count in ((0., 0), (3e-13, 0), (2e-12, 1)):
            fitted = models()
            fitted["pooled"]["fine"]["offset"][0] = sqrt(.25-.008-delta)
            result = r.report(data, fitted)
            scores, hits = deepcopy(result)
            self.assertEqual(hits["any"], count)
            self.assertEqual(max(r.compare(result, scores, hits).values()), 0)
            with self.assertRaises(ValueError):
                r.compare(result, scores, dict(hits, pooled=True))
            with self.assertRaises(ValueError):
                r.compare(result, dict(scores, subject=[float("nan")]), hits)

    def test_invalid_inputs(self):
        for ticks in (-1, True, .1, r.INITIAL+1):
            with self.assertRaises(ValueError):
                r._step(.5, .6, ticks, False)
        for x in (float("nan"), float("inf"), 2., -1.):
            with self.assertRaises(ValueError):
                r._debit(.5, x)
        for data in (packet(([], [])), packet(([], [[A, True]])),
                     dict(packet(([], [[A, 0]])), stage="dev")):
            with self.assertRaises(ValueError):
                r.report(data, models())
