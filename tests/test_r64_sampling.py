"""Synthetic TIMSS replication checks. No person data or answer keys."""
from fractions import Fraction
import json
import math
from random import Random
from unittest import TestCase

from research.round64.sampling import jrr


def _expanded(rows, drop=None):
    # Independent tiny-population oracle. Twenty copies per unit of mass
    # make the 5% boundary an exact integer in every replicate.
    sample = []
    for zone, unit, w, a, b in rows:
        n = 20*w
        if drop and drop[0] == zone:
            n *= 2*(drop[1] != unit)
        sample.extend([(a, b)]*n)
    pairs = [(a, b) for a, b in sample if None not in (a, b)]
    d = [a-b for a, b in pairs]

    def top(xs):
        count = len(pairs)//20
        return Fraction(sum(sorted(xs, reverse=True)[:count]), count)

    return {
        "coverage": Fraction(len(pairs), len(sample)),
        "mean": Fraction(sum(d), len(pairs)),
        "harm": Fraction(sum(x > 0 for x in d), len(pairs)),
        "tail5": top(d),
        "tail_gap": top(a for a, _ in pairs)-top(b for _, b in pairs),
    }


class TestSampling(TestCase):
    def test_replicate_specific_denominators(self):
        rows = [(1, 0, 1, 2, 0), (1, 1, 3, 8, 0),
                (2, 0, 2, 5, 0), (2, 1, 4, 1, 0)]
        report = jrr(rows)
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual((report["zones"], report["replicates"]), (2, 4))
        self.assertEqual(report["estimate"]["mean"], 4)
        # Mean replicates 31/6, 9/4, 17/6 and 23/4.
        self.assertAlmostEqual(report["se"]["mean"], 7*math.sqrt(13)/12)
        self.assertEqual(report["se"]["harm"], 0)
        self.assertEqual(report["estimate"]["harm"], 1)
        self.assertAlmostEqual(report["se"]["tail5"], 3/math.sqrt(2))

    def test_tail_order_reversal(self):
        rows = [(1, 0, 1, 90, 100), (1, 1, 1, 50, 0)]
        rows += [(1, i % 2, 1, 0, 0) for i in range(18)]
        est = jrr(rows)["estimate"]
        self.assertAlmostEqual(est["mean"], 2)
        self.assertAlmostEqual(est["harm"], .05)
        self.assertEqual(est["tail5"], 50)
        self.assertEqual(est["tail_gap"], -10)

    def test_fractional_boundary(self):
        rows = [(1, 0, 1, 8, 0), (1, 1, 29, 2, 0)]
        self.assertAlmostEqual(jrr(rows)["estimate"]["tail5"], (8+.5*2)/1.5)

    def test_design_against_exact_expansion(self):
        rng = Random(64029)
        for _ in range(5):
            rows = []
            for z in (2, 5, 12):
                for u in (0, 1):
                    for k in range(7):
                        a = rng.randrange(7) if k else None
                        b = rng.randrange(9) if k != 1 else None
                        rows.append((z, u, rng.randint(1, 4), a, b))
            f = _expanded(rows)
            r = [_expanded(rows, (z, u)) for z in (2, 5, 12) for u in (0, 1)]
            out = jrr(iter(rows))
            self.assertEqual(out["counts"]["missing_pair"], 12)
            self.assertEqual(out["replicates"], 6)
            for k in f:
                expected = math.sqrt(sum((v[k]-f[k])**2 for v in r)/2)
                self.assertAlmostEqual(out["estimate"][k], float(f[k]), places=12)
                self.assertAlmostEqual(out["se"][k], expected, places=12)
            json.dumps(out, allow_nan=False)

    def test_relabel_scale_reverse(self):
        rows = [(1, 0, 1, .1, .3), (1, 1, 3, .8, .1),
                (2, 0, 2, .5, .4), (2, 1, 4, None, .3)]
        changed = [(z+3, 1-u, w*5, a, b) for z, u, w, a, b in reversed(rows)]
        before, after = jrr(rows), jrr(changed)
        for key in ("estimate", "se"):
            for name in before[key]:
                self.assertAlmostEqual(before[key][name], after[key][name])
        self.assertEqual(before["weight"], {"total": 10, "paired": 6})
        self.assertEqual(before["estimate"]["coverage"], .6)

    def test_uncovered_domain_cannot_disappear(self):
        out = jrr([(1, 0, 2, 1, 0), (1, 1, 3, None, 0)])
        self.assertEqual(out["estimate"]["coverage"], .4)
        self.assertEqual(out["estimate"]["harm"], 1.)
        self.assertAlmostEqual(out["se"]["coverage"], math.sqrt(.26))
        self.assertIsNone(out["se"]["harm"])
        self.assertEqual(out["counts"]["empty_replicate"], 1)
        self.assertIn("empty_replicate", out["blocked_by"])
        self.assertEqual(out["status"], "BLOCKED")

    def test_empty_and_zero_weight(self):
        for rows in ([], [(1, 0, 0, 1, 1), (1, 1, 0, 1, 1)]):
            with self.subTest(rows=rows):
                out = jrr(rows)
                self.assertIn("zero_weight", out["blocked_by"])
                self.assertIsNone(out["estimate"]["coverage"])
                self.assertTrue(all(v is None for v in out["se"].values()))
        out = jrr([(1, 0, 2, None, 1), (1, 1, 1, 1, None)])
        self.assertEqual(out["estimate"]["coverage"], 0)
        self.assertEqual(out["se"]["coverage"], 0)
        self.assertIsNone(out["estimate"]["mean"])
        self.assertIn("empty_domain", out["blocked_by"])

    def test_no_silent_psu_drop(self):
        base = [(1, 0, 1, 2, 1), (1, 1, 1, 1, 2), (2, 1, 1, 1, 1)]
        for extra, name in (([], "missing_psu"), ([(2, 0, 0, 8, 0)], "zero_weight_psu")):
            out = jrr(base+extra)
            self.assertEqual(out["counts"][name], 1)
            self.assertEqual(out["replicates"], 0)
            self.assertIn(name, out["blocked_by"])
            self.assertEqual(out["estimate"]["mean"], 0)
            self.assertIsNone(out["se"]["mean"])

    def test_tolerance_only_for_harm(self):
        rows = [(1, 0, 1, 1e-15, 0), (1, 1, 1, 0, 0)]
        strict, loose = jrr(rows), jrr(rows, epsilon=1e-14)
        self.assertEqual(strict["estimate"]["harm"], .5)
        self.assertEqual(loose["estimate"]["harm"], 0.)
        for k in ("mean", "tail_gap", "tail5", "coverage"):
            self.assertEqual(strict["estimate"][k], loose["estimate"][k])

    def test_invalid_inputs(self):
        for row in ((0, 1, 1, 1, 1), (1, 2, 1, 1, 1), (1.5, 1, 1, 1, 1),
                    (1, 0, -1, 0, 0), (1, 0, None, 0, 0), (1, 0, math.inf, 0, 0),
                    (1, 0, 3, math.nan, None), (1, 0, True, 1, 1),
                    (1, 1, 2, "3", 2), (1, 0, 1, 0), (1, 1, 1, 1e308, -1e308)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                jrr([row])
        for value in (-1, True, math.inf):
            with self.assertRaises(ValueError):
                jrr([], epsilon=value)
