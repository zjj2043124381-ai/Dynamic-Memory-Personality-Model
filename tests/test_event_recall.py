"""Decision-time leakage and weighting checks on synthetic offers."""
from dataclasses import replace
import unittest

import sys
from importlib.util import find_spec

if sys.flags.no_site and find_spec("numpy") is None:
    raise unittest.SkipTest("standard-library run without NumPy")

import numpy as np
from scipy.special import expit

from dmpm import event_recall as e


def fake():
    return [e.Offer("x", 1, 1, True, 3, 3., 1, 1.),
            e.Offer("x", 1, 2, True, 2, -1., 0, 0.),
            e.Offer("x", 2, 1, False, 1, -2., 1, -2.),
            e.Offer("x", 4, 2, True, 2, 1., 1, 1.),
            e.Offer("y", 1, 1, False, 2, -3., 0, -3.)]


class RecallTest(unittest.TestCase):
    def test_strict_previous_round(self):
        rows = fake()
        x, y, _, _ = e.design(rows)
        self.assertEqual(x.shape, (5, 25))
        np.testing.assert_array_equal(e.design(reversed(rows))[0], x)
        np.testing.assert_array_equal(x[[0, 1, 4], 7:], 0.)
        rows[0] = replace(rows[0], report=-3., choice=0)
        b, new, _, _ = e.design(rows)
        self.assertNotEqual(y[0], new[0])
        np.testing.assert_array_equal(b[[0, 1, 4]], x[[0, 1, 4]])
        self.assertGreater(np.linalg.norm(x[2:4]-b[2:4]), .01)

    def test_unavailable_report_cannot_move_behavior(self):
        rows = fake()
        x = e.design(rows)[0]
        b = e.design([replace(r, report=6.) for r in rows])[0]
        self.assertTrue(np.any(x[:, 19:] != b[:, 19:]))
        for k in ("public", "behavior"):
            np.testing.assert_array_equal(x[:, e.COLUMNS[k]], b[:, e.COLUMNS[k]])
        # First two rounds' errors are .25 and zero. Missing game 3 is not a round.
        self.assertAlmostEqual(x[3, 19], .25/4)
        self.assertAlmostEqual(x[3, 21], .25/3)
        self.assertAlmostEqual(x[3, 23], (.25/8)/(2.+1./8+1./4))
        self.assertEqual(x[2, 21], 0.)
        self.assertEqual(x[3, 7], .5/4)
        self.assertEqual(x[3, 13], 0.)
        self.assertAlmostEqual(x[3, 24], x[3, 23]/3)

    def test_aggregate_people_then_resample(self):
        _, _, people, games = e.design(fake())
        a = e.mean_by_round(np.array([0., 2., 4., 7., 10.]), people, games)
        np.testing.assert_array_equal(a, [4., 10.])
        r = e.report(a-5., 2300)
        self.assertEqual((r["mean"], r["helped"], r["hurt"], r["tail"]), (2., 1, 1, -1.))
        self.assertEqual(r, e.report(a-5., 2300))

    def test_errors(self):
        with self.assertRaises(ValueError):
            e.parse(b"", "3A")
        for bad in ([], fake()+fake(), [replace(fake()[0], after=False)]+fake()[1:],
                    [replace(fake()[0], value=np.nan)]):
            with self.assertRaises(ValueError):
                e.design(bad)
        with self.assertRaises(ValueError):
            e.report(np.array([]))

    def test_penalty_and_transfer(self):
        x, y, people, games = e.design(fake())
        model = {k: e.fit(x[:, j], y) for k, j in e.COLUMNS.items()}
        for k, j in e.COLUMNS.items():
            grad = x[:, j].T@(expit(x[:, j]@model[k])-y)
            grad[1:] += 4*model[k][1:]
            np.testing.assert_allclose(grad, 0., atol=1.e-6)
        out = e.compare((x, y, people, games), model, 50)
        self.assertEqual(out["all"]["rounds"], 4)
        self.assertEqual(out["after"]["n"], 1)
        self.assertEqual(out["before"]["choices"], 2)
