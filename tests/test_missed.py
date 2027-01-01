"""Synthetic tests only. Real outcomes are not used for thresholds or fixtures."""
import itertools
import math
import unittest

import sys
from importlib.util import find_spec

if sys.flags.no_site and find_spec("numpy") is None:
    raise unittest.SkipTest("standard-library run without NumPy")

import numpy as np

from dmpm import missed as m
from dmpm import timing as t


def replay(index, y, public, private, bits):
    """Independent probability-space reconstruction; charge the whole calendar."""
    total, w, was_read = 0., .5, False
    for day, read in enumerate(bits):
        if read:
            total -= 25*(.0011 + (.00025 if day and not was_read else 0.))
            for j in np.flatnonzero(index == day):
                a, b = public[j], private[j]
                if y[j] < 0:
                    a, b = 1-a, 1-b
                mix = (1-w)*a+w*b
                total += math.log(mix/a)
                w = w*b/mix
        was_read = read
    return total/150


class MissedTest(unittest.TestCase):
    def test_calendar_and_selection(self):
        row = (1, -1, 1)
        old = dict.fromkeys(range(2, 122), row)
        now = dict.fromkeys(range(2, 202), row)
        hole = dict(old)
        del hole[121]
        missed = dict(now)
        del missed[151]
        del missed[2]
        del now[175]
        self.assertEqual(m.eligible([(old, now), (hole, now)]), [])
        pairs = m.eligible([(old, missed), (hole, missed)])
        self.assertEqual([len(p[1]) for p in pairs], [148, 148])
        data = m.observed(pairs, {"state_window": np.zeros(13)})
        self.assertEqual(np.bincount(data[0][2]).tolist(), [24, 25, 25, 25, 25, 24])

    def test_rebuild_without_future(self):
        rng = np.random.default_rng(582)
        a, b = rng.choice([-1., 1.], (2, 7, 3))
        for name in t.SCALE:
            priors = {name: np.zeros(13)}
            pred = m.forecast((a, b), name, priors)
            alt = m.forecast((a, b), name, priors, (a,))
            np.testing.assert_allclose(pred, alt[0], atol=1.e-12)
            x = np.vstack([t.g.v.l.designs(run, (name,))[name] for run in (a, b)])
            np.testing.assert_array_equal(x[0], x[len(a)])
            direct = t.g.v.ts.forecast(x, np.vstack((a, b))[:, 0], np.zeros((1, 13)))
            np.testing.assert_allclose(pred, direct[0], atol=1.e-12)
            b2 = b.copy()
            b2[2:] *= -1
            changed = m.forecast((a, b2), name, priors, (a,))
            np.testing.assert_allclose(alt[:, :10], changed[:, :10], atol=1.e-12)

    def test_full_fees_and_observed_averages(self):
        rng = np.random.default_rng(121)
        idx = np.repeat(np.arange(6), [9, 25, 10, 12, 24, 25])
        y = rng.choice([-1., 1.], len(idx))
        a, b = rng.uniform(.3, .7, (2, len(y)))
        *row, count = m.blocks(idx, y, a, b)
        scores = t.Scores(*(z[None] for z in row))
        real = t.returns(scores.log_ratio)[0]
        expected = [replay(idx, y, a, b, (1,)+tail)
                    for tail in itertools.product((0, 1), repeat=5)]
        np.testing.assert_allclose(real, expected, atol=1.e-14)
        x = t.inputs(scores, count[None])
        for prefix in range(1, 32):
            seen = idx < prefix.bit_length()
            loss = -np.log(np.where(y[seen] > 0, a[seen], 1-a[seen]))
            self.assertAlmostEqual(x[0, prefix-1, 9], loss.mean())
        with self.assertRaises(ValueError):
            m.blocks(idx[9:], y[9:], a[9:], b[9:])

    def test_causal_decisions_and_last_date(self):
        # At k=2, mean is 0.3, unlike the unweighted mean of 0.45.
        loss = np.array([.7, .2, .35, .1, .3, 2.])
        count = np.array([5, 20, 21, 22, 23, 24])
        self.assertEqual(m.dates(2, loss, count, 0.), (3, 3))
        self.assertEqual(m.dates(2, loss, count, -2.), (3, 6))
        self.assertEqual(m.dates(2, np.ones(6), count, 0.), (5, 6))
        self.assertEqual(m.dates(4, np.arange(6), count, 0.), (5, 5))
        self.assertEqual(m.dates(4, np.arange(6), count, math.log(.25)), (5, 5))
        with self.assertRaises(ValueError):
            m.dates(5, loss, count, 0.)

    def test_policy_prefixes(self):
        take = np.ones((6, 31), bool)
        for k in range(1, 6):
            take[k-1, 2**k-2] = False
        loss = np.ones((6, 6))
        test = t.Scores(np.arange(36).reshape(6, 6)*.002, loss, loss, loss)
        scores, (first, days, table), bought = m.paths(test, loss*25, take)
        self.assertEqual((first.tolist(), days.tolist(), bought), ([1, 2, 3, 4], [5]*4, 0))
        values = t.returns(test.log_ratio)-.000005
        for i in range(4):
            prefix = [1]*(i+1)+[0]
            for day in range(i+2, 6):
                bits = prefix+[int(j == day) for j in range(i+2, 6)]
                plan = t.MENU.tolist().index(bits)
                self.assertEqual(table[i, day], values[i, plan])
            self.assertEqual(scores["off"][i], scores["optional"][i])
            self.assertEqual(scores["forced"][i], table[i, 5])
            self.assertEqual(scores["continuous"][i], scores["net"][i])
        for v in scores.values():
            np.testing.assert_array_equal(v[-2:], scores["net"][-2:])

    def test_shuffled_bootstrap_equals_exhaustive_permutations(self):
        first, chosen = np.array([1, 2, 1, 1]), np.array([3, 4, 3, 5])
        a = np.random.default_rng(271).normal(size=(4, 6))
        draws = np.array(list(itertools.product(range(4), repeat=4)))
        result = m.matched(first, chosen, a, draws)
        for ix, row in enumerate(draws):
            truth = a[row, chosen[row]].mean()
            legal = [a[row, chosen[list(p)]].mean() for p in itertools.permutations(row)
                     if np.array_equal(first[row], first[list(p)])]
            self.assertAlmostEqual(result[ix], truth-np.mean(legal), places=13)
        with self.assertRaises(ValueError):
            m.matched(first, first, a, draws)

    def test_future_ceiling_keeps_first_pause(self):
        rng = np.random.default_rng(732)
        loss = np.ones((7, 6))
        test = t.Scores(rng.normal(0, .4, (7, 6)), loss, loss, loss)
        take = np.ones((7, 31), bool)
        for k in range(1, 6):
            take[k-1, 2**k-2] = False
        scores, calendar, _ = m.paths(test, loss*25, take)
        scores["all"] = t.returns(test.log_ratio)[:, -1]
        data = m.upper_bounds(test, take, scores, calendar)
        self.assertEqual(data["never_paused"]["n"], 2)
        self.assertAlmostEqual(data["never_paused"]["change"]["mean"], -.000005)
        for name, limit in [("single", 1), ("any_later", 6)]:
            best = []
            for i, row in enumerate(test.log_ratio):
                vals = []
                for use in t.MENU:
                    if np.argmax(~use) != (i+1 if i < 5 else 0):
                        continue
                    if sum(use[i+2:]) > limit:
                        continue
                    fee = sum(use)*.0011/6+sum(~use[:-1] & use[1:])*.00025/6
                    vals.append(math.log((1+math.exp(sum(row[use])))/2)/150-fee)
                best.append(max(vals)-m.SCREEN-scores["all"][i])
            self.assertAlmostEqual(data[name]["mean"], np.mean(best))
        self.assertGreaterEqual(data["any_later"]["mean"], data["single"]["mean"])

    def test_bill_and_reconstructed_portfolio(self):
        rng = np.random.default_rng(388)
        take = rng.random((20, 31)) > .3
        loss = rng.uniform(.1, .9, size=(20, 6))
        test = t.Scores(rng.normal(size=(20, 6)), loss, loss, loss)
        counts = rng.integers(9, 26, size=loss.shape)
        scores, _, n = m.paths(test, counts, take)
        values, off, option = m.bill(test, counts, take, scores)
        self.assertEqual(t.RESTARTS[off].sum(), 0)
        self.assertEqual(t.RESTARTS[option].sum(), n)
        self.assertEqual(t.READS[option].sum()-t.READS[off].sum(), n)
        records = {"linked": (values, off, option), "window": (values+.25, off, option)}
        data = m.decomposition(records, 12)["alternatives"]["window"]
        self.assertTrue(data["lower_loss_at_all_prices"])
        self.assertAlmostEqual(data["structure"]["mean"], .25)
        self.assertAlmostEqual(data["calendar"]["mean"],
                               (scores["off"]-scores["optional"]).mean())
        scores["off"][0] += 1.e-5
        with self.assertRaises(ArithmeticError):
            m.bill(test, counts, take, scores)

    def test_crossing_with_more_reads_or_lower_gross(self):
        all_paid = np.array([31, 31])
        read_one = np.array([0, 0])
        v = np.tile(-t.COST-m.SCREEN, (2, 1))
        records = {"linked": (v, read_one, read_one),
                   "more": (v+1., all_paid, all_paid),
                   "worse": (v-1., read_one, read_one)}
        a = m.decomposition(records, 2)["alternatives"]
        self.assertFalse(a["more"]["lower_loss_at_all_prices"])
        self.assertFalse(a["worse"]["lower_loss_at_all_prices"])
