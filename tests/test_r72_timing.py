"""R72 timing. All fixtures are synthetic, mixed development only."""
from itertools import combinations, product
from math import comb
from random import Random
from statistics import fmean
import unittest
from unittest.mock import patch

from research.round72 import timing as m


def _reports(bits, **extra):
    return m.Public(tuple(enumerate(bits)), True, False, extra.get("errors", ()))


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.fit(16)
        cls.sample = m.fixture(72004, 1)

    def test_root_deduplication(self):
        item = m.Public(((0, -1), (0, -1), (0, -1), (1, 1), (2, 1)), False, True, ())
        self.assertEqual(m._summary(item), (1, 3))
        self.assertEqual(sum(x for _, x in item.votes), -1)
        for bad in [item.votes[:4], item.votes[:2]+((0, 1),)+item.votes[3:],
                    item.votes[:4]+((3, 0),), item.votes[:4]+((True, 1),)]:
            with self.assertRaises(ValueError):
                m._summary(item._replace(votes=bad))

    def test_gain_agrees_with_brier(self):
        for bits in product((-1, 1), repeat=5):
            v = _reports(bits)
            for label, check, delay in product((-1, 1), (-1, 1), (0, 1)):
                signal = m.Private(check, delay, label, 0.)
                def loss(margin):
                    p = .5+(1 if margin > 0 else -1)/3200
                    return (p-(label == 1))**2
                diff = loss(sum(bits))-loss(sum(bits)+2*check*(not delay))
                self.assertAlmostEqual(m._gain(v, signal), 1e6*diff, places=8)

    def test_conditional_state_value(self):
        # +,+,- of 3 independent votes at 3/4 implies P(true=+)=3/4.
        # The paid check with q=7/8 replaces this decision when timely.
        trio = [(1, .75), (1, .75), (-1, .75)]
        self.assertAlmostEqual(m._expected(1, trio, .875, .5), 625*.8*.5/8)
        self.assertAlmostEqual(m._expected(-1, [(-b, p) for b, p in trio], .5, 1), -125.)
        self.assertEqual(m._expected(-3, trio, .875, 1), 0.)

    def test_feedback_arrival(self):
        v = _reports((1, 1, 1, -1, -1))
        events = [v, v._replace(released_errors=(1,)), v._replace(released_errors=(1, 0)),
                  v._replace(released_errors=(0, 0)), v]
        self.assertEqual([x[-1] for x in m.features(events)], [False, False, True, False, False])

    def test_no_lookahead(self):
        wire, _ = self.sample
        def blocked():
            yield from wire[:9]
            self.fail("read past available prefix")
        for arm in m.ONLINE:
            complete = list(m.decide(wire, self.model, arm, Random(1)))
            live = m.decide(blocked(), self.model, arm, Random(1))
            self.assertEqual([next(live) for _ in range(9)], complete[:9])
        for offline in m.OFFLINE:
            with self.assertRaises(ValueError):
                list(m.decide(wire, self.model, offline, Random(1)))
        for wrong in [[], wire[:-1], wire+wire[:1]]:
            with self.assertRaises(ValueError):
                list(m.decide(wrong, self.model, "history", Random(1)))

    def test_logged_training(self):
        generate = m.fixture
        def censored(seed, i):
            wire, secret = generate(seed, i)
            paid = set(Random(f"log|{seed}|{i}").sample(range(24), 6))
            return wire, [v if j in paid else None for j, v in enumerate(secret)]
        with patch.object(m, "fixture", censored):
            self.assertEqual(m.fit(16), self.model)
        self.assertEqual(self.model["logged"], 3*16*6)

    def test_bellman_small_tree(self):
        # With two remaining slots and one purchase left, rejection is
        # worth exactly the expected score of the last slot.
        table = m._thresholds([-10., -10., 5., 35.])
        self.assertEqual(table[2, 1], 5.)
        self.assertEqual(table[3, 1], 12.5)
        self.assertNotIn((2, 2), table)

    def test_person_matched_quotas_and_hindsight(self):
        for i in range(16):
            wire, hidden = m.fixture(72004, i)
            chosen, gains, eligible = m.assignments(wire, hidden, self.model, 72004, i)
            self.assertEqual(set(chosen), set(m.ONLINE+m.OFFLINE))
            def count(arm):
                return sum(chosen[arm][j] for j in eligible)
            self.assertEqual(count("history"), count("same_support"))
            self.assertEqual(count("uniform_possible"), min(6, len(eligible)))
            self.assertEqual([j for j, b in enumerate(chosen["interval"]) if b], list(range(1, 24, 4)))
            opt = sum(sorted(gains)[-6:])
            for arm, mask in chosen.items():
                self.assertEqual(sum(mask), 6)
                got = sum(g for b, g in zip(mask, gains) if b)
                self.assertLessEqual(got, opt)
                if arm == "hindsight":
                    self.assertEqual(got, opt)

    def test_forced_fill_and_delay_failure(self):
        decisive = _reports((1,)*5)
        weak = _reports((1, 1, 1, -1, -1))
        # Flippable only at the start. A perfect but late query wastes
        # the fee. The online gate still has to spend its final quota.
        wire = [weak]+[decisive]*23
        hidden = [m.Private(-1, 1, -1, 0.)]*24
        choices, gains, possible = m.assignments(wire, hidden, self.model, 72004, 0)
        self.assertEqual(possible, [0])
        self.assertEqual(gains, [0]*24)
        self.assertEqual(sum(choices["possible"]), 6)
        self.assertTrue(all(choices["possible"][-5:]))
        arm = choices["history"]
        self.assertEqual((m.K*m.FEE-sum(g for g, b in zip(gains, arm) if b))/24, 2.5)
        self.assertEqual(m.decompose(arm, gains, [])["total"], 0.)

    def test_exact_conditional_uniform(self):
        used = [i in (0, 2, 4, 7, 13, 18) for i in range(24)]
        eligible = list(range(6))
        gains = [625, -625, 625, 0, 625, -625]+[0]*18
        observed = m.decompose(used, gains, eligible)
        # Independently integrate over all C(6, 3) eligible subsets.
        # Each admits the same number C(18, 3) of null completions.
        best = sum(g for g, flag in zip(gains, used) if flag)
        matched = fmean(sum(gains[j] for j in s) for s in combinations(eligible, 3))
        uniform = sum(gains)*comb(23, 5)/comb(24, 6)
        self.assertEqual(observed["recipient"], 0.)
        self.assertAlmostEqual(observed["within_support"], (best-matched)/24)
        self.assertAlmostEqual(observed["flip_opportunity"], (matched-uniform)/24)
        self.assertAlmostEqual(observed["total"], (best-uniform)/24)
        for bad in [eligible[:4], eligible+[0], eligible+[24]]:
            with self.assertRaises(ValueError):
                m.decompose(used, gains, bad)

    def test_fractional_tail_and_determinism(self):
        counts = m._risk([4, 1, -8]+[0]*22)
        self.assertAlmostEqual(counts["tail5"], (4+.25)/1.25)
        self.assertEqual((counts["harmed"], counts["helped"]), (2, 1))
        a = m.report([72005], people=4)
        self.assertEqual(a, m.report([72005], people=4))
        self.assertLess(a["per_person"]["worst_cumulative_vs_half"], .008)
        self.assertFalse(a["strict_process_cost"])
        self.assertEqual((a["status"], a["release"]), ("PARTIAL", "BLOCKED"))

    def test_split_guard(self):
        for seeds in [[], (72004, 72004), (72004, 72002), (-1,), (True,)]:
            with self.assertRaises(ValueError):
                m.report(seeds)
        for invalid in [(), ("?",), ("mixed", "mixed")]:
            with self.assertRaises(ValueError):
                m.report(scenarios=invalid)
        for n in [0, True, 1.5]:
            with self.assertRaises(ValueError):
                m.fit(n)
