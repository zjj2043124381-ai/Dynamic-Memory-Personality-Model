"""Independent finite-horizon, timing, coverage and cost checks for R74."""
from functools import lru_cache
from math import inf, nan
from unittest.mock import patch
import unittest

from research.round74 import option as m


def _visible():
    return m.t.Public(tuple(enumerate((1, 1, 1, -1, -1))), True, False, ())


def _toy(accept=True):
    offers = {key: m.Offer(125., .5, accept)
              for hist in (False, True) for key in m._cells([_visible()], hist)}
    tables = {(h, v, b): m.prices([m._offer(offers, key, v) for key in offers], b)
              for h in (False, True) for b in (False, True) for v in (False, True)}
    return offers, tables, {}


class OptionalCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.fit(16)
        cls.wire, cls.secret = m.t.fixture(74004, 1)

    def test_independent_small_tree(self):
        offers = [m.Offer(110., .25, True), m.Offer(-2., .5, False), m.Offer(25., 1., True)]
        @lru_cache(None)
        def solve(n, k, limit):
            if min(n, k, limit) == 0:
                return 0.
            costs = []
            for val, rate, _ in offers:
                payoff = val-10
                buy = payoff+(1-rate)*solve(n-1, k-1, limit)+rate*solve(n-1, k-1, limit-1)
                costs.append(max(solve(n-1, k, limit), buy))
            return sum(costs)/len(costs)
        value = m.prices(offers, True)
        for n in range(6):
            for k in range(4):
                for b in range(3):
                    self.assertAlmostEqual(value[n, k, b], solve(n, k, b))

    def test_actual_opportunity_price(self):
        good, fair = m.Offer(250., .5, True), m.Offer(30., .25, True)
        value = m.prices([good, fair], True)
        self.assertFalse(m._purchase(value, fair, 2, 1, 1, True))
        self.assertTrue(m._purchase(value, fair, 1, 1, 1, True))
        self.assertTrue(m._purchase(value, fair, 2, 1, 1, True, True))
        self.assertFalse(m._purchase(value, fair, 2, 2, 1, True))
        self.assertTrue(m._purchase(value, fair, 2, 2, 2, True))
        self.assertFalse(m._purchase(value, m.Offer(10., .1, True), 1, 1, 1, True))

    def test_only_logged_training(self):
        build = m.t.fixture
        def limited(seed, i):
            wire, latent = build(seed, i)
            self.assertIn(seed, (74001, 74002, 74003))
            log = m.Random(f"option|{seed}|{i}").sample(range(24), 6)
            return wire, [v if j in log else None for j, v in enumerate(latent)]
        with patch.object(m.t, "fixture", limited):
            self.assertEqual(m.fit(16), self.model)

    def test_causal_access_and_rejection(self):
        visible = _visible()
        model = _toy(False)
        for policy in m.ONLINE:
            reads, arrived = [], []
            def events():
                for j in range(24):
                    arrived.append(j)
                    yield visible
            def query(j):
                self.assertEqual(j, arrived[-1])
                reads.append(j)
                return -1, 0
            trace = m.execute(events(), query, model, policy)
            self.assertEqual(trace.bought, tuple(reads))
            self.assertEqual(len(set(reads)), len(reads))
            if policy in ("primary", "greedy", "no_limit", "no_history"):
                self.assertEqual(trace.bought, ())
            if policy in m.PAIRED:
                self.assertEqual(len(reads), 6)
                self.assertEqual(len(trace.adopted), {"open": 6, "veto": 0, "limit": 2, "both": 0}[policy])

    def test_delay_and_nonrefundable_limit(self):
        model = _toy()
        wire = [_visible()]*24
        trace = m.execute(wire, lambda j: (-1, 1), model, "primary")
        self.assertEqual(len(trace.bought), 6)
        self.assertFalse(trace.adopted)
        immediate = m.execute(wire, lambda j: (-1, 0), model, "primary")
        self.assertEqual(len(immediate.bought), 2)
        self.assertEqual(immediate.adopted, immediate.bought)
        same = m.execute(wire, lambda j: (1, 0), model, "primary")
        self.assertEqual(len(same.bought), 6)
        self.assertFalse(same.adopted)
        self.assertEqual(m.WORST, 1310)

    def test_label_blind(self):
        traces, gains = m._evaluate(self.wire, self.secret, self.model)
        inverted = [z._replace(label=-z.label, expected=nan) for z in self.secret]
        other, flipped = m._evaluate(self.wire, inverted, self.model)
        self.assertEqual(gains, [-g for g in flipped])
        for arm in m.ONLINE:
            self.assertEqual(traces[arm], other[arm])

    def test_history_off(self):
        changed = [x._replace(released_errors=(1, 1)) for x in self.wire]
        for arm in ("no_history", "open_no_history"):
            read = lambda j: (self.secret[j].signal, self.secret[j].latency)
            self.assertEqual(m.execute(self.wire, read, self.model, arm),
                             m.execute(changed, read, self.model, arm))

    def test_independent_replay_and_oracle(self):
        for i in range(24):
            wire, latent = m.t.fixture(74005, i)
            traces, gains = m._evaluate(wire, latent, self.model)
            self.assertEqual(gains, [m.t._gain(x, z) for x, z in zip(wire, latent)])
            def loss(trace):
                return 10*len(trace.bought)-sum(gains[j] for j in trace.adopted)
            self.assertEqual(len({traces[name].bought for name in m.PAIRED}), 1)
            self.assertEqual(len(traces["primary"].bought), len(traces["ideal_at_count"].bought))
            self.assertLessEqual(loss(traces["ideal"]), min(map(loss, traces.values())))
            self.assertLessEqual(loss(traces["ideal_limited"]), loss(traces["ideal_at_count"]))
            self.assertLessEqual(loss(traces["ideal_at_count"]), loss(traces["primary"]))
            for arm in ("primary", "no_history", "greedy", "both", "limit"):
                self.assertLessEqual(loss(traces[arm]), 1310)

    def test_exact_accounts(self):
        panel = m.report([74006], people=12)["panels"]["mixed"]
        nums = panel["counts"]
        for arm, c in nums.items():
            self.assertEqual(c["fee_micro"], 10*c["checks"])
            self.assertEqual(c["flips"], c["fixed"]+c["spoiled"])
            self.assertEqual(c["fee_only"]+c["gross_harmed"], panel["vs_no_check"][arm]["harmed"])
            total = c["fee_micro"]-(c["fixed"]-c["spoiled"])*625
            self.assertAlmostEqual(panel["vs_no_check"][arm]["mean"], total/(24*12))
        self.assertEqual(len({nums[a]["fee_micro"] for a in m.PAIRED}), 1)
        self.assertAlmostEqual(panel["primary_same_path_pay_six"]["mean"]-
                               panel["primary_same_path_free"]["mean"], 2.5)
        self.assertAlmostEqual(m._risk([3, 1]+[0]*23)["tail5"], 2.6)

    def test_invalid_inputs(self):
        for bad in ((74001,), (74003,), (74004, 74004), (True,), ()):
            with self.assertRaises(ValueError):
                m.report(bad)
        for offers in ([], [m.Offer(nan, 1., True)], [m.Offer(0, inf, False)], [m.Offer(2., 0., True)]):
            with self.assertRaises(ValueError):
                m.prices(offers, True)
        for arm in m.OFFLINE:
            with self.assertRaises(ValueError):
                m.execute(self.wire, None, self.model, arm)
        for wire in (self.wire[:-1], self.wire+self.wire[:1]):
            with self.assertRaises(ValueError):
                m.execute(wire, lambda j: (1, 0), self.model, "primary")
