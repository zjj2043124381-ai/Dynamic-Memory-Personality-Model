import unittest
from itertools import product
from types import SimpleNamespace

from dmpm import authority as m


def dummy():
    z = [0.]*17
    return dict(short=z, long=z, joint=z,
                table={"all": [[0., 1., .004], [.003, .1, .004]]})


def trace(ys, arm="staged", mode="prompt"):
    return list(m.run([(i, 0, y) for i, y in enumerate(ys)], dummy(), arm, mode, True))


class AuthorityTests(unittest.TestCase):
    def test_staging(self):
        for arm, n in [("early", 0), ("one", 1), ("staged", 2), ("four", 4)]:
            r = trace([0]*7, arm)
            self.assertEqual(sum(x.reason == "direct" for x in r), min(n, 1))
            # One adverse dose leaves too little budget to move again.
            self.assertEqual(r[0].sign, int(n > 0))
        self.assertEqual([x.sign for x in trace([0]*6, "uncapped")], [1,1,0,0,0])
        self.assertEqual([x.sign for x in trace([0]*6, "never_free")], [1]*5)

    def test_risk_reservation(self):
        a = m.Account()
        a.book(4, .5, .504, .00003)
        self.assertAlmostEqual(a.pending, .004046)
        with self.assertRaises(ValueError):
            a.book(5, .5, .504, .00003)
        a.settle(4, 1)
        self.assertAlmostEqual(a.balance, -.003954)
        self.assertTrue(a.allows(.008))
        with self.assertRaises(KeyError):
            a.settle(4, 0)

    def test_veto_timing(self):
        h = SimpleNamespace(n=1, fast=[0.,-1.], slow=[0.,-1.])
        args = (h, m.Account(), dummy()["table"]["all"], .5, .5, .5)
        self.assertEqual(m.choose("staged", *args)[0], 1)
        h.n = 2
        self.assertEqual(m.choose("staged", *args)[1], "veto")
        self.assertEqual(m.choose("staged", *args[:-3], .2,.8,.5)[1], "unsafe")

    def test_exhaustive_prefix(self):
        for mode in m.MODES:
            for ys in product((0,1), repeat=7):
                excess = 0.
                for x in trace(ys, mode=mode):
                    excess += x.raw+x.fee-(x.center-x.label)**2
                    self.assertLessEqual(excess, .008+1e-14)
                    self.assertLessEqual(x.committed, .008+1e-14)

    def test_clock_no_lookahead(self):
        self.assertEqual(m.clock(0,"combined"), (3,3))
        self.assertEqual(m.clock(1,"combined"), (1,3))
        for arm in m.ARMS:
            for mode in m.MODES:
                for i in range(7):
                    ys = [1]*7
                    ys[i] = 0
                    a, b = trace(ys, arm, mode), trace([1]*7, arm, mode)
                    for j,(left,right) in enumerate(zip(a,b), 1):
                        if j <= m.clock(i,mode)[0]:
                            self.assertEqual(left[1:3], right[1:3])

    def test_batched_q(self):
        q = m.FullQ()
        q.ready.extend([(i, [.5,.6,.4,.2,.8], 1) for i in (0,1)])
        q.predict(2, [.5]*5)
        self.assertAlmostEqual(q.q[0][1], .0225)
        self.assertEqual(q.q[0], q.q[1])
        self.assertEqual(q.ready, [])

    def test_unknown_arm(self):
        with self.assertRaises(ValueError):
            m.subset(dummy(), "oracle")
