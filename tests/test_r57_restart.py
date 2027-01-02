from itertools import product
from unittest import TestCase

from dmpm import forward_memory as m
from research.round57 import restart as r


def model():
    hi = [[.01,0.,0.]]*2
    return dict(mu=.75,table={"dir1":hi,"dir-1":hi})


def events(labels):
    return [(i,i,y) for i,y in enumerate(labels)]


class RestartTests(TestCase):
    def test_off_is_frozen_and_every_prefix_reserved(self):
        for labels in product((0,1),repeat=8):
            ex = events(labels)
            frozen = list(m.run(ex,model(),"forward",True))
            off = list(r.replay(ex,model(),False))
            self.assertEqual([(x.p,x.balance,x.fee) for x in frozen],
                             [(x.p,x.balance,x.fee) for x in off])
            path = list(r.replay(ex,model()))
            self.assertLessEqual(sum(t.first_refusal for t in path),1)
            balance = 0.
            for y,x in zip(labels[1:],path,strict=True):
                for z in (0,1):
                    self.assertLessEqual(balance+(x.p-z)**2-(x.w-z)**2+x.fee,m.LIMIT+m.EPS)
                balance += x.raw+x.fee-(x.w-y)**2
                self.assertAlmostEqual(balance,x.balance)

    def test_half_moves_only_at_first_refusal(self):
        path = list(r.replay(events([0,0,0,0,0,1,0,1,0,0,1,0,1,0,0]),model()))
        first = next(t for t in path if t.first_refusal)
        self.assertAlmostEqual(first.p-first.w,r.HALF)
        self.assertAlmostEqual(first.fee,m.PROBE+m.MOVE)
        self.assertEqual(sum(0 < abs(t.p-t.w) < .003 for t in path),1)

    def test_restart_does_not_use_current_or_future_labels(self):
        seq = events([0]*14)
        base = list(r.replay(seq,model()))
        for i in range(1,len(seq)):
            changed = events([0]*i+[1]*(len(seq)-i))
            other = list(r.replay(changed,model()))
            self.assertEqual([(x.p,x.fee,x.reserve) for x in base[:i]],
                             [(x.p,x.fee,x.reserve) for x in other[:i]])

    def test_paired_accounting(self):
        data = [(0,events([0,0,0,0,0,1,0,1,0,0,1,0,1,0,0])),(1,events([1,1]))]
        report = r.report(data,model())
        for name in ("all","short"):
            panel = report[name]
            self.assertAlmostEqual(panel["net_delta"]["mean"],panel["raw_delta"]+panel["fee_delta"])
            self.assertAlmostEqual(panel["net_delta"]["mean"],panel["first_delta"]+panel["later_delta"])
            self.assertLessEqual(panel["pre_label"]["maximum"],m.LIMIT+m.EPS)
        self.assertEqual(report["all"]["half_moved"],1)
        self.assertEqual(report["short"]["half_moved"],0)

    def test_half_also_blocked(self):
        path = list(r.replay(events([0]*15),model()))
        first = next(t for t in path if t.first_refusal)
        self.assertEqual((first.fee,first.move),(0.,0))

    def test_expensive_probe_never_trumps_budget(self):
        self.assertAlmostEqual(r.worst(.5,.502,m.PROBE+m.MOVE),.002034)
        self.assertGreater(.006+r.worst(.5,.502,m.PROBE+m.MOVE),m.LIMIT)
        with self.assertRaises(ValueError):
            r.report([],model())
