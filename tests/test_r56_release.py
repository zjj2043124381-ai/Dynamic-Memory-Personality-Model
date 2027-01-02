import json
import unittest

from research.round56 import verify, entry, cost
from dmpm import authority as m


class Release(unittest.TestCase):
    def test_lock(self):
        verify.sources()

    def test_same_until_first_dose(self):
        model = json.loads((cost.HERE/"lock.json").read_bytes())["models"]["1"]
        e = [(i,0,y) for i,y in enumerate([1,0,0,1,0])]
        a,w = (list(m.run(e,model,arm,trace=True)) for arm in ("staged","window"))
        for z in (0.,.5,1.):
            x = entry.branch(a,w,z)
            self.assertEqual(x[1],entry.branch(a[:1],w[:1],z)[1])
            self.assertLessEqual(x[1],x[2])
            self.assertAlmostEqual(4*x[0]-entry.branch(a[:1],w[:1],z)[0],
                                   sum(t.raw+t.fee for t in a[1:]))
        with self.assertRaises(ValueError):
            entry.branch(a,w,1.2)

    def test_three_ties(self):
        # A late, B early, C held until the write at step 5.
        items = [(1,4,4,1), (2,2,2,-1), (3,4,5,1)]
        def calculate(events, t):
            v = 0.
            for _,_,write,x in events:
                if write < t:
                    v = .5*(v+x)
            return v
        arrival = sorted(items,key=lambda v:(v[2],v[0]))
        self.assertEqual([calculate(arrival,t) for t in (4,5,6)],[-.5,.25,.625])
        self.assertEqual(calculate(items,6),.375)

    def test_safety_vs_accuracy(self):
        x = json.loads((cost.HERE/"analysis.json").read_bytes())
        self.assertEqual(x["release"], "BLOCKED")
        t = x["timing"]["prompt"]["strata"]["all"]["per_person"]
        u = x["entry"]
        self.assertGreater(t["optimistic_minus_window"],0)
        self.assertAlmostEqual(t["first_minus_window"],u["first_original_weights"])
        self.assertLess(u["first_equal_people"],0)
        self.assertEqual(u["routes"]["0.0"]["any_unsafe"],0)
        self.assertGreater(u["routes"]["1.0"]["first_unsafe"],0)
        self.assertAlmostEqual(t["first_minus_window"]+t["next_seven_minus_window"]+
                               t["suffix_minus_window"],u["routes"]["0.0"]["vs_window"]["complete_delta"])
