import json
from itertools import product
from statistics import fmean
import unittest

from dmpm import forward_memory as m
from research.round57 import cost, source


class Forward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads((cost.HERE/"lock.json").read_bytes())["models"]["1"]

    def test_renewal(self):
        s = m.State(.5)
        for value in (1,1,0):
            s.update(9,value)
        self.assertEqual((s.total,len(s.latest)),(0,1))
        self.assertAlmostEqual(s.source(9),.32)
        self.assertEqual(s.window(),.5)

    def test_costs_and_prefix(self):
        for bits in product((0,1),repeat=8):
            events = [(2*i+1,i,y) for i,y in enumerate(bits)]
            for policy in ("forward","immediate","always_up"):
                gap = 0.
                for i,x in enumerate(m.run(events,self.model,policy,True)):
                    upper = max((x.p-y)**2-(x.w-y)**2+x.fee for y in (0,1))
                    self.assertAlmostEqual(x.reserve,gap+upper)
                    self.assertLessEqual(x.reserve,.008+1e-14)
                    gap += x.raw+x.fee-(x.w-x.y)**2
                    self.assertAlmostEqual(gap,x.balance)
                    if i<2:
                        self.assertEqual((x.w,x.fee),(x.p,0.))

    def test_duplicate_group_does_not_unlock(self):
        seq = [[i,4,i%2] for i in range(10)]
        events = list(m.run(seq,self.model,"forward",True))
        self.assertTrue(all(x.p==x.w and x.fee==0 for x in events))
        self.assertEqual(events[-1].reason,"evidence")

    def test_future_fees_and_terminal_slot(self):
        rows = [(.5,1),(.5,0),(.5,0),(.5,1)]
        self.assertAlmostEqual(m.shadow(rows,0,1)[1],.003959-.004041*2)
        self.assertAlmostEqual(m.shadow(rows,3,1)[1],.003959)
        self.assertEqual(m.shadow(rows,0,1),m.shadow(rows[:3],0,1))

    def test_no_label_or_length_lookahead(self):
        seq = [[i,i%5,i%2] for i in range(17)]
        for arm in m.ARMS+m.CONTROLS:
            for end in range(2,12):
                partial = [r.copy() for r in seq[:end]]
                partial[-1][2] ^= 1
                left = list(m.run(seq,self.model,arm,True))[end-2]
                right = list(m.run(partial,self.model,arm,True))[-1]
                for field in ("fee","p","reason","moment","action","reserve"):
                    self.assertEqual(getattr(left,field),getattr(right,field))

    def test_cheap_paths(self):
        seq = [(j,j%2,int(j%3==1)) for j in range(24)]
        for arm in m.ARMS:
            raw = fmean(x.raw for x in m.run(seq,self.model,arm,True))
            self.assertEqual(m.losses([[0,seq]],m.subset(self.model,arm),arm),[raw])

    def test_equal_time_no_label_selection(self):
        def row(q,t,y):
            return dict(uid="3",timestamps=t,questions=q,concepts="7_6,4,9,6",responses=y)
        a = row("3,1,4,9","2,2,1,3","1,0,0,1")
        b = row("3,1,4,9","2,2,1,3","0,0,1,1")
        self.assertEqual(source.packet_rows([a],1),source.packet_rows([b],1))
        self.assertEqual(source.packet_rows([a],1)[0],[(3,[[1,4,0],[9,6,1]])])

    def test_calibration_reverses(self):
        s = m.State(.5)
        for k in range(3):
            s.update(k,1)
        pairs = [[.002,.1,.001],[0.,1.,.001]]
        args = (s,4,.5,.6,3,0,{"table":{"dir1":pairs}})
        self.assertEqual(m.gate(*args,"forward")[:3],(0,m.PROBE,"future"))
        self.assertEqual(m.gate(*args,"immediate")[0],1)
        self.assertEqual(m.gate(s,4,.5,.6,3,.007,{},"forward")[:3],(0,0.,"budget"))
