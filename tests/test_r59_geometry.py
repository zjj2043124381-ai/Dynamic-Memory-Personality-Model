"""Exact synthetic R59 illustrations. Keep the full grid for the report."""
from itertools import product
import json
import unittest
from unittest.mock import patch

from research.round59 import geometry as g


class GeometryTests(unittest.TestCase):
    def test_double_anchor_threshold_and_fee(self):
        for room, expected in ((8000,False), (9929,False), (9930,True), (9931,True)):
            u,v = g.limits((490000,510000),(room-30,)*2)
            t, gap = g.optimum(u,v)
            self.assertEqual(t,g.S**2)
            self.assertEqual(gap,(9930-room)*4*g.S**3)
            self.assertEqual(g.feasible(u,v),expected)
            self.assertEqual(g.excess(500000,u,v)<=0, expected)

    def test_minimax_not_closest_and_not_either_anchor(self):
        u,v = g.limits((150000,180000),(250,50000))
        self.assertEqual(g.optimum(u,v)[0],150175*2*g.S)
        self.assertEqual(g.excess(150000,u,v),100*g.S)
        self.assertGreater(g.excess(180000,u,v),0)
        self.assertEqual(g.best((150000,150750),u,v),(-24437500,150750))

    def test_different_fees_require_separate_rooms(self):
        hold = g.limits((500000,), (0,))
        move = g.limits((500000,), (-30,))
        self.assertEqual(g.best((500000,), *hold), (0,500000))
        self.assertGreater(g.best((499250,500750), *move)[0],0)

    def test_negative_room_is_not_squared_into_a_false_pass(self):
        for anchors in ((0,), (1000000,)):
            u,v = g.limits(anchors,(-10,))
            self.assertFalse(g.feasible(u,v))
            self.assertGreater(g.optimum(u,v)[1],0)
        self.assertEqual(g.optimum(3*g.S**2,0)[0],2*g.S**2)
        self.assertEqual(g.optimum(0,3*g.S**2)[0],0)

    def test_many_anchors_exhaustive_loss(self):
        anchors, rooms = (100000,500000,800000), (20000,0,30000)
        u,v = g.limits(anchors,rooms)
        candidates = tuple(range(0,g.S+1,10000))
        def reference(q):
            return max((q-y)**2-(p-y)**2-h*g.S
                       for (p,h),y in product(zip(anchors,rooms), (0,g.S)))
        self.assertEqual(g.best(candidates,u,v),min((reference(q),q) for q in candidates))
        for q in candidates:
            self.assertEqual(g.excess(q,u,v),reference(q))

    def test_invalid_or_empty_grid(self):
        for args in (([],[]),([0],[]),([-1],[0]),([.5],[1])):
            with self.assertRaises(ValueError):
                g.limits(*args)
        with self.assertRaises(ValueError):
            g.best((),0,0)
        with self.assertRaises(ValueError):
            g.excess(g.S+1,0,0)

    def test_same_first_commitment_and_signal(self):
        d = g.choices()
        self.assertEqual(d["continuation"]["keep"],[-3107,8893])
        self.assertEqual(d["continuation"]["stop"],[2961,2961])
        self.assertEqual(d["continuation"]["p111_break_even"],"1517/3000")
        self.assertEqual(d["reentry"]["marker_break_even"],"841/1600")
        self.assertEqual(d["reentry"]["at_52"],-9)
        self.assertEqual(d["reentry"]["at_55"],39)

    def test_small_grid_and_serialization(self):
        tiny = g.grid((0,150000,180000,490000,510000,g.S),(-500,0,250,8000,9900,50000))
        self.assertEqual(tiny["cases"],1296)
        self.assertGreater(tiny["nearest_not_minimax"],0)
        self.assertEqual(tiny["exhaustive_disagreements"],0)
        with patch.object(g,"grid",return_value=tiny):
            decoded = json.loads(json.dumps(g.report(),allow_nan=False))
            self.assertEqual(decoded["release"],"BLOCKED")
            self.assertEqual(decoded["cases"]["dual"]["extra_each"],1930)
