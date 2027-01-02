from unittest import TestCase

from research.round62.reach import bounds, oracle


class Reachability(TestCase):
    def test_bounds(self):
        lo,hi = bounds(.5,1,.0005,.001)
        self.assertLess(.00045,lo)
        self.assertLess(lo,hi)
        self.assertAlmostEqual((.5+lo-1)**2-.25+.00003,-.0005,14)
        self.assertAlmostEqual((.5+hi)**2-.25+.00003,.001,14)

    def test_both_infeasible(self):
        self.assertIsNone(bounds(.5,-1,.001,.0005))
        self.assertIsNone(bounds(.999,1,.0001,.0005))
        self.assertIsNone(bounds(.5,1,.0001,.00001))

    def test_mirror(self):
        self.assertEqual(bounds(.25,1,.0002,.001),bounds(.75,-1,.0002,.001))
        with self.assertRaises(ValueError):
            bounds(.5,0,.001,.001)

    def test_all_slots_charged(self):
        cases = [[(.2,.4),(None,.6)],[(None,.5),(.3,.4)]]
        self.assertEqual(oracle(cases,.2),0)
        self.assertEqual(oracle(cases,.21),1)
        self.assertEqual(oracle(cases,.5),2)
        self.assertEqual(oracle(cases,.89),1)
        self.assertEqual(oracle(cases,1.2),-1)
