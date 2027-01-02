import unittest

from research.round64 import engine as e, evaluate, source


def tables():
    return dict(first={"1":[100,55.,10.]}, returns={"1":[100,50.,20.]})


def trial(ps, ys, **options):
    r = [5,"a","test",[],list(enumerate(ys))]
    return list(e.act(r,tables(),iter(ps),**options))


class TestReturn(unittest.TestCase):
    def test_no_twice(self):
        trace = trial([.5]*8,[1]*8)
        self.assertEqual([t.why for t in trace[:3]],["first","off","repair"])
        self.assertEqual(sum(t.fee>0 for t in trace),2)
        self.assertTrue(all(t.forecast==t.p for t in trace[3:]))

    def test_skip_and_reconsider(self):
        a = trial([.45,.5,.4,.5,.6],[1]*5)
        self.assertEqual(a[2].why,"not_repayable")
        self.assertEqual(a[4].why,"repair")
        b = trial([.45,.5,.4,.5,.6],[1]*5,screen=False)
        self.assertEqual(b[2].why,"repair")
        self.assertEqual(b[4].why,"off")

    def test_stop(self):
        for options,y in ((dict(stop=True),1),({},0)):
            a = trial([.5]*9,[y]*9,**options)
            self.assertEqual(sum(t.fee>0 for t in a),1)

    def test_causal_event(self):
        a = trial([.5]*7,[1]*7)
        b = trial([.5]*3,[1,1,0])
        self.assertEqual(a[:3],b)
        self.assertAlmostEqual(a[0].forecast,.4997)
        self.assertAlmostEqual(a[2].forecast,.49955)

    def test_positive_side(self):
        table = {"returns":{"1":[100,50.,99.]}}
        self.assertEqual(e.gate(table,.5,.0001)[0],"repair")
        self.assertEqual(e.gate(table,.5,.0001)[1].sign,1)
        self.assertNotEqual(e.gate(table,.5,.0006)[0],"repair")
        self.assertNotEqual(e.gate(table,.5,0.)[0],"repair")

    def test_reject_unsupported_and_no_test_fit(self):
        self.assertEqual(e.gate({"returns":{}},.5,.00002)[0],"value")
        with self.assertRaises(ValueError):
            e.fit({"rows":[[1,"k","test",[],[[0,1]]]],"items":[[0]*4]})
        with self.assertRaises(ValueError):
            source.extract(".","ITA")

    def test_survey_link(self):
        roster = [[3,"a",1,0,1.],[4,"b",1,1,1.]]
        paid = dict(adaptive=.2,base=.1,first_stop=.2,logit=.3)
        result = evaluate._design(roster,[[3,"a"]],[paid])
        self.assertEqual(result["adaptive-base"]["full_roster_harm_bounds"],[.5,1.])
        self.assertEqual(result["adaptive-first_stop"]["full_roster_harm_bounds"],[0.,.5])
        with self.assertRaises(ValueError):
            evaluate._design(roster+roster,[[3,"a"]],[paid])
        with self.assertRaises(ValueError):
            evaluate._design(roster,[[4,"a"]],[paid])
