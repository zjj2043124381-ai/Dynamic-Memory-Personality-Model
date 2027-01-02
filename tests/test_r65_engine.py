import unittest

from research.round65 import engine, evaluate, source


class TestExternal(unittest.TestCase):
    def test_rejected_inputs(self):
        with self.assertRaises(ValueError):
            source.records(".","ITA")
        with self.assertRaises(ValueError):
            engine.fit({"rows":[]},"any")
        with self.assertRaises(ValueError):
            engine.subset({},"bad")
        with self.assertRaises(ValueError):
            evaluate.analyze("GEO",{},[],{},{"base":True})

    def test_prediction_prefix(self):
        data = {"items":[[0,0,0,0],[0,0,1,0]],"rows":[[i,str(i),"fit",[[0,i%2]],
                [[1,1-i%2],[0,1],[1,i%2]]] for i in range(1,30)]}
        fit = engine.fit(data)
        x = [9,"k","test",[[0,0]],[[0,1],[1,0],[0,1]]]
        y = [4,"z","test",[[0,0]],[[0,1],[1,1]]]
        for k in engine.ARMS:
            fn=engine.scorer(data["items"],engine.subset(fit,k),k)
            self.assertEqual(list(fn(x))[:2],list(fn(y)))
        with self.assertRaises(ValueError):
            list(evaluate.paths(data,fit))

    def test_no_imputation(self):
        roster = [[10,"a",1,1,3.],[11,"b",1,0,1.]]
        scores = {k:[.1] for k in engine.ARMS}
        z = evaluate._design(roster,[[10,"a"]],scores)
        self.assertEqual(z["base"]["full_roster_harm_bounds"],[0.,.25])
        with self.assertRaises(ValueError):
            evaluate._design(roster,[[11,"a"]],scores)
        self.assertEqual(evaluate._group(scores,[]),{"n":0})

    def test_fitting_barrier(self):
        for a in engine.ARMS:
            with self.assertRaises(ValueError):
                engine.fit(dict(items=[[0]*4],rows=[[1,"a","test",[],[[0,0]]]]),a)
