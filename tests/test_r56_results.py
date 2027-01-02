"""Offline checks for the registration, released summaries and counterexamples."""
import json
from itertools import product
from statistics import fmean
import unittest

from dmpm import authority as m
from research.round56 import attribution as a, cost, evaluate, source


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock = json.loads((cost.HERE/"lock.json").read_bytes())
        cls.model = cls.lock["models"]["1"]
        cls.budget = json.loads((cost.HERE/"budget.json").read_bytes())
        cls.results = json.loads((cost.HERE/"results.json").read_bytes())

    def test_scope(self):
        self.assertEqual((self.results["status"],self.results["release"]), ("PARTIAL","BLOCKED"))
        for name in ("all","long"):
            for record in self.results[name]["comparisons"].values():
                self.assertFalse(record["joint_pass"])
        self.assertEqual(self.budget["test"]["source"], source.INPUT)
        self.assertEqual(self.budget["dev"],self.lock["development"])
        self.assertEqual(self.budget["lock"],cost.REG)

    def test_three_clocks(self):
        self.assertEqual([m.clock(i,"combined") for i in range(4)],[(3,3),(1,3),(3,3),(3,4)])
        for mode in m.MODES:
            diag = self.results["clocks"][mode]["account"]
            self.assertEqual(diag["people_above_limit"], 0)
            self.assertEqual(diag["action_violations"], 0)
            self.assertLessEqual(diag["max_prefix"], m.LIMIT+m.EPS)
        self.assertEqual(self.results["clocks"]["write"]["account"]["unpaid_at_end"], 0)
        self.assertGreater(self.results["clocks"]["write"]["account"]["unwritten_at_end"], 0)

    def test_reconstruction(self):
        for mode in m.MODES:
            for ys in product((0,1),repeat=5):
                events = [[i,0,y] for i,y in enumerate(ys)]
                xs = list(m.run(events,self.model,"staged",mode,True))
                evaluate.risk_trace(xs,mode)
                if xs[0].fee:
                    xs[0] = xs[0]._replace(pending=1000)
                    with self.assertRaises(ValueError):
                        evaluate.risk_trace(xs,mode)

    def test_deadline_example(self):
        pairs = list(product((0,1),repeat=2))
        def delta(y):
            return (.504-y)**2-(.5-y)**2+m.FEE+m.PROBE
        both = [delta(x)+delta(y) for x,y in pairs]
        guarded = [delta(x)+m.PROBE for x,y in pairs]
        self.assertEqual(sum(g > m.LIMIT for g in both),1)
        self.assertLess(max(guarded),m.LIMIT)
        self.assertAlmostEqual(fmean(both),.000092)
        self.assertAlmostEqual(fmean(guarded),.000051)
        self.assertEqual(sum(g > h for g,h in zip(guarded,both)),2)

    def test_optimistic_bound(self):
        for y,c in product((0,1),(0.,.001,.2,.5,.99,1.)):
            self.assertAlmostEqual(a.oracle(c,y),min((max(0.,min(1.,c+d))-y)**2
                                                       for d in (-m.STEP,0,m.STEP)))

    def test_totals(self):
        for name in ("all","long"):
            panel = self.results[name]
            diag = panel["diagnostics"]
            self.assertEqual(diag["forecasts"],sum(diag["reasons"].values()))
            self.assertEqual(sum(v["actions"] for v in diag["direction"].values()),
                             diag["reasons"]["confirmed"]+diag["reasons"]["direct"])
            for arm, comp in panel["comparisons"].items():
                means = [panel["arms"][k]["charged"]["mean"] for k in ("staged",arm)]
                self.assertAlmostEqual(means[0]-means[1],comp["bounds"]["mean"]["estimate"])

    def test_support(self):
        a,b = self.results["all"], self.results["long"]
        self.assertEqual((a["schools"],a["people"],a["diagnostics"]["forecasts"]),(21,170,1914))
        self.assertEqual((b["schools"],b["people"],b["diagnostics"]["forecasts"]),(8,78,966))

    def test_time_order(self):
        for ys in product((0,1), repeat=4):
            events = [[i,0,y] for i,y in enumerate(ys)]
            for arm in m.ARMS[1:]:
                r55 = list(m.vm.run(events,self.model,arm))
                self.assertEqual(list(m.run(events,self.model,arm)), r55)
