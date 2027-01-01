"""R52 exploratory mixtures. Synthetic forecasts and public ledgers only."""
import json
from math import fsum
from pathlib import Path
from statistics import fmean, median
from unittest import TestCase, skipIf
from unittest.mock import patch

try:
    from research.round52 import fusion as f
except ModuleNotFoundError as err:
    if err.name not in ('numpy', 'psutil'):
        raise
    f = None


ROOT = Path(__file__).resolve().parents[1]/'research/round52'
ARMS = ('support','half','guard','match_guard','peer','ridge','decay7','course_personal','robust')


def x(a,b,c):
    return [a]+[0]*6+[b]+[0]*6+[c]+[0]*6


@skipIf(f is None, 'optional numerical or metering dependencies unavailable')
class Mixture(TestCase):
    def test_leave_self_out_by_queried_row_and_reset_between_courses(self):
        xs = [x(1,0,0), x(1,0,1), x(0,1,1), x(0,0,1), x(1,1,0)]
        with patch.object(f.m,'forecast',side_effect=lambda rows,m,k:[.7]*len(rows)):
            for course in (xs, xs[:1], xs[::-1]):
                pairs = list(f.pool(course,{}))
                for j,(_,p,n) in enumerate(pairs):
                    pool = [v[14] for i,v in enumerate(course) if i!=j
                            and any(v[:14]) and v[7]==course[j][14]]
                    self.assertEqual(n,len(pool))
                    self.assertAlmostEqual(p,(1+sum(pool))/(n+2))
            self.assertEqual(list(f.pool(xs[:1],{})),[(.7,.5,0)])
            self.assertEqual(f.predict(xs[:1],{},'support'),[.7])
            self.assertEqual(f.predict(xs[:1],{},'half'),[.6])
            self.assertEqual(f.predict(xs,{},'peer'),[p for _,p,_ in f.pool(xs,{})])

    def test_exact_support_weight_and_strict_radius_cutoff(self):
        # At n=120 the historical weight is .25. A gap of .10 gives
        # precisely the .025 margin, which cannot justify a paid change.
        pairs = [(.55,.45,120),(.56,.44,120),(.65,.35,40),(.51,.49,0)]
        with patch.object(f,'pool',return_value=pairs):
            got = f.predict([None]*4,{},'support')
            for actual,(r,p,n) in zip(got,pairs):
                self.assertAlmostEqual(actual,(40*r+n*p)/(40+n))
            trace = []
            guard = f.predict([None]*4,{},'guard',trace)
            self.assertEqual([a for _,a,_ in trace],[0,-1,0,0])
            self.assertAlmostEqual(guard[1],.495)
            matched = f.predict([None]*4,{},'match_guard')
            self.assertAlmostEqual(matched[0],.495)
            self.assertAlmostEqual(matched[1],.5)

    def test_no_peers_reverts_to_ridge_only_for_support(self):
        # No observations from the queried row. The bounded guard can still
        # act towards ridge from a half blend with the neutral .5 estimate.
        xs = [x(0,0,1)]*4
        with patch.object(f.m,'forecast',return_value=[.7]*4):
            self.assertEqual(f.predict(xs,{},'support'),[.7]*4)
            pred = f.predict(xs,{},'guard')
            self.assertEqual(pred,[.605,.6,.6,.6])
            # Same action and identical visible history, opposite utilities.
            for y,wins in [(0,False),(1,True)]:
                self.assertEqual((pred[0]-y)**2+.000025 < (.6-y)**2,wins)

    def test_large_support_can_reduce_value_with_more_of_the_same_evidence(self):
        # The same .25 peer rate gets more weight as n grows, regardless
        # of whether a new week follows the old transition law.
        pairs = [(.75,.25,n) for n in (2, 18, 42, 162)]
        with patch.object(f,'pool',return_value=pairs):
            pred = f.predict([None]*4,{},'support')
        self.assertTrue(all(q<p for p,q in zip(pred,pred[1:])))
        self.assertLess(pred[-1],.5)
        self.assertGreater((pred[-1]-1)**2,(.5-1)**2)
        self.assertLess(pred[-1]**2,.5**2)
        for r,p,_ in pairs:
            for y in (0,1):
                self.assertEqual((.5*(r+p)-y)**2, ((r-y)**2+(p-y)**2)/2-(r-p)**2/4)


class AggregateReplay(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT/'fusion.json').read_bytes())
        cls.prev = json.loads((ROOT/'transition.json').read_bytes())
        cls.bill = cls.data['ledger']

    def test_course_weights_fees_and_reference_identity(self):
        self.assertEqual((self.data['status'],self.data['release']),('PARTIAL','BLOCKED'))
        self.assertIn('post hoc',self.data['scope'])
        for key in ('dev','test','lock'):
            self.assertEqual(self.bill[key],self.prev['ledger'][key])
        courses = self.bill['test']['courses']
        n = sum(c['n'] for c in courses)
        metrics = self.data['metrics']
        self.assertEqual(set(metrics),set(ARMS))
        for a,v in metrics.items():
            means = self.data['by_course'][a]
            cells = list(zip(courses,means,strict=True))
            self.assertAlmostEqual(v['mean'],fsum(c['n']*p for c,p in cells)/n,delta=1e-14)
            self.assertAlmostEqual(v['macro'],fmean(means),delta=1e-14)
            self.assertAlmostEqual(v['charged'],v['mean']+v['actions']*.000025/n,delta=1e-14)
            if a not in ARMS[:4]:
                self.assertEqual(means,self.prev['by_course'][a])
                for key in ('models','scores'):
                    self.assertEqual(self.bill[key][a],self.prev['ledger'][key][a])
        self.assertEqual(metrics['guard']['actions'],metrics['match_guard']['actions'])
        for name,row in self.data['contrasts'].items():
            a,b = name.split('-')
            for key in ('mean','tail'):
                self.assertAlmostEqual(row[key]['estimate'],metrics[a][key]-metrics[b][key])
            for school,delta in row['omit_school'].items():
                kept = [(c['n'],p-q) for c,p,q in zip(courses,self.data['by_course'][a],
                        self.data['by_course'][b],strict=True) if c['institution']!=school]
                self.assertAlmostEqual(delta,fsum(n*d for n,d in kept)/sum(n for n,_ in kept))
        # Jensen's identity reconstructs the mean squared disagreement.
        disagreement = 2*(metrics['ridge']['mean']+metrics['peer']['mean'])-4*metrics['half']['mean']
        self.assertGreaterEqual(disagreement,0.)
        self.assertLessEqual(disagreement,1.)

    def test_both_phases_each_rotation_and_median_cpu(self):
        paid = dict.fromkeys(ARMS[1:],True)
        count = 0
        for phase in ('serve','full'):
            block = self.bill[phase]
            self.assertEqual(set(block['arms']),set(ARMS))
            vectors = {}
            for i,a in enumerate(ARMS):
                data = block['arms'][a]
                self.assertEqual(len(data['runs']),3)
                prices = []
                for j,row in enumerate(data['runs']):
                    count += 1
                    self.assertEqual((row['trial'],row['position']),(j,(i-j*4)%len(ARMS)))
                    self.assertTrue(row['complete'] and not row['violations'])
                    for name,cap in block['caps'].items():
                        self.assertTrue(0<=row[name]<=cap)
                    price = (row['elapsed_ns']/1e9*(1+row['peak_rss_bytes']/2**30)
                             + row['write_bytes']/2**30)
                    self.assertAlmostEqual(price,row['units'],delta=1e-14)
                    prices.append(price)
                cpu = median(row['cpu_ns'] for row in data['runs'])
                self.assertEqual(cpu,data['median_cpu_ns'])
                self.assertAlmostEqual(median(prices),data['median_units'],delta=1e-14)
                vectors[a] = [cpu]+prices
            passed = {a:all(x<=y for x,y in zip(vectors['support'],vectors[a],strict=True))
                      for a in paid}
            self.assertEqual(passed,block['paired_cost_pass'])
            self.assertIs(block['strict_cost'],all(passed.values()))
            for a in paid:
                paid[a] &= passed[a]
        self.assertEqual(count,54)
        self.assertEqual(paid,self.data['paid'])
