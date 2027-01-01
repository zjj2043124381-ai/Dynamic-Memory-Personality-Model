"""Exact small controls for the R52 selection, oracle and risk diagnostic."""
from itertools import permutations
from importlib.util import find_spec
from math import fsum
from statistics import fmean
from unittest import TestCase,skipUnless

from dmpm import signed_memory as m


@skipUnless(find_spec('numpy') and find_spec('psutil'),'needs the evaluation dependencies')
class AuditTests(TestCase):
    def test_analytic_projection_and_extremes(self):
        from research.round52.audit import project
        for i in range(101):
            b = i/100
            for t in (0.,.04,.5,.99,1.,b):
                v = project(b,t)
                self.assertLessEqual(abs(v-b),abs(t-b)+1e-14)
                self.assertGreaterEqual((v-b)*(t-b),0)
                damage = max((v-y)**2-(b-y)**2 for y in (0,1))
                self.assertLess(damage,.008)
                if abs(v-t)>1e-13:
                    self.assertAlmostEqual(damage,.008,delta=1e-13)
        with self.assertRaises(ValueError):
            project(.2,1.1)

    def test_oracle_exhaustive(self):
        from research.round52.audit import oracle
        from itertools import product
        rows = [(m.offer(o,r,.5,.1,.02),y)
                for o,r,y in [(.2,.7,1),(.6,.6,0),(.98,.8,1),(.75,.1,0)]]
        for price in [0.,m.PRICE,.1]:
            for k in range(5):
                options = product(*[(0,*v[2]) for v,y in rows])
                best = min(fsum((v[0]+a*v[1]*m.STEP-y)**2-(v[0]-y)**2+price*abs(a)
                                for (v,y),a in zip(rows,acts))
                           for acts in options if sum(map(abs,acts))<=k)
                self.assertAlmostEqual(oracle(rows,k,price),best)

    def test_exact_assignment_expectation(self):
        from research.round52.evaluate import random_sum
        offers = [m.offer(.72,.32,.5,.1,.02),m.offer(.7,.3,.5,.1,.02),
                  m.offer(.65,.22,.5,.1,.02),m.offer(.32,.72,.5,.1,.02)]
        acts,labels = (1,-1,0,1), (1,1,0,0)
        costs = [sum((v[0]+v[1]*a*m.STEP-y)**2 for v,a,y in zip(offers,perm+(1,),labels))
                 for perm in permutations(acts[:3])]
        self.assertAlmostEqual(random_sum(offers,acts,labels),fmean(costs))
