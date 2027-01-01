"""Check the matched roster average against enumeration, including empty cells."""
from itertools import combinations
from statistics import fmean
from unittest import TestCase
from research.round53.allocation import strata_means


class Assignment(TestCase):
    def test_uniform(self):
        pool = [(1,i<2,[i,2*i,1-i,0]) for i in range(5)]
        extras = [(2,False,[100]*4),(3,True,[.2]*4)]
        n,a,b = strata_means(pool+extras)
        self.assertEqual(n,3)
        for j in range(4):
            self.assertAlmostEqual(a[j],sum(p[j] for _,s,p in pool+extras if s))
            brute = fmean(sum(r[2][j] for r in roster)+.2 for roster in combinations(pool,2))
            self.assertAlmostEqual(b[j],brute)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            strata_means([(1,True,[0])])
        self.assertEqual(strata_means([]),(0,[0.]*4,[0.]*4))
