"""R53 directional break-even tests on generated histories only."""
from collections import defaultdict
from random import Random
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch

from research.round53 import direction as d


class Direction(TestCase):
    def test_negative_gain_despite_majority_and_different_doses(self):
        events = [(.9,.001,.89,1),(.5,.002,.5,1),(.9,.004,.95,0)]
        row = d.summarize(events)
        self.assertEqual((row['correct'],row['fine_agree'],row['fine_disagree'],row['fine_ties']),
                         (2,1,2,1))
        self.assertAlmostEqual(row['weighted_hit'],3/7)
        self.assertAlmostEqual(row['weighted_fine'],(.89+2*.5+4*.95)/7)
        self.assertLess(row['weighted_surplus'],0)
        self.assertLess(row['charged_gain'],0)
        self.assertAlmostEqual(row['charged_gain'],sum(
            2*shift*(y-b)-shift**2-.000025 for b,shift,eta,y in events)/3)
        self.assertAlmostEqual(row['break_even'],(.9+2*.5+4*.9+.048)/7)

    def test_down_symmetry_tie_and_zero_net_boundary(self):
        # Two equally sized steps, half hits, and precisely enough edge to pay.
        b = .5-(.004**2+.000025)/.008
        a = d.summarize([(b,.004,b,y) for y in (1,0)])
        z = d.summarize([(1-b,-.004,1-b,y) for y in (0,1)])
        self.assertEqual((a['fine_agree'],z['fine_agree']),(0,2))
        for res in (a,z):
            self.assertAlmostEqual(res['break_even'],.5)
            self.assertAlmostEqual(res['charged_gain'],0.,places=14)
        self.assertEqual(d.summarize([]),{'n':0})
        for shift in (0.,.005,float('nan')):
            with self.assertRaises(ValueError):
                d.summarize([(.5,shift,.5,0)])

    def test_fixed_denominator_and_inactive_accounts(self):
        rng = Random(42)
        bits = [[int(rng.random()<(i%10+1)*.028) for _ in range(49)] for i in range(48)]
        rows = [[x,[int(any(x[j:j+7])) for j in (21,28,35,42)]] for x in bits]
        events = defaultdict(list)
        out = d.course(rows,{'decay7':[-1.,.2]},events)
        n = out['selected']
        self.assertGreater(n,0)
        self.assertEqual(n,out['coefficient_up']+out['coefficient_down'])
        def gain(event):
            b,a,eta,y = event
            return 2*a*(y-b)-a*a-.000025
        start = events['start_up']+events['start_down']
        later = events['later_up']+events['later_down']
        self.assertEqual(len(start),n)
        self.assertTrue(0<len(later)<3*n)
        self.assertAlmostEqual(out['start_gain_vs_base'],fmean(map(gain,start)))
        self.assertAlmostEqual(out['later_delta_vs_reset'],-sum(map(gain,later))/(3*n))
        rows[0][1][0] ^= 1
        with self.assertRaises(ValueError):
            d.course(rows,{'decay7':[-1.,.2]},defaultdict(list))

    def test_empty_direction_has_no_accuracy_and_no_individual_output(self):
        blocks = [[k,[[[1]*49,[1]*4]]] for k in 'ABCD']
        meta = {'counts':{'scored':4},'sha256':'fixture'}
        with patch.object(d.source,'read',return_value=(meta,blocks)),patch.object(
                d.cost,'PARAMS') as params:
            params.read_bytes.return_value = b'{"models":{"1":{"decay7":[0,0]}}}'
            out = d.analyze('synthetic')
            self.assertEqual(out['initial_coefficients'],{'up':0,'down':0})
            self.assertTrue(all(row=={'n':0} for row in out['directions'].values()))
            self.assertIsNone(out['courses']['A']['later_delta_vs_reset'])
            self.assertEqual((out['status'],out['release']),('PARTIAL','BLOCKED'))
            with self.assertRaises(ValueError):
                blocks.pop()
                d.analyze('synthetic')
