"""Cross-check the observed decision and hindsight bounds using aggregates only."""
import json
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).parents[1]/'research/round51'


class AllocationResults(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads((ROOT/'results.json').read_bytes())

    def test_charged_improvement_and_coverage(self):
        r = self.r
        z = r['assignment']
        n, k = z['n'], z['quota']
        self.assertEqual((n,k,z['blocks'],r['days']), (2754,673,36,18))
        self.assertEqual((z['n'],z['quota']), (r['oracle']['n'],r['oracle']['quota']))
        active = r['calibration']['selected']
        joint = r['methods']['joint']
        self.assertEqual(active['n'], joint['actions'])
        self.assertEqual(active['errors'], joint['worse'])
        self.assertAlmostEqual((active['gain']-active['harm'])/n,
                               z['base_mean']-joint['mean'])
        self.assertAlmostEqual((active['gain']-active['harm']-k*z['action_fee'])/n,
                               z['selected']['net_gain'])
        self.assertAlmostEqual(z['selected_minus_uniform'],joint['mean']-z['uniform']['mean'])
        self.assertEqual(r['possible_large'],2)
        self.assertEqual(r['methods']['all']['severe'],1)
        self.assertEqual(r['uniform_zero_severe'], 1-z['uniform']['severe'])
        self.assertEqual(sum(v['risk_pass'] for v in r['contrasts'].values()),2)
        for flag, field in [('cost_pass','paid'),('joint_pass','passes')]:
            self.assertEqual(sum(v[flag] for v in r['contrasts'].values()),r[field])

    def test_hindsight_cannot_be_used_as_a_forecast(self):
        oracle = self.r['oracle']
        flex = self.r['flexible']
        for v in (oracle,flex):
            self.assertIs(v['deployable'],False)
        self.assertAlmostEqual(flex['allowance'],oracle['quota']*oracle['dose'])
        self.assertLessEqual(flex['used'],flex['allowance']+1e-12)
        self.assertLessEqual(flex['active'],oracle['quota'])
        self.assertLessEqual(flex['mean'],oracle['free']['mean'])
        self.assertLessEqual(oracle['free']['mean'],oracle['fixed']['mean'])
        self.assertLessEqual(oracle['fixed']['mean'],self.r['methods']['joint']['mean'])
        self.assertLess(self.r['methods']['decay']['mean'],flex['mean'])
        self.assertAlmostEqual(flex['charged_at_raw_optimum'],
                               flex['mean']+flex['active']*oracle['action_fee']/oracle['n'])
        d,n,k = oracle['dose'],oracle['n'],oracle['quota']
        baseline = oracle['base_mean']
        residual = ((baseline-oracle['free']['mean'])*n + k*d*d)/(2*d)
        for method, item in flex['minimum_common_step'].items():
            step = item['step']
            implied = baseline-(2*step*residual-k*(step**2+oracle['action_fee']))/n
            self.assertAlmostEqual(implied,self.r['methods'][method]['mean'])
            self.assertAlmostEqual(item['domain_cap'],step*(1.96+step))


class DirectionAudit(TestCase):
    def test_pooled_weighting_and_whole_day_deletion(self):
        from research.round51.direction import summarize
        rows = [(0,'A',.2,.001,-.004,1), (0,'B',.3,.002,.002,0),
                (1,'A',.2,.001,.001,0), (1,'A',.4,.003,.003,0)]
        a = summarize(rows)
        self.assertEqual((a['n'],a['errors']), (4,1))
        self.assertAlmostEqual(a['expected_errors'],1.1)
        self.assertAlmostEqual(a['expected_net'],.00175)
        self.assertAlmostEqual(a['observed_net'],.0005)
        self.assertAlmostEqual(a['by_bank']['A'],0)
        self.assertEqual(a['leave_one_day'],[-.001,.002])
        with self.assertRaises(ValueError):
            summarize(rows[:2])

    def test_held_out_actions_are_scored_at_the_same_price(self):
        from unittest.mock import patch
        from dmpm import quota_memory as qm
        from research.round51.direction import partition
        rows = [({'long':.4, 'short':.4, 'compact':e},y)
                for e,y in [(.9,1),(.5,0),(.3,0),(.2,0)]]
        groups = [('A',rows),('B',rows)]*18
        with patch.object(qm,'prob',side_effect=lambda x,m,a:x[a]):
            cells = partition(groups,{'weight':.5})
        self.assertEqual(cells['selected_up']['n'],36)
        self.assertEqual(cells['withheld_up']['errors'],36)
        self.assertEqual(cells['withheld_down']['n'],72)
        for key,y,p in [('selected_up',1,.405), ('withheld_up',0,.405), ('withheld_down',0,.395)]:
            self.assertAlmostEqual(cells[key]['observed_net'],(.4-y)**2-(p-y)**2-.000025)
        with self.assertRaises(ValueError):
            partition(groups[::-1],{})

    def test_marginal_calibration_does_not_determine_selected_value(self):
        from unittest.mock import patch
        from dmpm import quota_memory as qm
        # Same forecasts and marginal event rates. Only the joint cells change.
        cells = [(.4,5/9,5),(.4,5/11,5),(.6,5/9,4),(.6,5/11,6)]
        xs = [dict(long=b,short=b,compact=e) for b,e,n in cells for _ in range(n)]
        with patch.object(qm,'prob',side_effect=lambda x,m,a:x[a]):
            proposed = qm.forecast(xs,{'weight':.5},'joint')
        base = [x['long'] for x in xs]
        self.assertEqual([j for j,(p,b) in enumerate(zip(proposed,base)) if p!=b], list(range(5)))
        for counts,expected in [([3,1,2,4],.00195),([1,3,4,2],-.00205)]:
            ys = [int(j<c) for (_,_,n),c in zip(cells,counts) for j in range(n)]
            for k in ['long','compact']:
                for p in set(x[k] for x in xs):
                    group = [y for x,y in zip(xs,ys) if x[k]==p]
                    self.assertAlmostEqual(sum(group)/len(group),p)
            net = sum((b-y)**2-(p-y)**2 for b,p,y in zip(base,proposed,ys))/5-qm.PRICE
            self.assertAlmostEqual(net,expected)
