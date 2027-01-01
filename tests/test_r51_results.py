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
