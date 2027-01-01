"""Reconcile the aggregate R49 ledger without any student records."""
import json
from pathlib import Path
import unittest

from dmpm.matched_memory import ARMS, CONTRASTS, GATE, PRICE
from research.round49.followup import breakdown, capped
from research.round49.meter_check import LOCK

ROOT = Path(__file__).resolve().parents[1]/'research'/'round49'


def read(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())


class PublishedResults(unittest.TestCase):
    def test_artifacts(self):
        for key in ('lock', 'results', 'budget', 'followup'):
            row = read(key)
            self.assertEqual((row['status'], row['release']), ('PARTIAL', 'BLOCKED'))
        a, b = read('results'), read('budget')
        self.assertEqual(a['manifest'], b['manifest'])
        self.assertEqual(a['lock'], LOCK)
        self.assertEqual(b['lock'], LOCK)
        self.assertEqual(set(a['methods']), set(ARMS))
        self.assertEqual(sum(a['banks'].values()), a['manifest']['scored'])
        self.assertEqual(a['manifest']['scored'], a['certificate']['accounts'])
        self.assertEqual(a['manifest']['targets'], a['certificate']['targets'])
        self.assertEqual(a['manifest']['target_days'], a['certificate']['days'])
        self.assertGreaterEqual(a['matching']['identity_swapped'], a['matching']['different_strength'])
        self.assertGreaterEqual(a['matching']['different_strength'], a['matching']['different_forecast'])

    def test_decision_accounting(self):
        r = read('results')
        v, a = r['values'], r['actions']
        self.assertEqual(a['active']+a['abstain'], a['opportunities'])
        self.assertEqual(a['active'], a['gain']+a['harm'])
        self.assertEqual(a['abstain'], a['avoided']+a['missed'])
        self.assertEqual(a['unchanged']+a['opportunities'], r['manifest']['targets'])
        self.assertAlmostEqual(v['gain']-v['harm']-PRICE*v['action_mass'], v['net_after_price'])
        self.assertAlmostEqual(v['harm']-v['gain'], r['contrasts']['selective-global']['mean']['estimate'])
        self.assertAlmostEqual(v['missed']-v['avoided'],
                               r['contrasts']['selective-projected']['mean']['estimate'])

    def test_registered_gates(self):
        a, budget = read('results'), read('budget')
        self.assertEqual(set(a['contrasts']), {f'{x}-{y}' for x, y in CONTRASTS})
        for x, y in CONTRASTS:
            row = a['contrasts'][f'{x}-{y}']
            self.assertAlmostEqual(row['mean']['estimate'], a['methods'][x]['mean']-a['methods'][y]['mean'])
            self.assertAlmostEqual(row['tail']['estimate'], a['methods'][x]['cvar95']-a['methods'][y]['cvar95'])
            passed = (min(a['banks'].values()) >= 100 and max(row['bank_means'].values()) < 0
                      and row['mean']['upper'] < 0 and row['tail']['upper'] <= .001
                      and row['paired']['upper'] <= .01 and row['incidence']['upper'] < .5)
            self.assertEqual(passed, row['risk_pass'])
            if x == 'selective':
                cost = all(budget[k]['paired_cost_pass'][y] for k in ('serve', 'full'))
                self.assertEqual(cost, row['cost_pass'])
                self.assertEqual(passed and cost, row['joint_pass'])
        self.assertFalse(a['matching_pass'])
        self.assertFalse(a['deployment_pass'])
        self.assertEqual(sum(a['contrasts']['selective-'+k]['joint_pass'] for k in GATE), 0)

    def test_exploration_is_replay(self):
        r, a = read('results'), read('followup')
        samples = a['samples']
        self.assertEqual(a['scope'], 'post hoc, same outcomes, no new cost claim')
        self.assertEqual(sum(a['pilot_counts']), read('lock')['development']['scored'])
        self.assertEqual(samples['complete_pairs']['n'], 2*r['matching']['complete_pairs'])
        self.assertEqual(samples['all']['n'], samples['any_miss']['n']+samples['perfect']['n'])
        for arm, mean in samples['all']['means'].items():
            self.assertAlmostEqual(mean, sum(samples[k]['n']*samples[k]['means'][arm]
                                           for k in ('any_miss', 'perfect'))/samples['all']['n'])
            if arm in r['methods']:
                self.assertAlmostEqual(mean, r['methods'][arm]['mean'])

    def test_capped_never_exceeds_reference_by_more_than_budget(self):
        h = [[[], [('a','k',1),('b','k',0),('c','k',1)]], [[('k',0),('k',1)], []]]
        from dmpm.matched_memory import run
        policy = dict(constant=.5)
        baseline = run(h, 'global', {'k': .5}, policy)
        self.assertAlmostEqual(capped(h, policy, {'k': .5}, [[1., 0.]]), baseline+.01)
        self.assertEqual(breakdown([.2, .6, .5], [.4, .4, .5])['worse'], 1)
        with self.assertRaises(ValueError):
            capped(h, policy, {'k': .5}, [[.3]])
