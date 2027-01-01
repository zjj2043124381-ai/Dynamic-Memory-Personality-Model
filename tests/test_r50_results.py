"""Independent consistency checks for public R50 aggregates, without participant data.

Individual score digests can be compared across runs but cannot be recreated
from summaries. Model digests and all tariff consequences are recomputable.
"""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from unittest import TestCase


ROOT = Path(__file__).resolve().parents[1]/'research/round50'
PRIMARY = ('selective', 'global', 'equal', 'fixed90', 'long', 'short', 'recency',
           'rich', 'prior', 'all', 'reverse', 'flipped')
EXTRA = ('brake', 'short', 'squeeze', 'global', 'fixed90', 'selective', 'recency')
SCREENS = ('excluded', 'possible', 'global', 'selective', 'fixed90', 'short', 'recency')
PHASES = ('serve', 'full')
CAPS = dict(elapsed_ns=120_000_000_000, peak_rss_bytes=512*2**20, write_bytes=64*2**20)


class PublishedResults(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock, cls.main, cls.budget, cls.extra, cls.screen = (
            json.loads((ROOT/(name+'.json')).read_bytes())
            for name in ('lock', 'results', 'budget', 'extension', 'screen'))
        cls.panel = cls.main['submission']

    def near(self, x, y):
        self.assertAlmostEqual(x, y, delta=1e-12)

    def test_holdout_and_grade_denominators(self):
        for obj in (self.lock, self.main, self.budget, self.extra, self.extra['reachable']):
            self.assertEqual((obj['status'], obj['release']), ('PARTIAL', 'BLOCKED'))
        self.assertEqual(self.extra['scope'], 'post hoc, same panel')
        self.assertEqual(self.main['lock'], self.extra['lock'])
        self.assertEqual(self.main['lock'], self.budget['lock'])
        self.assertEqual(self.budget['dev'], self.lock['development'])
        self.assertEqual(self.budget['test'], self.main['test'])
        for phase, year in [('dev', '2013J'), ('test', '2014J')]:
            pkt = self.budget[phase]
            self.assertEqual((pkt['stage'], pkt['term']), (phase, year))
            v = pkt['counts']
            self.assertEqual(v['active']-v['previous']-v['early'], v['scored'])
            self.assertEqual(2*v['pairs']+v['singleton'], sum(v['partitions'].values()))
            self.assertEqual(v['new'], v['scored']+v['early'])
            self.assertEqual(v['scored'], sum(v['partitions'].values()))
        self.assertEqual(self.lock['calibration']['1']['n'],
                         self.budget['dev']['counts']['partitions']['cal'])
        self.assertEqual(self.panel['banks'], v['partitions'])
        self.assertEqual(self.panel['blocks'], v['pairs']+v['singleton'])
        grade = self.main['conditional_grade']
        self.assertEqual((self.panel['n'], self.panel['positive'], grade['n'], grade['positive']),
                         (6083, 4686, 4685, 4561))
        self.assertLessEqual(grade['blocks'], self.panel['blocks'])
        self.assertEqual(self.main['bootstrap'], dict(alpha=.05, draws=2000, seed=50001))
        self.assertEqual(self.lock['models']['1']['weight'], 1.)
        self.assertEqual(self.panel['methods']['short'], self.panel['methods']['global'])
        self.assertNotEqual(grade['methods']['short'], grade['methods']['global'])

    def test_opposite_shifts_coin_and_per_person_utility(self):
        for panel in (self.panel, self.main['conditional_grade']):
            n, methods, d = panel['n'], panel['methods'], panel['diagnosis']
            self.assertEqual(n, sum(panel['banks'].values()))
            self.assertEqual(n, d['n'])
            self.assertEqual(d['active']+d['abstained'], d['opportunities'])
            self.near(d['coverage'], d['active']/n)
            self.near(d['uptake'], d['active']/d['opportunities'])
            for name, row in panel['doses'].items():
                self.assertLessEqual(row['worst_label'], .01+1e-12)
                self.assertLessEqual(row['mean_abs_weight_change'], .1 if name == 'low' else .25)
                self.near(row['coin_expected_loss'],
                          (methods[name]['mean']+methods[name+'_rev']['mean'])/2)
                self.near(row['coin_expected_loss']-methods['equal']['mean'],
                          row['mean_squared_change'])
            for label, arm in [('base','global'), ('plus','all'), ('minus','reverse'),
                               ('chosen','selective'), ('chosen_reverse','flipped')]:
                row = d['arms'][label]
                self.near(row['mean'], methods[arm]['mean'])
                self.near(row['worst'], methods[arm]['maximum'])
                self.near(row['excess'], row['mean']-methods['global']['mean'])
                self.assertEqual(row['worse'], methods[arm]['worse'])
                self.assertLessEqual(row['paired_tail'], row['worst_excess']+1e-12)
                self.assertLessEqual(row['worst_excess'], .01+1e-12)
            base = methods['global']['mean']
            gain = d['gain']-d['harm']
            self.near(gain, base-methods['selective']['mean'])
            self.near(gain+d['missed']-d['avoided'], base-methods['all']['mean'])
            self.near(gain-.000025*d['active']/n, d['net'])
            self.near(d['arms']['coin']['excess'], d['squared'])
            for k, rev, sq in [('all','reverse','squared'), ('selective','flipped','chosen_squared')]:
                self.near((methods[k]['mean']+methods[rev]['mean'])/2-base, d[sq])
                self.assertEqual(methods[k]['better'], methods[rev]['worse'])
                self.assertEqual(methods[k]['worse'], methods[rev]['better'])

    def test_attainable_harm_vs_warning_budget(self):
        r = self.extra['reachable']
        d = self.panel['diagnosis']
        rare, actual = d['rare'], r['actual']
        n, hits = r['reachable'], r['large']
        self.assertEqual((r['threshold'], r['tolerance']), (.008, 1e-14))
        self.assertEqual((r['n'], r['offers']), (d['n'], d['opportunities']))
        self.assertEqual((n, hits, actual['reachable_withheld']), (1379, 156, 833))
        self.assertEqual(actual['withheld'], d['abstained'])
        self.assertEqual(actual['hits'], d['warning']['hits'])
        self.assertEqual(hits, rare['offers']['count'])
        self.assertEqual(hits-actual['hits'], rare['active']['count'])
        self.assertEqual(rare['active']['count'], self.extra['metrics']['selective']['severe'])
        self.near(r['rate'], hits/n)
        self.near(actual['recall'], actual['hits']/hits)
        self.near(actual['reachable_precision'], actual['hits']/actual['reachable_withheld'])
        for k in ('n', 'count', 'harm', 'expected_harm', 'expected_positive_part'):
            self.near(rare['active'][k]+rare['abstained'][k], rare['offers'][k])
        # Outside support, both forecast and realized large-harm indicator vanish.
        self.near(r['calibration']['rich']['brier']*n, rare['offers']['brier']*r['offers'])
        self.near(r['calibration']['rich']['expected'], rare['offers']['predicted']*r['offers'])
        for v in r['calibration'].values():
            self.near(v['bias'], v['predicted']-r['rate'])
            self.near(v['expected'], v['predicted']*n)
        for key, quota in [('all_withheld',actual['withheld']), ('ten_percent',n//10),
                           ('reachable_withheld',actual['reachable_withheld'])]:
            table = r['budgets'][key]
            k = min(n, quota)
            self.assertEqual((table['requested'], table['slots'], table['covers_all']),
                             (quota, k, k == n))
            self.near(table['methods']['uniform']['expected_hits'], k*hits/n)
            for row in table['methods'].values():
                self.near(row['precision']*k, row['expected_hits'])
                self.near(row['recall']*hits, row['expected_hits'])
                if k == n:
                    self.near(row['expected_hits'], hits)
        self.assertLess(r['auroc']['rich'], r['auroc']['base'])
        self.assertLess(r['calibration']['rich']['brier'], r['calibration']['base']['brier'])

    def test_simultaneous_risk_and_cost_decisions(self):
        banks = self.panel['banks']
        pairs = {'selective-'+k for k in PRIMARY[1:]}
        pairs.update(('low-low_rev','low-equal','high-high_rev','high-equal','high-low'))
        self.assertEqual(set(self.main['contrasts']), pairs)
        self.assertEqual(set(self.extra['risk']), {'brake-'+k for k in EXTRA[1:] if k != 'global'})
        for primary, rows in [(True,self.main['contrasts']), (False,self.extra['risk'])]:
            methods = self.panel['methods'] if primary else self.extra['metrics']
            for key, row in rows.items():
                left, right = key.split('-')
                a, b = methods[left], methods[right]
                mean = a['mean']-b['mean']
                tail = 'cvar95' if primary else 'tail'
                self.near(row['mean']['estimate'], mean)
                self.near(row['tail']['estimate'], a[tail]-b[tail])
                self.near(sum(banks[k]*v for k,v in row['bank_means'].items())/sum(banks.values()), mean)
                self.assertGreaterEqual(row['paired']['estimate']+1e-12,
                                        max(mean, row['tail']['estimate']))
                for name in ('mean','tail','paired','incidence'):
                    self.assertGreaterEqual(row[name]['upper'], row[name]['estimate'])
                if right in ('global','short'):
                    self.near(row['incidence']['estimate'], a['worse']/self.panel['n'])
                    paired = (self.panel['diagnosis']['arms']['chosen']['paired_tail']
                              if primary else a['excess_tail'])
                    self.near(row['paired']['estimate'], paired)
                if primary:
                    gate = (min(banks.values()) >= 100 and max(row['bank_means'].values()) < 0
                            and row['mean']['upper'] < 0 and row['tail']['upper'] <= .001
                            and row['paired']['upper'] <= .01 and row['incidence']['upper'] < .5)
                    self.assertIs(row['risk_pass'], gate)
                    self.assertIs(row['worst_improved'],
                                  row['tail']['upper'] < 0 and a['maximum'] <= b['maximum'])
                    if left == 'selective':
                        passed = all(self.budget[q]['paired_cost_pass'][right] for q in PHASES)
                        self.assertIs(row['cost_pass'], passed)
                        self.assertIs(row['joint_pass'], gate and passed)
        self.assertEqual(self.main['joint_pass_count'], 0)
        self.assertFalse(any(x.get('joint_pass') for x in self.main['contrasts'].values()))

    def test_extension_links_and_bounded_shrinkage(self):
        metrics = self.extra['metrics']
        for arm in set(EXTRA).intersection(PRIMARY):
            self.assertEqual(self.budget['scores'][arm], self.extra['scores'][arm])
            a, b = self.panel['methods'][arm], metrics[arm]
            self.near(a['cvar95'], b['tail'])
            for k in ('mean','maximum','better','worse'):
                self.assertEqual(a[k], b[k])
        # Moving inward by .0039 when b<=.2 or b>=.8 has a deterministic cap.
        cap = .0039*(.4+.0039)
        self.assertLess(cap, self.extra['reachable']['threshold'])
        for k in ('brake', 'squeeze'):
            self.assertEqual(metrics[k]['severe'], 0)
            self.assertLessEqual(metrics[k]['excess_tail'], cap+1e-12)
        self.assertLess(metrics['brake']['tail'], metrics['short']['tail'])
        self.assertGreater(metrics['brake']['mean'], metrics['short']['mean'])

    def test_model_and_score_hashes(self):
        model = self.lock['models']['1']
        keys = dict(prior=['prior'], equal=['short','long'], fixed90=['short','long'],
                    **{'global': ['short','long','weight']})
        for a in ('long','short','recency','rich'):
            keys[a] = [a]
        for arm in PRIMARY:
            selected = keys.get(arm, ['long','short','rich','weight'])
            obj = {k:model[k] for k in selected}
            raw = json.dumps(obj, sort_keys=True, separators=(',',':'), allow_nan=False).encode()
            self.assertEqual(self.budget['models'][arm], sha256(raw).hexdigest())
        for ledger, arms in [(self.budget,PRIMARY), (self.extra,EXTRA), (self.screen,SCREENS)]:
            self.assertEqual(set(ledger['scores']), set(arms))
            self.assertEqual(ledger['scores']['short'], ledger['scores']['global'])
            for value in ledger['scores'].values():
                self.assertRegex(value, r'^[0-9a-f]{64}$')

    def test_reprice_all_rotations(self):
        for ledger, arms in [(self.budget,PRIMARY), (self.extra,EXTRA), (self.screen,SCREENS)]:
            for phase in PHASES:
                report = ledger[phase]
                self.assertEqual(report['caps'], CAPS)
                self.assertEqual(report['lifecycle'], 'BLOCKED')
                self.assertEqual(set(report['arms']), set(arms))
                for i, arm in enumerate(arms):
                    row = report['arms'][arm]
                    runs = row['runs']
                    self.assertEqual(len(runs), 3)
                    for j, v in enumerate(runs):
                        self.assertEqual((v['trial'],v['position']), (j,(i-4*j)%len(arms)))
                        self.assertTrue(v['complete'] and not v['violations'])
                        self.assertTrue(0 <= v['fit_ns'] <= v['cpu_ns'])
                        self.assertTrue(all(0 < v[k] <= cap for k,cap in CAPS.items()))
                        charge = (v['elapsed_ns']*1e-9*(1+v['peak_rss_bytes']/2**30)
                                  + v['write_bytes']/2**30)
                        self.near(charge, v['units'])
                    self.assertEqual(row['median_cpu_ns'], median(x['cpu_ns'] for x in runs))
                    self.near(row['median_units'], median(x['units'] for x in runs))
                ref = report['arms'][arms[0]]
                passes = {}
                for other in arms[1:]:
                    candidate = report['arms'][other]
                    passes[other] = (ref['median_cpu_ns'] <= candidate['median_cpu_ns']
                                     and all(x['units'] <= y['units'] for x,y in
                                             zip(ref['runs'], candidate['runs'], strict=True)))
                self.assertEqual(report['paired_cost_pass'], passes)
                self.assertIs(report['strict_cost'], all(passes.values()))

    def test_pair_screen_against_primary_scores(self):
        self.assertEqual(self.screen['test'], self.budget['test'])
        for k in SCREENS[2:]:
            self.assertEqual(self.screen['scores'][k], self.budget['scores'][k])
        r = self.screen['diagnostics']
        self.assertEqual((r['status'], r['release']), ('PARTIAL', 'BLOCKED'))
        low, high = r['excluded'], r['possible']
        for arm in (low, high):
            self.assertEqual((arm['n'], arm['possible_people'], arm['possible_pairs']),
                             (6083, 2656, 1539))
            self.assertEqual(arm['active'], arm['better']+arm['worse'])
        self.assertEqual(low['rich_calls']+high['rich_calls'], 6076)
        self.assertEqual(high['rich_calls'], 2*high['possible_pairs'])
        self.assertEqual((low['severe'], high['severe']), (0, 47))
        for k in ('active', 'better', 'worse'):
            val = low[k]+high[k]
            self.assertEqual(val, 3710 if k == 'active' else self.panel['methods']['selective'][k])
        self.near(low['mean']+high['mean'], self.panel['methods']['global']['mean']
                  + self.panel['methods']['selective']['mean'])
