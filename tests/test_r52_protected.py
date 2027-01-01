"""Post hoc R52 protection and matched-dose checks without individual records."""
from hashlib import sha256
import json
from math import fsum, sqrt
from pathlib import Path
from statistics import median
from unittest import TestCase, skipIf
from unittest.mock import patch

try:
    from research.round52 import protected as p
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy', 'psutil'):
        raise
    p = None

ROOT = Path(__file__).resolve().parents[1]/'research/round52'
MOVES = ('screen', 'top', 'random', 'projection')
ARMS = (*MOVES, 'half', 'ridge', 'decay7', 'robust')


@skipIf(p is None, 'optional numerical or metering dependency missing')
class Interventions(TestCase):
    def test_single_arm_fit_is_the_actual_served_model(self):
        xs = [[int(j in (i, i+7, i+14)) for j in range(21)] for i in range(10)]
        fit = [(x, i % 2) for i,x in enumerate(xs)]
        dev = [('fit', fit*3), ('cal', fit[::-1])]
        full = p.fit(dev)
        for arm in ARMS:
            own = p.fit(dev, arm)
            self.assertEqual(own, p.parameters(full, arm))
            if arm in MOVES:
                self.assertEqual(set(own), {'decay7','ridge'})
            self.assertEqual(p.predict(xs, own, arm), p.predict(xs, full, arm))
        # A trace alone cannot detect a second, hidden full-cohort ridge call.
        with patch.object(p.m, 'forecast', wraps=p.m.forecast) as calls:
            p.predict(xs, full, 'screen')
            self.assertEqual([(c.args[2],len(c.args[0])) for c in calls.call_args_list],
                             [('decay7',len(xs)),('ridge',len(xs)//4)])

    def offer(self, arm, base, peer, rich):
        # Track evaluated features directly rather than trusting the trace.
        calls, trace = [], []
        def forecast(rows, model, key):
            calls.append((key,list(rows)))
            return [dict(decay7=base,ridge=rich)[key][i] for i in rows]
        with patch.object(p.m, 'forecast', side_effect=forecast), \
                patch.object(p.fusion, 'predict', return_value=peer) as control:
            xs = list(range(len(base)))
            out = p.predict(xs, {}, arm, trace)
            control.assert_called_once_with(xs, {}, 'peer')
        self.assertEqual(calls[0], ('decay7',xs))
        self.assertEqual(calls[1][0], 'ridge')
        self.assertEqual((len(calls),trace), (2,[len(calls[1][1])]))
        return out, calls[1][1]

    def test_screen_pays_for_queries_even_if_they_fail(self):
        # Equidistant cheap signals tie in frozen input order. The first
        # selected offer cancels out, with no unseen substitute or refill.
        base = [.5]*8
        peer = [.5,.875,.5,.125,.875,.5,.5,.5]
        rich = [.98,.125,.5,.125,.875,.5,.5,.5]
        got, seen = self.offer('screen',base,peer,rich)
        self.assertEqual(seen,[1,3])
        self.assertEqual(got,[.5]*3+[.496]+[.5]*4)
        self.assertEqual(self.offer('screen',base[:3],peer[:3],rich[:3]),(base[:3],[]))

    def test_strict_paid_margin_and_signed_matching(self):
        # .02 + (.004**2 + .000025)/(2*.004) = .025125
        for sign in (-1,1):
            for gap, take in ((.025,False),(.025125,False),(.025126,True)):
                q = [.5+sign*gap]*4
                for a in MOVES[:3]:
                    y,_ = self.offer(a,[.5]*4,q,q)
                    self.assertEqual(y,[.5+.004*sign*take]+[.5]*3)
        # One up, one down. 'random' uses first eligible per sign in hash
        # order, not a new draw or an average over permutations.
        q = [.55,.56,.44,.9,.1,.5,.5,.5]
        for a,expected in [('top',[.5,.5,.5,.504,.496]),('random',[.504,.5,.496,.5,.5])]:
            y, seen = self.offer(a,[.5]*8,q,q)
            self.assertEqual(y,expected+[.5]*3)
            self.assertEqual(seen,list(range(8)))

    def test_partial_and_unclipped_moves_on_both_label_boundaries(self):
        b = [.02,.98,.8,.2,.4,.6,.5,.5]
        q = [.98,.02,.98,.02,.401,.599,.5,.5]
        got,_ = self.offer('projection',b,q,q)
        self.assertEqual(sum(x!=y for x,y in zip(b,got)),6)
        for i,(x,t,y) in enumerate(zip(b,q,got)):
            # Alternative form of the two binary-label safe interval.
            expected = min(sqrt(x*x+.008), max(t,1-sqrt((1-x)**2+.008)))
            self.assertAlmostEqual(y,expected,delta=2e-13)
            worst = max((y-z)**2-(x-z)**2 for z in (0,1))
            self.assertLess(worst,.008-1e-14)
            if i<4:
                self.assertNotEqual(y,t)
                self.assertGreater(worst+.000025,.008)  # loss bound excludes the fee
            else:
                self.assertEqual(y,t)


class PublishedProtection(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT/'protected.json').read_bytes())
        cls.bill = cls.data['ledger']
        cls.courses = cls.bill['test']['courses']
        cls.n = sum(c['n'] for c in cls.courses)
        cls.stats = cls.data['metrics']

    def test_controls_and_action_receipts(self):
        old = json.loads((ROOT/'fusion.json').read_bytes())
        self.assertEqual((self.data['status'],self.data['release']),('PARTIAL','BLOCKED'))
        self.assertIn('post hoc',self.data['scope'])
        for k in ('lock','dev','test'):
            self.assertEqual(self.bill[k],old['ledger'][k])
        model = json.loads((ROOT/'lock.json').read_bytes())['models']['1']
        blob = json.dumps({k:model[k] for k in ('decay7','ridge')},
                          sort_keys=True,separators=(',',':')).encode()
        cap = sum(c['n']//4 for c in self.courses)
        self.assertEqual(self.data['rich_evaluations'],{a:cap if a=='screen' else self.n for a in MOVES})
        for a in ARMS:
            row = self.stats[a]
            self.assertAlmostEqual(row['charged'],row['mean']+.000025*row['actions']/self.n,delta=1e-14)
            if a in MOVES:
                self.assertEqual(self.bill['models'][a],sha256(blob).hexdigest())
                self.assertEqual(row['better']+row['worse'],row['actions'])
                self.assertLess(row['largest_increase'],.008-1e-14)
                self.assertLessEqual(row['actions'],self.n if a=='projection' else cap)
            else:
                for key in ('scores','models'):
                    self.assertEqual(self.bill[key][a],old['ledger'][key][a])
                self.assertEqual(self.data['by_course'][a],old['by_course'][a])
        self.assertEqual(self.stats['top']['actions'],self.stats['random']['actions'])
        self.assertLess(self.stats['screen']['actions'],cap)
        projected = self.stats['projection']
        # Independent two-label projection used a 1e-14 vs 2e-14 safety margin.
        self.assertAlmostEqual(projected['mean'],.18536715025376838,delta=1e-13)
        self.assertEqual((projected['better'],projected['worse']),(390,164))
        self.assertGreater(projected['maximum'],self.stats['decay7']['maximum'])

    def test_school_direction_and_paired_risk(self):
        means = self.data['by_course']
        d = [x-y for x,y in zip(means['screen'],means['decay7'],strict=True)]
        cells = [(c['institution'],c['n'],v) for c,v in zip(self.courses,d,strict=True)]
        def delta(schools):
            keep = [(n,v) for s,n,v in cells if s in schools]
            return fsum(n*v for n,v in keep)/sum(n for n,_ in keep)
        all_schools = {s for s,_,_ in cells}
        self.assertEqual({s for s in all_schools if delta({s})>0},{'BMU'})
        row = self.data['contrasts']['screen-decay7']
        for s in all_schools:
            self.assertAlmostEqual(row['omit_school'][s],delta(all_schools-{s}),delta=1e-14)
        for k,pair in [('A',{'UEF','BMU'}),('B',{'UL','SU'})]:
            self.assertAlmostEqual(row['bank_means'][k],delta(pair),delta=1e-14)
        x,y = self.stats['screen'],self.stats['decay7']
        self.assertAlmostEqual(row['mean']['estimate'],delta(all_schools))
        self.assertAlmostEqual(row['incidence']['estimate'],x['worse']/self.n)
        self.assertAlmostEqual(row['paired']['estimate'],x['paired'])
        self.assertAlmostEqual(row['tail']['estimate'],x['tail']-y['tail'])
        self.assertLess(x['charged'],y['mean'])
        self.assertGreater(row['mean']['upper'],0)
        self.assertGreater(row['tail']['upper'],.001)

    def test_reprice_both_stages_without_reusing_fusion_times(self):
        accepted = dict.fromkeys(ARMS[1:],True)
        for phase in ('full','serve'):
            panel = self.bill[phase]
            costs = {}
            for i,a in enumerate(ARMS):
                runs = panel['arms'][a]['runs']
                self.assertEqual([(r['trial'],r['position']) for r in runs],
                                 [(j,(i-4*j)%len(ARMS)) for j in range(3)])
                costs[a] = [median(r['cpu_ns'] for r in runs)]
                for r in runs:
                    self.assertTrue(r['complete'] and not r['violations'])
                    self.assertTrue(all(r[k]<=v for k,v in panel['caps'].items()))
                    price = r['elapsed_ns']/1e9*(1+r['peak_rss_bytes']/2**30)+r['write_bytes']/2**30
                    self.assertAlmostEqual(price,r['units'],delta=1e-14)
                    costs[a].append(price)
            passed = {a:all(x<=y for x,y in zip(costs['screen'],costs[a])) for a in accepted}
            self.assertEqual(panel['paired_cost_pass'],passed)
            for a in accepted:
                accepted[a] &= passed[a]
        self.assertEqual(accepted,self.data['paid'])
        self.assertFalse(accepted['decay7'])
