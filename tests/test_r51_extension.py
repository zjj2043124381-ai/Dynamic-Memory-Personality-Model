"""R51 exploration. Synthetic decisions and public aggregate checks only."""
import json
from pathlib import Path
from statistics import median
from unittest import TestCase, skipIf
from unittest.mock import patch

try:
    from research.round51 import extension as ex
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy', 'psutil'):
        raise
    ex = None


LOCAL = ('tail', 'uniform', 'expected', 'extreme')
CONTROLS = ('decay', 'joint', 'global', 'equal', 'fixed90', 'compact', 'short')
ROOT = Path(__file__).resolve().parents[1] / 'research/round51'


@skipIf(ex is None, 'optional numerical dependencies unavailable')
class InwardRanking(TestCase):
    def test_positive_part_before_expectation(self):
        for b, p in ((.8, .795), (.2, .205), (.5, .495)):
            for eta in (0., .17, .5, .91, 1.):
                for tau in (0., .638, 1.):
                    def objective(q):
                        # E[Brier] plus an unnormalized excess on each outcome.
                        return ((q-eta)**2 + eta*(1-eta) + .25*(
                            eta*max(0., (1-q)**2-tau) +
                            (1-eta)*max(0., q*q-tau)))
                    self.assertAlmostEqual(ex.priority(b, p, eta, tau),
                                           objective(b)-objective(p), delta=1e-14)
        # A calibrated forecast has zero benefit before paying the squared move.
        # Its rare loss can still make the excess-weighted move look attractive.
        self.assertLess(ex.priority(.8, .795, .8, 1.), 0.)
        self.assertGreater(ex.priority(.8, .795, .8, .638), 0.)

    def test_extreme_minimizes_sorted_worst_case_increases(self):
        from itertools import combinations
        base = [.499, .5, .501, .03, .94, .2, .4, .9]
        with patch.object(ex.qm, 'forecast', return_value=base.copy()):
            pred = ex.predict([None]*len(base), {}, 'extreme')
        def worst(b):
            p = b+.005 if b < .5 else b-.005
            return max((p-y)**2-(b-y)**2 for y in (0,1))
        for b in base:
            self.assertAlmostEqual(worst(b), .005025-.01*abs(b-.5))
        actual = sorted(worst(b) for b,p in zip(base,pred) if b!=p)
        self.assertEqual(len(actual), 2)
        for pair in combinations(base,2):
            for a,b in zip(actual,sorted(map(worst,pair))):
                self.assertLessEqual(a,b+1e-14)

    def test_allocation_and_center_crossing(self):
        model = dict(threshold=.53, bias=[0.]*20)
        for base in ([.5]*3, [.499, .5, .501, .02, .98, .2, .4, .8, .7],
                     [.5]*4, [.98]*5):
            for arm in LOCAL:
                with patch.object(ex.qm, 'forecast', return_value=base.copy()) as anchor:
                    xs = [[[1]*12] for _ in base]
                    pred = ex.predict(xs, model, arm)
                    anchor.assert_called_once_with(xs, model, 'decay')
                chosen = [j for j, (p,b) in enumerate(zip(pred, base, strict=True)) if p!=b]
                self.assertEqual(len(chosen), len(base)//4)
                if arm == 'uniform':
                    self.assertEqual(chosen, list(range(len(base)//4)))
                for j in chosen:
                    b, p = base[j], pred[j]
                    self.assertEqual(p, b + (.005 if b < .5 else -.005))
                    for y in (0, 1):
                        self.assertLessEqual((p-y)**2-(b-y)**2, .005025+1e-14)
                if arm == 'uniform' and base[0] == .499:
                    self.assertGreater(abs(pred[0]-.5), abs(base[0]-.5))


class ExtensionRelease(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.main, cls.original = (
            json.loads((ROOT/(name+'.json')).read_bytes())
            for name in ('extension', 'results', 'budget'))
        cls.bill = cls.report['ledger']

    def test_identical_controls_and_changed_denominator(self):
        self.assertEqual((self.report['status'], self.report['release']), ('PARTIAL', 'BLOCKED'))
        self.assertIn('post hoc', self.report['scope'])
        for field in ('lock', 'dev', 'test'):
            self.assertEqual(self.bill[field], self.original[field])
        m = self.report['metrics']
        self.assertEqual(set(m), set(LOCAL+CONTROLS))
        for arm in CONTROLS:
            for field in ('scores', 'models'):
                self.assertEqual(self.bill[field][arm], self.original[field][arm])
            for stat in ('mean', 'tail'):
                self.assertAlmostEqual(m[arm][stat], self.main['methods'][arm][stat], delta=1e-14)
        for key in ('better', 'worse', 'paired', 'severe', 'max_increase'):
            self.assertEqual(m['decay'][key], 0)
        for arm in LOCAL:
            self.assertEqual(m[arm]['better']+m[arm]['worse'], self.main['assignment']['quota'])
            self.assertLessEqual(m[arm]['max_increase'], .005025+1e-14)
            self.assertEqual(m[arm]['severe'], 0)
        comp = self.report['risk']['tail-decay']
        n = self.bill['test']['counts']['scored']
        self.assertAlmostEqual(comp['incidence']['estimate'], m['tail']['worse']/n)
        self.assertAlmostEqual(comp['paired']['estimate'], m['tail']['paired'])
        for arm in (*LOCAL[1:], *CONTROLS):
            for key in ('mean', 'tail'):
                self.assertAlmostEqual(self.report['risk']['tail-'+arm][key]['estimate'],
                                       m['tail'][key]-m[arm][key], delta=1e-13)

    def test_strict_rotations_in_both_phases(self):
        methods = LOCAL+CONTROLS
        passed = dict.fromkeys(methods[1:], True)
        count = 0
        for phase in ('serve', 'full'):
            part = self.bill[phase]
            self.assertEqual(set(part['arms']), set(methods))
            self.assertEqual(part['caps'], dict(elapsed_ns=120_000_000_000,
                             peak_rss_bytes=512*2**20, write_bytes=64*2**20))
            rows = {}
            for pos, arm in enumerate(methods):
                record = part['arms'][arm]
                self.assertEqual(len(record['runs']), 3)
                charges = []
                for r, row in enumerate(record['runs']):
                    count += 1
                    self.assertEqual((row['trial'], row['position']), (r, (pos-4*r)%len(methods)))
                    self.assertTrue(row['complete'] and not row['violations'])
                    for field, cap in part['caps'].items():
                        self.assertTrue(0 <= row[field] <= cap)
                    price = (row['elapsed_ns']/1e9*(1+row['peak_rss_bytes']/2**30)
                             + row['write_bytes']/2**30)
                    self.assertAlmostEqual(row['units'], price, delta=1e-14)
                    charges.append(price)
                cpu = median(r['cpu_ns'] for r in record['runs'])
                self.assertEqual(record['median_cpu_ns'], cpu)
                self.assertAlmostEqual(record['median_units'], median(charges), delta=1e-14)
                rows[arm] = (cpu, *charges)
            wins = {a:all(v <= w for v,w in zip(rows['tail'], rows[a], strict=True))
                    for a in passed}
            self.assertTrue(part['within_caps'])
            self.assertEqual(part['paired_cost_pass'], wins)
            self.assertIs(part['strict_cost'], all(wins.values()))
            for a in wins:
                passed[a] &= wins[a]
        self.assertEqual(count, 66)
        self.assertEqual(self.report['passed'], passed)
