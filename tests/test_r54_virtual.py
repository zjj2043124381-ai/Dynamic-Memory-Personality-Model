"""R54 virtual entry. Only synthetic records and public aggregate receipts."""
from importlib.util import find_spec
from itertools import product
import json
from statistics import fmean, median
from unittest import TestCase, skipUnless
from unittest.mock import patch

from dmpm.account_holdout import CAPS, digest
from dmpm.activation_cost import encode
from research.round54 import shadow as s


def constant(sign):
    # Both reference predictions are .50 regardless of the rank.
    pair = [[0., 0.], [.001, 0.]]
    return dict(recent=[0., 0.], slow=[0., 0.], decay=[0., 0.], window=[0., 0.],
                logit=[0.]*8, heads=[pair[::sign] for _ in range(15)])


class VirtualPath(TestCase):
    def test_signed_first_step_only_matures_after_observation(self):
        for sign in (-1, 1):
            model = constant(sign)
            good, bad = (.5, .499) if sign > 0 else (.499, .5)
            for x, y, want in [(good, good, [0, sign, sign]), (bad, good, [0, 0, 0]),
                               (good, bad, [0, sign, 0]), (None, good, [0, 0, 0]),
                               (good, None, [0, sign, 0])]:
                path = s.stream([.5, x, y, .8], 'shadow', model)
                self.assertEqual([j for _, j in path], want)
                self.assertEqual([p for p, _ in path], [.5+.004*j for j in want])
                self.assertEqual(path, s.stream([.5, x, y, .2], 'shadow', model))
            self.assertEqual(s.stream([.5, bad, good, .1], 'invert', model),
                             [(.5, 0), (.5+.004*sign, sign), (.5, 0)])
            self.assertEqual(s.stream([.5, bad, good, .1], 'unfiltered', model),
                             [(.5, 0), (.5+.004*sign, sign), (.5+.004*sign, sign)])

    def test_path_identity_with_missing_outcomes_and_charges(self):
        for sign, x, y, z in product((-1, 1), *([None, .3, .5],)*3):
            row = [.5, x, y, z]
            model = constant(sign)
            tr = {k: s.stream(row, k, model) for k in s.ARMS}
            n = sum(v is not None for v in row[1:])
            for k, real in s.VIRTUAL.items():
                self.assertEqual(tr[k][0], tr['base'][0])
                self.assertEqual(tr[k][1:], s.engine.stream(row, real, model)[1:])
                self.assertEqual(s.subset(model, k), s.subset(model, real))
            if not n:
                self.assertEqual(s.losses([(0, row)], model, 'shadow'), [])
                continue
            for price in (0., .000025):
                loss = {}
                for k in ('shadow', 'agree', 'base', 'reset'):
                    raw = s.losses([(0, row)], model, k)[0]
                    loss[k] = raw + price*sum(abs(a) for _, a in tr[k])/n
                self.assertAlmostEqual(loss['shadow']-loss['base'], loss['agree']-loss['reset'])


@skipUnless(find_spec('numpy') and find_spec('psutil'), 'R54 evaluation dependencies')
class ProbePricing(TestCase):
    @classmethod
    def setUpClass(cls):
        from research.round54 import virtual
        cls.v = virtual

    def summarize(self, rows):
        # Isolate the prediction and fee arithmetic. The separate receipt
        # test below checks all observed process measurements.
        with patch.object(self.v.cost, '_verify', return_value=dict.fromkeys(s.ARMS[1:], False)):
            return self.v.report(rows, {}, {'models': {'1': constant(1)}}, {})

    def test_probe_all_or_only_unused_and_unobserved_moves(self):
        rows = [(0, [.7, .9, .9, .9]), (1, [.7, .2, .9, None]),
                (2, [.7, .9, None, None]), (3, [.7, None, None, None])]
        r = self.summarize(rows)
        self.assertEqual((r['status'], r['release'], r['post_hoc']), ('PARTIAL', 'BLOCKED', True))
        self.assertLess(r['max_identity_error'], 1e-13)
        self.assertEqual(r['arms']['shadow']['actions'], [0, 2, 1])
        self.assertEqual(r['missing_actions'], [0, 1, 0])
        self.assertEqual(r['exposed'], 2)
        self.assertEqual(r['coverage']['1']['worse'], 1)
        self.assertAlmostEqual(r['coverage']['1']['net_loss'], .000025)
        self.assertEqual(sum(z['n'] for z in r['coverage'].values()), 3)
        # One full observation sequence, one unused probe with two labels,
        # one action charged on a missing label. The zero-label row is unscored.
        net = (-2*.003959/3 + .000025)/3
        for mode, weight, stop, slope in (
                ('all', 'initial_probe_price_weight', 'break_even_vs_base', 11/18),
                ('unused_only', 'unused_probe_price_weight', 'unused_probe_break_even', 1/6)):
            self.assertAlmostEqual(r[weight], slope)
            self.assertAlmostEqual(r[stop], -net/slope)
            for price in (0, 1, 25):
                d = r['extra_probe_charge_micro'][mode][str(price)]
                self.assertAlmostEqual(d['mean'], net+price*1e-6*slope)
                self.assertEqual(d['harmed'], 1+int(price > 0))

    def test_no_unused_probe_has_no_break_even_price(self):
        r = self.summarize([(0, [.8, .8, .8, .9]), (1, [.8, .8, .2, .9])])
        self.assertEqual(r['unused_probe_price_weight'], 0)
        self.assertIsNone(r['unused_probe_break_even'])
        paid = r['extra_probe_charge_micro']['unused_only']
        self.assertEqual(paid['0'], paid['25'])

    def test_archive_reprices_every_paired_rotation(self):
        bill = json.loads((self.v.HERE/'virtual_budget.json').read_bytes())
        self.assertEqual(digest(encode(bill)+b'\n'), self.v.ARCHIVED)
        self.assertEqual((bill['status'], bill['release']), ('PARTIAL', 'BLOCKED'))
        self.assertEqual(bill['models']['shadow'], bill['models']['agree'])
        self.assertEqual(bill['models']['unfiltered'], bill['models']['dynamic'])
        self.assertEqual(len(s.ARMS), 11)
        expected = {'serve': set(), 'full': {'dynamic', 'logit', 'reset'}}
        for phase in ('serve', 'full'):
            g = bill[phase]
            self.assertEqual((g['status'], g['release'], g['lifecycle']),
                             ('PARTIAL', 'BLOCKED', 'BLOCKED'))
            self.assertTrue(g['within_caps'])
            self.assertEqual(set(g['arms']), set(s.ARMS))
            charge, cpu = {}, {}
            for i, k in enumerate(s.ARMS):
                arm = g['arms'][k]
                self.assertEqual(len(arm['runs']), 3)
                units = []
                for t, run in enumerate(arm['runs']):
                    self.assertEqual((run['trial'], run['position']), (t, (i-4*t) % 11))
                    self.assertTrue(run['complete'])
                    self.assertFalse(run['violations'])
                    self.assertTrue(all(0 < run[key] <= limit for key, limit in CAPS.items()))
                    value = (run['elapsed_ns']/1e9 * (1+run['peak_rss_bytes']/2**30)
                             + run['write_bytes']/2**30)
                    self.assertEqual(value, run['units'])
                    units.append(value)
                charge[k] = units
                cpu[k] = median(r['cpu_ns'] for r in arm['runs'])
                self.assertEqual(arm['median_cpu_ns'], cpu[k])
                self.assertEqual(arm['median_units'], median(units))
            passes = {k: cpu['shadow'] <= cpu[k] and
                      all(a <= b for a, b in zip(charge['shadow'], charge[k], strict=True))
                      for k in s.ARMS[1:]}
            self.assertEqual(g['paired_cost_pass'], passes)
            self.assertEqual({k for k, ok in passes.items() if ok}, expected[phase])
            self.assertFalse(g['strict_cost'])
