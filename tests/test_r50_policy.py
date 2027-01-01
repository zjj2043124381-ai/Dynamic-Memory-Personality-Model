"""R50 model-lock checks with binary enumeration and synthetic student pairs."""
from importlib.util import find_spec
import json
from math import fsum
from pathlib import Path
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import patch

from dmpm import dose_policy as dp
from research.round50 import train


def history(n):
    return ['AAA', 22, (n % 3)/2, [(j*n+n//4) % 8 for j in range(14)]]


def tally(b, d, eta):
    """World-by-world utility, independent of the risk module."""
    a = [((b+d-y)**2-(b-y)**2, mass) for y, mass in enumerate([1-eta, eta])]
    big = [(loss, mass) for loss, mass in a if loss >= .008-1e-14]
    return (-sum(v*p for v, p in a)-.25*sum(v*p for v, p in big),
            sum(p for _, p in big))


class DosePolicyTests(TestCase):
    def test_orientations_and_decisions_against_binary_worlds(self):
        rng = Random(50)
        for _ in range(250):
            long, short, eta = [[rng.uniform(.01, .99) for _ in range(2)] for _ in range(3)]
            base = [(l+s)/2 for l, s in zip(long, short)]
            gap = [s-l for l, s in zip(long, short)]
            for amplitude in (.10, .25):
                d, width = dp.orient(base, gap, eta, amplitude)
                self.assertTrue(0 < width <= amplitude)
                self.assertAlmostEqual(d[0]/gap[0], -d[1]/gap[1])
                self.assertAlmostEqual(abs(d[0]/gap[0]), width)
                self.assertEqual(dp.orient(base[::-1], gap[::-1], eta[::-1], amplitude),
                                 (d[::-1], width))
                losses = []
                for sign in (1, -1):
                    expected = 0.
                    for b, v, e in zip(base, d, eta):
                        p = b+sign*v
                        self.assertTrue(.01 <= p <= .99)
                        for y, mass in enumerate([1-e, e]):
                            self.assertLessEqual((p-y)**2-(b-y)**2, .01+1e-14)
                            expected += mass*(p-y)**2
                    losses.append(expected)
                self.assertLessEqual(losses[0], losses[1]+1e-14)
            d = dp.proposal(base, gap, eta)
            self.assertEqual(d, dp.proposal(base[::-1], gap[::-1], eta[::-1])[::-1])
            self.assertEqual(d[0], -d[1])
            self.assertLessEqual(abs(d[0]), min(.01, .25*min(map(abs, gap))))
            totals = [tally(*v) for v in zip(base, d, eta)]
            expected = max(p for _, p in totals) <= .12 and sum(s for s, _ in totals) > .00005
            self.assertEqual(dp.activate(base, d, eta), expected)

    def test_severity_changes_decision_even_below_probability_cap(self):
        d = [.005, -.005]
        # Unpenalized expected gain .000175 each, but the .25 surcharge
        # on .1 * .008825 per person reverses it.
        self.assertFalse(dp.activate([.88, .12], d, [.90, .10]))
        self.assertTrue(dp.activate([.88, .12], d, [.99, .01]))
        self.assertTrue(dp.activate([.8, .2], d, [.88, .12]))
        self.assertFalse(dp.activate([.8, .2], d, [.88, .120001]))
        self.assertFalse(dp.activate([.5, .5], [.001, -.001], [.501, .499]))
        self.assertFalse(dp.activate([.5, .5], [0., 0.], [.9, .1]))

    def test_singletons_near_zero_ties_and_opposing_expert_gaps(self):
        self.assertEqual(dp.orient([.4], [.3], [.6], .25), ([0.], 0.))
        self.assertEqual(dp.proposal([.4], [.3], [.6]), [0.])
        b, e = [.5, .5], [.5, .5]
        for g in (0., 9e-15):
            self.assertEqual(dp.orient(b, [g, .2], e, .1), ([0., 0.], 0.))
        self.assertEqual(dp.proposal(b, [.1, 0.], e), [0., 0.])
        self.assertEqual(dp.proposal([.01, .5], [.2, .2], e), [0., 0.])
        # An exact tie favors the first weight. With opposite expert gaps
        # the probability shifts then have the same sign.
        d, w = dp.orient(b, [.04, -.04], e, .1)
        self.assertEqual(w, .1)
        self.assertEqual(d, [.004, .004])

    def test_optimum_against_direct_grid_and_clipped_endpoints(self):
        rows = [(.2, .8, y) for y in (0, 0, 1, 1, 1)]
        expected = min(range(3001), key=lambda i: fsum(
            (l+(s-l)*i/3000-y)**2 for l, s, y in rows))
        self.assertAlmostEqual(dp.optimum(rows), expected/3000)
        self.assertEqual(dp.optimum([(.3, .3, 0)]), 0.)
        self.assertEqual(dp.optimum([(.2, .8, 1)]), 1.)
        self.assertEqual(dp.optimum([(.2, .8, 0)]), 0.)

    def test_frozen_service_same_slots_and_input_access(self):
        path = Path(__file__).resolve().parents[1]/'research/round50/lock.json'
        models = json.loads(path.read_bytes())['models']
        self.assertEqual(models['1']['weight'], 1.)
        seen = set()
        for model in models.values():
            for j in range(1, 18):
                xs = [history(j), history(j+2)]
                out = {}
                for arm in dp.ARMS+dp.PROBES:
                    subset = {k: model[k] for k in dp.needed(arm)}
                    out[arm] = dp.forecast(xs, subset, arm)
                    self.assertEqual(out[arm], dp.forecast(xs, model, arm))
                for f, rev, center in [('all','reverse','global'), ('selective','flipped','global'),
                                       ('low','low_rev','equal'), ('high','high_rev','equal')]:
                    for p, q, b in zip(out[f], out[rev], out[center]):
                        self.assertAlmostEqual(p+q, 2*b, places=14)
                        self.assertTrue(.01 <= p <= .99)
                        self.assertLessEqual(max(p*p-b*b, (1-p)**2-(1-b)**2), .01+1e-14)
                if out['selective'] != out['global']:
                    seen.add('on')
                    self.assertEqual(out['selective'], out['all'])
                    self.assertEqual(out['flipped'], out['reverse'])
                else:
                    seen.add('off')
                    self.assertEqual(out['flipped'], out['global'])
        self.assertEqual(seen, {'on', 'off'})

    def test_sealed_sample_rejection_and_grade_subset_before_fit(self):
        x, z = history(1), history(2)
        with self.assertRaises(ValueError):
            dp.fit([('A', [[x, 1, 1]])], arm='prior')
        blocks = [('fit', [[x, 1, 0], [z, 0, None]]), ('cal', [[z, 1, 1]])]
        self.assertEqual(dp.fit(blocks, 2, 'prior')['prior']['AAA'], 1/3)
        self.assertEqual(dp.fit(blocks, 1, 'prior')['prior']['AAA'], .5)
        # Paired forecasts must include an ungraded partner, then score only
        # the known grade. A grade change may affect scoring, never the inputs.
        cal = [('cal', [[x, 1, 0], [z, 0, None]])]
        seen = []
        def observe(xs, model, arm):
            seen.append(xs)
            return [.2, .7]
        with patch.object(train, 'read', return_value=({}, cal)), \
                patch.object(train, 'fit', return_value={}), \
                patch.object(train, 'forecast', side_effect=observe):
            a = train.train('synthetic')['calibration']
            cal[0][1][0][2] = 1
            b = train.train('synthetic')['calibration']
        self.assertTrue(seen and all(xs == [x, z] for xs in seen))
        self.assertEqual(a['1'], b['1'])
        self.assertEqual(a['2']['n'], 1)
        self.assertAlmostEqual(a['2']['scores']['rich'], .04)
        self.assertAlmostEqual(b['2']['scores']['rich'], .64)

    @skipUnless(find_spec('numpy'), 'only model fitting requires NumPy')
    def test_calibration_does_not_refit_or_use_other_endpoint(self):
        fitted = [('fit', [[history(i), i % 2, int(i % 3 == 0)]]) for i in range(21)]
        cal = [('cal', [[history(i), i % 2, int(i % 3 == 0)]]) for i in range(21, 30)]
        a = dp.fit(fitted+cal, 1)
        flipped = [('cal', [[r[0], 1-r[1], None] for r in group]) for _, group in cal]
        b = dp.fit(fitted+flipped, 1)
        for k in (*dp.SINGLES, 'prior'):
            self.assertEqual(a[k], b[k])
        self.assertEqual(a['rich'], dp.fit(fitted, 1, 'rich')['rich'])
        with self.assertRaises(ValueError):
            dp.fit(fitted, 1, 'global')

    @skipUnless(find_spec('numpy'), 'panel imports the NumPy inference module')
    def test_test_panel_keeps_ungraded_partner_without_using_grades(self):
        from research.round50.evaluate import panel
        path = Path(__file__).resolve().parents[1]/'research/round50/lock.json'
        model = json.loads(path.read_bytes())['models']['2']
        xs = [history(1), history(3)]
        # The singleton has no correction. Dropping the missing-grade member
        # before prediction would incorrectly turn the scored row into one.
        paired = dp.forecast(xs, model, 'all')[0]
        self.assertNotEqual(paired, dp.forecast(xs[:1], model, 'all')[0])
        for y in (0, 1):
            rows = [('A', [[xs[0], 1, y], [xs[1], 0, None]])]
            report, scores, _, _ = panel(rows, model, 2)
            self.assertEqual(report['n'], 1)
            self.assertEqual(scores['all'], [(paired-y)**2])
