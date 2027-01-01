"""No external files. Frozen R54 support, clocks, prices and parity."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from math import isfinite
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from dmpm import reset_memory as m, stop_memory as s
from research.round54 import source

HERE = Path(__file__).resolve().parents[1]/'research'/'round54'


def archive(name):
    return json.loads((HERE/(name+'.json')).read_bytes())


class DataBoundaries(TestCase):
    def test_ties_midpoint_missing_and_ragged(self):
        rows = [[1, 5], [1, None], [3, 5], [4, None]]
        self.assertEqual(source.ranks(rows), [[.25, .5], [.25, None], [.625, .5], [.875, None]])
        for invalid in ([[1], [2, 3]], [[None]], [[float('nan')]], [[float('inf')]]):
            with self.assertRaises(ValueError):
                source.ranks(invalid)

    def test_no_lookahead_in_ranks_or_predictions(self):
        old = [[1, 3, 3, 4], [2, 3, 2, None], [3, 4, 1, 0]]
        new = deepcopy(old)
        new[1][2:] = [10, 5]
        model = archive('lock')['models']['1']
        model.update(archive('feedback')['calibration'])
        for x, y in zip(source.ranks(old), source.ranks(new), strict=True):
            self.assertEqual(x[:2], y[:2])
            for k in s.ARMS:
                self.assertEqual(s.stream(x, k, model)[:2], s.stream(y, k, model)[:2])
            for k in m.ARMS:
                self.assertEqual(m.stream(x, k, model)[:2], m.stream(y, k, model)[:2])

    def test_pinned_source_and_existing_packet(self):
        with TemporaryDirectory() as tmp:
            csv = Path(tmp)/'mock'
            csv.write_bytes(b'a,b\n1,2\n')
            self.assertEqual(list(source.load(csv, sha256(csv.read_bytes()).hexdigest())),
                             [{'a': '1', 'b': '2'}])
            for fn in (source.external, source.development):
                with self.assertRaises(ValueError):
                    fn(csv, Path(tmp)/'data')
            dest = Path(tmp)/'data'
            result = source.packet(dest, 'dev', 'digest', [[1, None]], {'n': 1})
            self.assertEqual(result['sha256'], sha256((dest/'blocks').read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                source.packet(dest, 'dev', 'digest', [], {})

    def test_gaps_affect_decay_and_disable_actions(self):
        fast, slow, decay, pair, gap = m.features([0., None, 1., None])
        self.assertEqual((fast, slow, pair, gap), (.5, 0., 0., 1))
        self.assertAlmostEqual(decay, .3)
        self.assertEqual([y for _, y in m.examples([[.5, None, .5, .1]])], [1, 0])
        for invalid in ([], [None], [1.01], [-.1], [float('nan')]):
            with self.assertRaises(ValueError):
                m.features(invalid)

    def test_ledger_status_and_enrollment(self):
        v = archive('results')
        self.assertEqual((v['scored'], v['complete'], v['systems']), (4310, 2668, 42))
        self.assertEqual(v['events']['initial'], v['roster']['counts']['roster'])
        self.assertEqual(v['events']['retained_helpful']+v['events']['retained_harmful'], 1569)
        self.assertEqual(len(v['versus']), 10)
        self.assertFalse(any(a['joint_pass'] for a in v['versus'].values()))
        self.assertEqual(v['versus']['reset']['bounds']['tail'], {'estimate': 0., 'upper': 1.})
        for file in HERE.glob('*.json'):
            result = archive(file.stem)
            self.assertEqual((result['status'], result['release']), ('PARTIAL', 'BLOCKED'))

    def test_short_histories_pay_even_without_a_future_label(self):
        d = archive('results')
        self.assertEqual(d['arms']['dynamic']['zero_label_actions'], 1561)
        self.assertEqual(d['events']['unobserved_moves'], 2161)
        x = archive('exits')['versus_reset']
        d_raw = d['arms']['reset']['raw']['mean']-d['arms']['dynamic']['raw']['mean']
        self.assertAlmostEqual(x['raw_gain'], d_raw)
        self.assertAlmostEqual(-d_raw+x['extra_price_weight']*m.FEE, x['net_loss'])
        self.assertLess(x['break_even_fee'], m.FEE)


class Controls(TestCase):
    def test_streaming_equivalence_with_missing_inputs(self):
        rng = Random(54011)
        model = archive('lock')['models']['1']
        for _ in range(84):
            row = [rng.random()] + [rng.choice([None, rng.random(), .5]) for i in range(6)]
            for arm in s.COMMON:
                subset = s.subset(model, arm)
                expected = m.stream(row, arm, subset)
                actual = s.stream(row, arm, subset)
                for (p, a), (q, b) in zip(expected, actual, strict=True):
                    self.assertEqual(a, b)
                    self.assertTrue(isfinite(q))
                    self.assertAlmostEqual(p, q, places=12)

    def test_fit_is_isolated_per_worker(self):
        if not find_spec('numpy'):
            self.skipTest('requires NumPy')
        d = dict(fit=[[.22, .2, .1], [.49, .85, .5], [.76, None, .8], [.63, .35, .29]],
                 cal=[[.49, .49, None], [.49, .49, .05], [.1, None, .8]])
        locked = s.fit(d)
        for k in s.ARMS:
            self.assertEqual(s.fit(d, k), s.subset(locked, k))
        for k in s.HEADS:
            self.assertTrue(all(g >= 0 and h >= 0 and n >= 0 for g, h, n in locked[k]))
        self.assertNotIn('heads', s.subset(locked, 'base'))

    def test_invalid_decision_and_contradictory_arms(self):
        model = archive('lock')['models']['1']
        for mode in ('any', 'all'):
            with self.assertRaises(ValueError):
                s.stream([.2, .5], mode, model)
        with self.assertRaises(ValueError):
            m.decide('dynamic', model, [.4], 2)
        with self.assertRaises(ValueError):
            s.sign_value({'heads': [[[.1, 0], [.1, 0]]]*15}, .6, .0)

    def test_status_of_observable_and_counterfactual_sets(self):
        f = archive('feedback')
        self.assertEqual(f['paths']['all_four_paths_equal'], f['paths']['total'])
        self.assertEqual(sum(f['dual_support']), 2024)
        self.assertEqual(f['agree_selection']['events']['retained'], 976)
        self.assertGreater(f['arms']['agree']['unsafe_fallbacks'], 0)
        self.assertGreater(f['versus']['agree']['reset']['bounds']['mean']['upper'], 0)
        self.assertTrue(f['post_hoc'])
