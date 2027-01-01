"""Checks of the independent replay with synthetic ranks only."""
from collections import Counter, defaultdict
from importlib.util import find_spec
import json
from pathlib import Path
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import patch

from research.round54 import independent as audit


def paths(lock, row):
    return list(audit._trajectory(lock['models']['1'], row, Counter(),
                                  defaultdict(list), defaultdict(list), {-1:set(), 1:set()}, 0))


class TestReplay(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock = json.loads(Path(audit.__file__).with_name('lock.json').read_bytes())

    def test_centered_ties_and_missing(self):
        self.assertEqual(audit._ranks([3, None, 7, 3, 4]), [.25, None, .875, .25, .625])
        self.assertEqual(audit._ranks([None, 50]), [None, .5])

    def test_fractional_tail_mass(self):
        self.assertAlmostEqual(audit._tail([.1]*28+[.5, .8]), (.8+.25)/1.5)
        self.assertEqual(audit._tail([.5]*20), .5)

    def test_joint_feasibility_equivalence(self):
        for a, b in ((.01, .99), (.47, .48), (.02, .02), (.97, .98)):
            lo, hi = audit._range(a, b, 25e-6)
            for k in range(1001):
                p = k/1000
                loss = max((p-y)**2-(q-y)**2 for y in [0, 1] for q in (a, b))
                self.assertEqual(lo < p < hi, loss+25e-6 < .008)

    def test_gap_can_only_restart_fresh(self):
        path = paths(self.lock, [.8, None, .8, .8])
        self.assertEqual(abs(path[0][1]['dynamic']), 1)
        self.assertFalse(any(path[1][1].values()))
        self.assertEqual(path[2][1]['dynamic'], 0)
        self.assertEqual(path[2][1]['persist'], 0)
        self.assertEqual(abs(path[2][1]['fresh']), 1)

    def test_future_label_changes_no_action(self):
        x = paths(self.lock, [.28, .72, .71, None])
        y = paths(self.lock, [.28, .72, .71, .91])
        self.assertEqual([p[:2] for p in x], [p[:2] for p in y])

    def test_lock_drift_rejected_before_data_access(self):
        with self.assertRaisesRegex(ValueError, 'coefficient lock'):
            audit.run(None, dict(self.lock, status='PASS'), {})

    @skipUnless(find_spec('numpy'), 'numerical panel')
    def test_independent_panel_rejects_tampering(self):
        from research.round54 import evaluate
        rng = Random(5491)
        rows = [(i % 6, [rng.random()]+[rng.choice((None, rng.random(), rng.random()))
                                       for _ in range(3)]) for i in range(240)]
        meta = {'stage': 'test'}
        with patch.object(evaluate, 'read', return_value=(meta, rows)), patch.object(
             evaluate.cost, 'verify', return_value=dict.fromkeys(audit._REFS, False)):
            report = evaluate.analyze(None, self.lock, None)
        with patch.object(audit, '_load', return_value=(meta, rows)):
            audit.run(None, self.lock, report)
            report['versus']['base']['bounds']['paired']['estimate'] += 1e-5
            with self.assertRaisesRegex(ValueError, 'base.paired'):
                audit.run(None, self.lock, report)
