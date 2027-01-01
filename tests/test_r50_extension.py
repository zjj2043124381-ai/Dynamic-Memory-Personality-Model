"""Adversarial checks of the exploratory brake and scored conditional sample."""
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

if find_spec('numpy') is None or find_spec('psutil') is None:
    raise unittest.SkipTest('R50 numerical integration needs NumPy and psutil')

from dmpm.dual_envelope import excess
from dmpm.dose_policy import forecast
from research.round50 import evaluate, extension


class ExtensionTests(unittest.TestCase):
    def test_symmetric_ceiling(self):
        for old, recent in ((7, 0), (0, 7), (4, 4)):
            x = ['AAA', 19, 1., [old]*12+[recent]*2]
            for j in range(1, 100):
                p = j/100
                value = extension.reduce_extreme(x, p, True)
                wide = extension.reduce_extreme(x, p, False)
                self.assertIn(value, (p, wide))
                self.assertLessEqual(excess(value, p), .00157521+1e-14)
                self.assertLessEqual(excess(wide, p), .00157521+1e-14)
                self.assertLessEqual(abs(wide-.5), abs(p-.5))
                trigger = (j <= 20 or j >= 80) and (p-.5)*(recent-old) > 0
                self.assertEqual(value != p, trigger)

    def test_grade_filter_is_after_forecast(self):
        model = json.loads(Path(evaluate.PARAMS).read_bytes())['models']['2']
        x = ['AAA', 19, 1., [7]*12+[0, 0]]
        y = ['AAA', 19, .5, [1]*12+[7, 3]]
        groups = [['A', [[x, 1, 1], [y, 0, None]]], ['B', [[y, 1, 0]]]]
        report, scores, banks, blocks = evaluate.panel(groups, model, 2)
        self.assertEqual((report['n'], banks, blocks), (2, ['A', 'B'], [0, 1]))
        for k in scores:
            a = forecast([x, y], model, k)[0]
            b = forecast([y], model, k)[0]
            self.assertEqual(scores[k], [(a-1)**2, b**2])
        self.assertNotEqual(scores['high'][0], scores['equal'][0])
        self.assertEqual(scores['high'][1], scores['equal'][1])

    def test_unequal_reversal_must_fail(self):
        with self.assertRaises(ValueError):
            evaluate.direction(dict(equal=[.5], low=[.505], low_rev=[.496]), 'low', [.1], [0])
        with self.assertRaises(ValueError):
            evaluate.direction(dict(equal=[.5], low=[.6], low_rev=[.4]), 'low', [.1], [0])
