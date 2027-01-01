"""Synthetic checks of paired completions, without individual study records."""
from itertools import product
from statistics import fmean
from unittest import TestCase

from research.round54 import attrition as a


def wave(y, dose=0., half=.5, logit=.5):
    return dict(base=.5, half=half, logit=logit, dynamic=.5+dose, shadow=.5+dose), y


class FrozenCompletion(TestCase):
    def test_identical_unknown_and_all_fees(self):
        path = [wave(None), wave(None, .004), wave(None, -.004)]
        lo, hi = a.gaps(path, 'shadow', 'base')
        self.assertAlmostEqual(lo, -2*.003959/3)
        self.assertAlmostEqual(hi, 2*.004041/3)
        self.assertEqual(a.gaps([wave(None)]*3, 'dynamic', 'half'), (0., 0.))
        with self.assertRaises(ValueError):
            a.gaps(path[:2], 'shadow', 'base')

    def test_first_adverse_count_and_known_outcome(self):
        # One observed benefit plus two missing moves in opposite directions.
        cases = [[wave(0), wave(1, .004), wave(None, .004)],
                 [wave(1), wave(None, -.004), wave(None)]]
        result = a.analyze(cases)
        self.assertEqual((result['missing_up'], result['missing_down']), (1, 1))
        self.assertEqual(result['first_adverse_count_losing'], 2)
        self.assertEqual(result['harmed'], [0, 2])
        self.assertEqual(result['improved'], [0, 2])
        self.assertAlmostEqual(result['shadow_minus_base']['low'], -.003959/2)
        self.assertIsNone(a.analyze([[wave(None)]*3])['first_adverse_count_losing'])

    def test_fractional_tail_matches_joint_enumeration(self):
        # Twenty-one pupils have 1.05 pupil masses in their upper 5%.
        paths = [[wave(1)]*3 for _ in range(19)]
        for h in (.6, .9):
            paths.append([wave(1), wave(None, .004, half=h), wave(0, half=.05)])
        values = []
        for y1, y2 in product((0, 1), repeat=2):
            losses = [0.]*19
            for path, y in zip(paths[-2:], (y1, y2), strict=True):
                actual = [(.504-y)**2-(path[1][0]['half']-y)**2+.000025, .25-.05**2, 0.]
                losses.append(fmean(actual))
            top = sorted(losses, reverse=True)
            values.append((20*top[0]+top[1])/21)
        minimum = a.analyze(paths)['paired_cvar05_min']['shadow-half']
        self.assertAlmostEqual(minimum, min(values))

    def test_missing_feedback_stays_missing_during_completion(self):
        model = dict(recent=[0., 0.], slow=[0., 0.], decay=[0., 0.], window=[0., 0.],
                     logit=[0.]*8, heads=[[[0., 0.], [.001, 0.]]]*15)
        path = a.trajectory(model, [.7, .8, None, .9])
        self.assertEqual([p['shadow'] for p, _ in path], [.5, .504, .5])
        self.assertAlmostEqual(a.gaps(path, 'shadow', 'base')[0], -.003959/3)
        self.assertAlmostEqual(a.gaps(path, 'shadow', 'base')[1], .004041/3)
        wrong = a.trajectory(model, [.7, .3, .8, .9])
        self.assertEqual([p['dynamic'] for p, _ in wrong], [.504]*3)
        self.assertEqual([p['shadow'] for p, _ in wrong], [.5]*3)
