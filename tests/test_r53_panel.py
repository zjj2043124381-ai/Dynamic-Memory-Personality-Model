"""No external labels needed to exercise the R53 matched arms."""
from importlib.util import find_spec
import json
from pathlib import Path
from random import Random
from statistics import fmean
from unittest import TestCase, skipUnless
from unittest.mock import patch

from dmpm import course_memory as m
from research.round53 import cost


def synthetic(seed):
    rng = Random(seed)
    out = []
    for i in range(60):
        p = (i%5+1)/25
        bits = [int(rng.random()<p) for _ in range(49)]
        bits[0] = 1
        out.append([bits,[int(any(bits[j:j+7])) for j in range(21,49,7)]])
    return out


@skipUnless(find_spec('numpy') and find_spec('psutil'),'numerical panel')
class TestMatched(TestCase):
    @classmethod
    def setUpClass(cls):
        from research.round53 import evaluate
        cls.evaluate = evaluate
        cls.model = json.loads(cost.PARAMS.read_bytes())['models']['1']

    def test_worker_matches_panel(self):
        rows = synthetic(1)
        l,f,t,ids = self.evaluate.one_course(rows,self.model)
        self.assertTrue(ids)
        for arm in m.ARMS:
            self.assertEqual([fmean(v) for v in zip(*l[arm])],cost.score([['A',rows]],self.model,arm))
            if arm in m.CORRECTIONS:
                self.assertEqual(sum(v>0 for v in f[arm][0]),len(ids))
        self.assertEqual(l['base'][1:],l['reset'][1:])

    def test_detection_of_outcome_drift(self):
        rows = synthetic(2)
        rows[0][1][3] ^= 1
        with self.assertRaises(ValueError):
            self.evaluate.one_course(rows,self.model)

    def test_empty_or_nonempty_comparison(self):
        self.assertIsNone(self.evaluate.paired([],[]))
        row = self.evaluate.paired([0,0,.5],[.25,0,0])
        self.assertEqual((row['better'],row['worse'],row['tail']),(1,1,.5))

    def test_complete_synthetic_analysis(self):
        groups = [[k,synthetic(j)] for j,k in enumerate('ABCD')]
        with patch.object(self.evaluate.source,'read',return_value=({},groups)), patch.object(
                cost,'verify',return_value=dict.fromkeys(m.ARMS[1:],False)):
            result = self.evaluate.analyze(None,{})
        self.assertEqual(result['passed'],0)
        self.assertEqual(len(result['conditions']),len(m.ARMS)-1)
        self.assertEqual(result['release'],'BLOCKED')
        self.assertLessEqual(result['selected'],60)

    def test_no_fabricated_zero_correctness(self):
        self.assertEqual(self.evaluate.summarize({}),{})
        out = self.evaluate.summarize({'up':[(1.,1,.001,'A')]})
        self.assertFalse(out['up']['calibrated'])
