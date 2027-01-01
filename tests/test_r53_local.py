"""Counterfactual feedback, replay and directional coverage tests."""
from importlib.util import find_spec
import json
from pathlib import Path
from unittest import TestCase,skipUnless


@skipUnless(find_spec('psutil'),'billing workers')
class LocalTests(TestCase):
    @classmethod
    def setUpClass(cls):
        from research.round53 import local
        cls.m = local

    def test_shrink_and_duplicate(self):
        e = self.m.estimate
        self.assertEqual(e(0.,0.,4.),0.)
        self.assertEqual(e(-55.,1.,.5),-.2)
        self.assertLess(e(.01,.5,.5),e(.03,1.5,.5))

    def test_leave_out(self):
        a = list(self.m.memories([(1,1,1),(0,1,0)]))
        # For row zero the only other eligible active peer disappeared.
        self.assertAlmostEqual(a[0][0],.35*.8+.65/3)
        self.assertAlmostEqual(a[1][0],.35*.4+.65*.5)

    def test_late_and_delayed(self):
        for a in self.m.NEW:
            state = self.m.RelativeSkill(a)
            with self.assertRaises(ValueError):
                state.predict([[0]*22])
            xs = [[1]*21,[0]*20+[1],[1]+[0]*20]
            p = state.predict(xs)
            self.assertEqual(p,self.m.RelativeSkill('static').predict(xs))
            self.assertFalse(state.moves)
            with self.assertRaises(ValueError):
                state.predict([[1]*28])
            with self.assertRaises(ValueError):
                state.predict([[1]*28]*3)

    def test_first_control_and_cash(self):
        from random import Random
        rng = Random(3331)
        xs = [[int(rng.random() < .15) for _ in range(42)] for i in range(128)]
        s,r,h = [self.m.RelativeSkill(a) for a in ('static','guard','hash')]
        for j in range(4):
            seen = [x[:21+7*j] for x in xs]
            base,a,b = [f.predict(seen) for f in (s,r,h)]
            self.assertEqual(sorted(r.moves.values()),sorted(h.moves.values()))
            self.assertLessEqual(len(r.moves),len(xs)//4)
            for i,p in enumerate(a):
                self.assertAlmostEqual(p,base[i]+r.moves.get(i,0.))
            if j==0:
                self.assertEqual(a,base)
                self.assertEqual(b,base)


class ArchivedTests(TestCase):
    def test_release_and_risk(self):
        base = Path(__file__).resolve().parents[1]/'research'/'round53'
        def load(name):
            result = json.loads((base/name).read_bytes())
            self.assertEqual((result['status'],result['release']),('PARTIAL','BLOCKED'))
            return result
        raw = load('results.json')
        bill = load('budget.json')
        panel = load('local.json')
        self.assertEqual(raw['passed'],sum(all(g.values()) for g in raw['conditions'].values()))
        self.assertEqual(raw['selected'],sum(g['selected'] for g in raw['courses'].values()))
        for a,stats in raw['methods'].items():
            self.assertAlmostEqual(stats['charged'],stats['mean']+sum(stats['moves'])*.000025/
                                   (4*bill['test']['counts']['scored']))
            if a in panel['methods']:
                self.assertEqual(bill['scores'][a],panel['ledger']['scores'][a])
        for run in (bill,panel['ledger']):
            for phase in ('serve','full'):
                for record in run[phase]['arms'].values():
                    self.assertEqual([0,1,2],[row['trial'] for row in record['runs']])
