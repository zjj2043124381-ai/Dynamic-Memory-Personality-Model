"""Cross-check panel recursion against the independent immutable event engine."""
from unittest import TestCase, skipIf

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import self_report as s
    from dmpm.plasticity import Episode, State, Rule


@skipIf(np is None, "requires numpy")
class ReportTests(TestCase):
    rows = [(0.,0.),(.1,1.),(.5,.25),(2.,.75),(7.,.8),(7.5,.5),(8.,.4)]

    def test_independent_replay_for_each_intervention(self):
        for k, mode in enumerate(s.RULES[:4]):
            model = State("anonymous")
            for i, (day,y) in enumerate(self.rows):
                cues = (f"d{int(day)%7}", f"h{int(day*6)%6}")
                event = Episode("anonymous", str(i), day, day, cues, 2*y-1)
                model = model.observe([event], Rule(mode=mode))
                if i:
                    _, w = s.trajectory(self.rows[:i+1], day)
                    np.testing.assert_allclose(w[k], [t.strength for t in model.traces],
                                               rtol=0, atol=1e-12)

    def test_frozen_never_writes_post_lock(self):
        r = self.rows[:4] + [(t,1-y) for t,y in self.rows[4:]]
        a, _ = s.trajectory(self.rows, 7, True)
        b, _ = s.trajectory(r, 7, True)
        self.assertEqual(a,b)
        x, _ = s.trajectory(self.rows, 7)
        z, _ = s.trajectory(r, 7)
        self.assertEqual(x[0], z[0])
        self.assertNotEqual(x[1], z[1])
        self.assertTrue(all(0 <= v <= 1 for _, p in x for v in p.values()))

    def test_prefixes_without_future_observations(self):
        full, _ = s.trajectory(self.rows, 7)
        for i, point in full:
            limited, _ = s.trajectory(self.rows[:i+1], 7)
            self.assertEqual(point, limited[-1][1])

    def test_missing_and_invalid(self):
        for seq in [[], list(reversed(self.rows)), self.rows + [(8.,.5)],
                    self.rows + [(9.,float("nan"))]]:
            with self.assertRaises(ValueError):
                s.trajectory(seq, 7)
        with self.assertRaises(ValueError):
            s.report([self.rows], 7)
        x = s.report([self.rows, self.rows[:5], self.rows[:4]], 7, draws=20)
        self.assertEqual((x["people"],x["reports"]),(2,4))
        self.assertAlmostEqual(x["versus_full"]["read"]["gain"],
                               x["mse"]["read"]-x["mse"]["full"])
