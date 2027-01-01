"""R48 C-only synthetic release and order controls. No human packet needed."""
from importlib.util import find_spec
import unittest

if find_spec("numpy") is None:
    raise unittest.SkipTest("R48 recency checks require NumPy")

from dmpm.safe_strength import predict
from research.round48.recency import ARMS, _votes, _write, score, stress


class RecencyTests(unittest.TestCase):
    def test_only_release_days_decay_all_topics(self):
        c = [[0, 0, 1], [1, 0, 1], [2, 0, 1]]
        d = [[3, 1, 0]]
        fit = [.5, .5]
        stats = {}
        _write(stats, _votes(c, fit)["step"], .5)
        _write(stats, _votes(d, fit)["step"], .5)
        self.assertEqual(stats, {0: [.75, 1.5], 1: [-.5, 1.], None: [.25, 2.5]})
        a, b = [], []
        score([[[], c], [[], d], [[[0, 0]], []]], fit, trace=a)
        score([[[], c], [[[0, 0]], []], [[[0, 1]], []], [[], d],
               [[[0, 1]], []]], fit, trace=b)
        self.assertEqual(b[0], b[1])
        self.assertEqual(a[-1], b[-1])
        self.assertNotEqual(b[0], b[-1])

    def test_no_label_or_same_day_context_leak(self):
        warm = [[], [[j, 0, 1] for j in range(3)]]
        a, b = [], []
        for y, trace in enumerate([a, b]):
            score([warm, [[[0, y]], [[3, 0, y]]], [[[0, 1-y]], []]], [.5], trace=trace)
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
        with self.assertRaises(ValueError):
            score([[[[0, 1]], warm[1]]], [.5])

    def test_no_decay_step_recovers_locked_predictions(self):
        fit = [.45, .7]
        h = [[[], [[j, 0, int(j % 3 == 0)] for j in range(24)]],
             [[[0, 1], [1, 1]], [[30, 1, 1]]*30], [[[1, 0]], []]]
        prior, rows = score(h, fit)
        self.assertAlmostEqual(prior, predict(h, "item", fit))
        for rule in ("switch", "flat"):
            self.assertAlmostEqual(rows["step", 1., rule][0], predict(h, rule, fit))

    def test_sources_vote_again_on_another_day(self):
        c = [[0, 0, 1], [0, 0, 1], [0, 0, 0], [1, 1, 0]]
        votes = _votes(c, [.5, .5])
        self.assertEqual(votes["source_day"], [(0, 1/6), (1, -.5)])
        stats = {}
        for _ in range(2):
            _write(stats, votes["source_day"], .875)
        self.assertEqual(stats[None][1], 3.75)

    def test_reversal_and_burst_have_distinct_controls(self):
        rows = stress()
        self.assertEqual(len(rows), len(ARMS))
        for row in rows:
            if row["rho"] == 1:
                self.assertEqual(row["fall"], row["rise"])
            else:
                self.assertLess(row["fall"], .5)
                self.assertGreater(row["rise"], .5)
                self.assertLess(row["continuation"], .25)
                self.assertGreater(row["reversal"], .25)
            if row["unit"] == "source_day":
                self.assertEqual(row["balanced"], row["concentrated"])
            else:
                self.assertLess(row["balanced"], .5)
                self.assertGreater(row["concentrated"], .5)


if __name__ == "__main__":
    unittest.main()
