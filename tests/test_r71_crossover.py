"""R71 hybrid worker and gate identity."""
import unittest
from unittest.mock import patch
from research.round71 import crossover as x


class Crossover(unittest.TestCase):
    def test_exact_arity(self):
        self.assertEqual(len(x.ARMS), 9)
        self.assertEqual(tuple(k for k in x.ARMS if k != "legacy"), x.fused.ARMS)
        self.assertEqual(x.ARMS[5], "legacy")

    def test_different_twin(self):
        a = {"arm": "reserve"}
        self.assertEqual(x.subset({"legacy": a, "reserve": dict(a)}, "legacy"), a)
        with self.assertRaises(ValueError):
            x.subset({"legacy": a, "reserve": dict(a, extra=1)}, "legacy")

    def test_refuses_distinct_training(self):
        with patch.object(x.fused, "fit", return_value={"reserve": 1}), \
                patch.object(x.reserve, "fit", return_value=2):
            with self.assertRaises(ValueError):
                x.fit(None)

    def test_cost_cannot_upgrade_predictions(self):
        def sample():
            return dict(three_anchor_breaches=1, prior_joint=False, joint=False,
                        strict_implementation_pass=True)
        rows = {k: sample() for k in x.study.SEEDS}
        data = x.aggregate(rows)
        self.assertTrue(data["implementation_pass"])
        self.assertFalse(data["joint"])
        rows["KOR"]["joint"] = True
        with self.assertRaises(ValueError):
            x.aggregate(rows)
        del rows["KOR"]
        with self.assertRaises(ValueError):
            x.aggregate(rows)

    def test_equal_losses_insufficient(self):
        # Same loss under y=0.5 would not imply equal outputs.
        data = {"rows": [[0, 0, 0, [], [[1, 0]]]], "counts": {"forecasts": 1}}
        with patch.object(x.fused, "compile_model"), patch.object(x.reserve, "compile_model"), \
                patch.object(x.fused, "forecasts", return_value=[0.5]), \
                patch.object(x.reserve, "forecasts", return_value=[0.5000000000000001]):
            with self.assertRaises(ValueError):
                x.exact(data, None)
