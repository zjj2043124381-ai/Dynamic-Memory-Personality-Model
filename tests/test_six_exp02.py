import json
import unittest
from unittest.mock import patch

from six_rounds import exp02


class RiskTests(unittest.TestCase):
    def test_upper_tail_and_rounding(self):
        self.assertEqual(exp02.worst10(list(range(1, 21))), 19.5)
        self.assertEqual(exp02.worst10([-5] * 9 + [4, 8]), 6)

    def test_service_includes_harm_and_ties(self):
        base = {i: (5, 0) for i in range(4)}
        rows = {0: (6, 1), 1: (4, 8), 2: (5, 0), 3: (5, 3)}
        out = exp02.summarize(rows, base)
        self.assertEqual(out["worst10_mean_loss"], 6)
        self.assertEqual((out["helped"], out["harmed"], out["served"]), (1, 1, 3))
        self.assertEqual(out["service_coverage"], .75)
        self.assertEqual(out["opportunity_coverage"], 12 / 32)

    def test_pair_before_sorting(self):
        treated = {"a": (9, 1), "b": (1, 1)}
        ref = {"b": (9, 0), "a": (1, 0)}
        pair = exp02.paired(treated, ref, 31)
        self.assertEqual(pair["mean"], 0)
        self.assertEqual(pair["worst10_mean"], 8)
        self.assertEqual(pair["harmed"], 1)
        with self.assertRaises(ValueError):
            exp02.paired(treated, {"b": (9, 0), "c": (1, 0)}, 31)

    def test_stop_charges_trigger_and_ignores_future(self):
        def stream():
            yield -.01
            yield -.02
            self.fail("Looked past stopping time")

        self.assertEqual(exp02.reads(.1, stream(), .1, .01), 0)
        self.assertEqual(exp02.reads(.2, stream(), .1, .01), 2)
        self.assertEqual(exp02.reads(.2, [1] * 8 + [-1], .1, .01), 8)
        p = exp02.Person(.2, .5, (.2, -.6) + (1,) * 6, (-.01, -.02) + (1,) * 6)
        loss, count = exp02.score({"p": p}, .1, .01)["p"]
        self.assertEqual(count, 2)
        self.assertAlmostEqual(loss, .505)

    def test_disjoint_ids_and_frozen_fit(self):
        train = exp02.cohort("train", "A")
        ids = set(train)
        for g in "ABCD":
            test = exp02.cohort("test", g)
            self.assertTrue(ids.isdisjoint(test))
            ids.update(test)
        self.assertEqual(len(ids), 900)
        with patch.object(exp02, "fit", wraps=exp02.fit) as fit:
            out = exp02.run()
            fit.assert_called_once_with(train)
        self.assertEqual(out, exp02.run())
        json.dumps(out, allow_nan=False)
        for result in out["results"].values():
            arms = result["arms"]
            self.assertEqual(arms["no_memory"]["served"], 0)
            self.assertEqual(arms["full_read"]["served"], 180)
            self.assertEqual(arms["full_read"]["mean_reads"], 8)
            self.assertLess(arms["dynamic"]["mean_reads"], arms["static_gate"]["mean_reads"])
            self.assertEqual(arms["dynamic"]["served"], arms["static_gate"]["served"])


if __name__ == "__main__":
    unittest.main()
