import json
import math
import random
import unittest

from six_rounds import exp09 as e


class TestTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = e.run()

    def test_replay(self):
        encoded = json.dumps(self.report, allow_nan=False)
        self.assertEqual(json.loads(encoded), e.run())

    def test_strict_cutoff_and_empty_history(self):
        prior = [0.25, 0.75]
        self.assertEqual(e.offset([], prior), 0)
        past = [e.Event(e.HISTORY - 1, 0, 1)]
        self.assertAlmostEqual(e.offset(past, prior), 0.75 / 5)
        for t in (e.HISTORY, e.HISTORY + 1):
            with self.assertRaises(ValueError):
                e.offset([e.Event(t, 1, 0)] + past, prior)
        self.assertAlmostEqual(e.loss(past, prior, 0), -math.log(0.25))

    def test_paired_intervals(self):
        self.assertEqual(e.paired([1, 9], [0, 8]), [1, 1, 1])
        self.assertEqual(e.paired([1, 3], [1, 1]), [1, -0.96, 2.96])
        with self.assertRaises(ValueError):
            e.paired([1, 2, 3], [1, 2])

    def test_common_randomness(self):
        low, high = [e.block(random.Random(711), 16, 100, z, 0.04) for z in (-1, 1)]
        self.assertEqual([r[:2] for r in low], [r[:2] for r in high])
        self.assertTrue(all(a.y <= b.y for a, b in zip(low, high)))
        self.assertNotEqual(low, high)

    def test_controls_and_reset(self):
        short = self.report["B_stable_or_temporary"]
        gains = short["gain_vs_no_history"]
        self.assertGreater(gains["own"][1], 0)
        for key in ("mismatch", "cross_sample"):
            self.assertLess(gains[key][2], 0)
            self.assertGreater(short["own_gain_vs_wrong_history"][key][1], 0)
        for key in ("B_reset_before_transfer", "C_temporary_reset_after_B"):
            self.assertLess(self.report[key]["gain_vs_no_history"]["own"][2], 0)
        self.assertGreater(self.report["C_stable"]["gain_vs_no_history"]["own"][1], 0)
        self.assertGreater(self.report["C_own_gain_stable_minus_temporary"][1], 0)


if __name__ == "__main__":
    unittest.main()
