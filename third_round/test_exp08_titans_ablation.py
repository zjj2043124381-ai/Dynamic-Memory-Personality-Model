import unittest
from pathlib import Path
import tempfile

import exp08_titans_ablation as m


class TestExp08(unittest.TestCase):
    def test_each_arm_same_length(self):
        xs = [0.0, 0.0, 1.0, 1.0]
        for fn in m.ARMS.values():
            self.assertEqual(len(fn(xs)), len(xs))

    def test_titans_terms_differ_from_ema_on_switch(self):
        xs = m._series("switch")
        self.assertNotEqual(m.titans(xs), m.ema(xs))

    def test_compressive_is_not_gradient_update(self):
        xs = m._series("reversal")
        self.assertNotEqual(m.compressive(xs), m.fwp(xs))

    def test_replay_is_deterministic(self):
        self.assertEqual(m.run(7), m.run(7))
        self.assertNotEqual(m.run(7)["result_hash"], m.run(8)["result_hash"])

    def test_status_and_rows(self):
        report = m.run()
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(len(report["scenarios"]), 20)
        self.assertTrue(all(row["cost_units"] == 16 for row in report["scenarios"]))

    def test_write_report(self):
        with tempfile.TemporaryDirectory() as d:
            report = m.write_report(Path(d))
            self.assertTrue((Path(d) / "summary.json").exists())
            self.assertTrue((Path(d) / "ablation.csv").exists())
            self.assertEqual(report["result_hash"], m.run()["result_hash"])


if __name__ == "__main__":
    unittest.main()
