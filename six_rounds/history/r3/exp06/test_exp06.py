import json
import unittest
from pathlib import Path

import run_exp06


class Exp06Tests(unittest.TestCase):
    def test_deterministic(self):
        a = run_exp06.run(20270120)
        b = run_exp06.run(20270120)
        self.assertEqual(a, b)

    def test_all_policies_and_metrics(self):
        out = run_exp06.run(20270120, n=120)
        self.assertEqual(set(out["policies"]), {"retain", "delete", "freeze", "local_downweight", "recover_probe"})
        for metrics in out["policies"].values():
            self.assertIn("net_benefit", metrics)
            self.assertGreaterEqual(metrics["reads"], 0)

    def test_report_status(self):
        run_exp06.main()
        report = json.loads(Path("report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["evidence"], "synthetic_only")
        self.assertTrue(report["blocked"])


if __name__ == "__main__":
    unittest.main()
