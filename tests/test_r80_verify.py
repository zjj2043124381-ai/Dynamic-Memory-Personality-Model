import unittest
from research.round80 import verify


class AuditIntegrity(unittest.TestCase):
    def test_no_parameter_export(self):
        r = {"model": {"a": 5}}
        out = verify.publish(r)
        self.assertNotIn("model", out)
        self.assertEqual(len(out["fitted_model_digest"]), 64)
        self.assertIn("model", r)

    def test_no_hidden_drop(self):
        v = verify.archive
        v.check()
        report = v.load("results")
        bill = v.load("budget")
        with self.assertRaises(ValueError):
            verify.checks(report, dict(bill, trials=1))
        report["scenes"]["null"]["clean"]["blind"]["payload_bytes"] -= 1
        with self.assertRaises(ValueError):
            verify.checks(report, bill)
