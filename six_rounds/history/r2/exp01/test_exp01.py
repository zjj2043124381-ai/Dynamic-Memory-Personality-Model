import unittest
from run_exp01 import SevenModuleController, run

class TestSevenModule(unittest.TestCase):
    def test_explicit_actions_and_ledger(self):
        c = SevenModuleController(seed=7, budget=3)
        c.step(1.0, 1.0)
        actions = {e["action"] for e in c.events}
        for required in ("contact", "read", "compare", "trust", "write", "forget", "recover_hold", "decision"):
            self.assertIn(required, actions)

    def test_hysteresis_delays_recovery(self):
        c = SevenModuleController(seed=7, budget=3, recover_patience=2)
        c.mem["habit"].weight = 0.5
        c.recover(0.2)
        self.assertAlmostEqual(c.mem["habit"].weight, 0.5)
        c.recover(0.2)
        self.assertGreater(c.mem["habit"].weight, 0.5)

    def test_budget_and_status(self):
        r = run()
        self.assertEqual(r["status"], "PARTIAL")
        self.assertTrue(r["synthetic_only"])
        self.assertLessEqual(max(x["reads"] for x in r["outcomes"]), 24)
        self.assertEqual(len(r["outcomes"]), 8)

if __name__ == "__main__":
    unittest.main()
