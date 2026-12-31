import json, unittest
from pathlib import Path
from run_exp04 import ARMS, make_env, run, run_arm

class Exp04Tests(unittest.TestCase):
    def test_deterministic(self):
        a=run(20270101, 3); b=run(20270101, 3)
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertEqual(a["status"], "PARTIAL")
    def test_all_arms_and_regimes(self):
        r=run(20270101, 2)
        self.assertEqual({x["arm"] for x in r["summary"]}, set(ARMS))
        self.assertEqual({x["regime"] for x in r["summary"]}, {"mixed","single_change","transient_noise","stationary"})
    def test_budget_and_trace(self):
        y,l,n=make_env(3, n=40, regime="single_change")
        row=run_arm(y,l,n,"pause_restore_hysteretic",3)
        self.assertEqual(row["n"],40)
        self.assertEqual(len(row["trace"]),40)
        self.assertGreaterEqual(row["pause_count"],0)

if __name__ == "__main__": unittest.main()
