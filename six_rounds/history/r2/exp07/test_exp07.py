import json, unittest
from pathlib import Path
from run_exp07 import run

class TestExp07(unittest.TestCase):
    def test_oracle_free_and_deterministic(self):
        a = run(20270102)
        b = run(20270102)
        self.assertEqual(a, b)
        self.assertEqual(a["feedback_delay"], 3)
        self.assertEqual(a["strategies"]["recover"]["delivered"], 897)
    def test_all_strategies(self):
        r = run(20270103)
        self.assertEqual(set(r["strategies"]), {"retain","delete","freeze","recover"})
        for s in r["strategies"].values():
            self.assertGreaterEqual(s["mean_loss"], 0)
            self.assertGreaterEqual(s["pollution_rate"], 0)

if __name__ == "__main__": unittest.main()
