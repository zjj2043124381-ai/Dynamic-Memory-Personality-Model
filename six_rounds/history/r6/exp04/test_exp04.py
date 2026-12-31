import json, unittest
from pathlib import Path
import run_exp04

class TestExp04(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_exp04.run()

    def test_schedule_count_and_strategies(self):
        self.assertEqual(self.report["interleavings"], 20)
        self.assertEqual(set(self.report["strategies"]), set(run_exp04.STRATEGIES))
        for strategy in run_exp04.STRATEGIES:
            self.assertEqual(self.report["reports"][strategy]["interleavings"], 20)

    def test_cascade_reduces_leak_and_preserves_independent(self):
        append = self.report["reports"]["append_only"]["mean"]
        cascade = self.report["reports"]["cascade_retraction"]["mean"]
        self.assertGreater(append["leak_rate"], cascade["leak_rate"])
        self.assertEqual(cascade["leak_rate"], 0.0)
        self.assertEqual(cascade["positive_neighbor_leak"], 0.0)
        self.assertEqual(cascade["negative_neighbor_retention"], 1.0)

    def test_new_learning_and_hash(self):
        for strategy in run_exp04.STRATEGIES:
            self.assertEqual(self.report["reports"][strategy]["mean"]["new_learning"], 1.0)
        result = Path(run_exp04.OUT) / "results.json"
        digest = Path(run_exp04.OUT / "sha256.txt").read_text().strip()
        import hashlib
        self.assertEqual(digest, hashlib.sha256(result.read_bytes()).hexdigest())

if __name__ == "__main__":
    unittest.main()
