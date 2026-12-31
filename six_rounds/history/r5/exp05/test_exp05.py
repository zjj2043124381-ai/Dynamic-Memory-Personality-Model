import json, unittest
from pathlib import Path
import run_exp05

class TestRound5Exp05(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run_exp05.main()
        cls.data = json.loads((Path(__file__).parent / "results.json").read_text(encoding="utf-8"))
    def test_grid_shape(self):
        self.assertEqual(len(self.data["interleavings"]), 20)
        self.assertEqual(len(self.data["grid"]), 5 * 6 * 20)
    def test_prompt_and_transcript(self):
        self.assertEqual(self.data["agents"], 6)
        self.assertGreater(len(self.data["judge_transcripts"]), 0)
        self.assertTrue(all(len(t["prompt_hashes"]) == 6 for t in self.data["judge_transcripts"]))
    def test_status_and_retraction(self):
        self.assertEqual(self.data["status"], "PARTIAL")
        self.assertEqual(len(self.data["retraction"]), 3)
        self.assertEqual(self.data["evidence"], "synthetic_only")

if __name__ == "__main__": unittest.main()
