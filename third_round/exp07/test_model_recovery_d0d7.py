import json, tempfile, unittest
from pathlib import Path
from model_recovery_d0d7 import run, MODELS, CONDITIONS, STRESS_MODELS

class RecoveryTests(unittest.TestCase):
    def test_small_run_outputs_and_gates(self):
        with tempfile.TemporaryDirectory() as td:
            s=run(Path(td), replicates=2, steps=12)
            self.assertEqual(s["synthetic_only"], True)
            self.assertEqual(s["gates"]["rl_wm_discrimination"], "BLOCKED")
            for name in ("confusion.csv","inversion.csv","mimicry.csv","rl_wm_stress.csv","summary.json"):
                self.assertTrue((Path(td)/name).exists(), name)
    def test_cell_counts(self):
        with tempfile.TemporaryDirectory() as td:
            s=run(Path(td), replicates=1, steps=8)
            self.assertEqual(s["counts"]["confusion_rows"], len(CONDITIONS)*len(MODELS)**2)
            self.assertEqual(s["counts"]["mimicry_rows"], len(CONDITIONS)*len(MODELS)**2)
            self.assertEqual(s["counts"]["stress_rows"], 3*len(STRESS_MODELS)**2)

if __name__ == "__main__": unittest.main()

