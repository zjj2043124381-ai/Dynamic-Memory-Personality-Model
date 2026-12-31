import json
import unittest
from pathlib import Path

import run_exp01


class Exp01Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_exp01.run()

    def test_case_count_and_design(self):
        self.assertEqual(len(self.result["cases"]), 4 * 3 * 3)
        meta = self.result["metadata"]
        self.assertTrue(meta["paired_noise_across_arms"])
        self.assertTrue(meta["thresholds_frozen_on_train_generators"])
        self.assertEqual(meta["status"], "PARTIAL")

    def test_all_arms_have_paired_rows(self):
        for case in self.result["cases"].values():
            arms = case["test"]
            self.assertEqual(set(arms), set(run_exp01.ARMS))
            lengths = {v["paired_participants"] for v in arms.values()}
            self.assertEqual(lengths, {run_exp01.N_TEST})

    def test_no_hidden_pass_claim(self):
        self.assertTrue(self.result["metadata"]["synthetic_only"])
        self.assertIn("no_real_person_holdout", self.result["metadata"]["blockers"])


if __name__ == "__main__":
    unittest.main()

