import json
import unittest
from pathlib import Path

import run_exp10


class Exp10Tests(unittest.TestCase):
    def test_prompt_is_versioned_and_stable(self):
        p = run_exp10.fixed_prompt(0, 3, 7)
        self.assertIn(run_exp10.PROTOCOL_VERSION, p)
        self.assertEqual(run_exp10.digest(p), run_exp10.digest(p))

    def test_grid_has_all_cells_and_interleavings(self):
        rows, transcripts = run_exp10.run_grid()
        self.assertEqual(len(rows), len(run_exp10.RHO_GRID) * len(run_exp10.MODES) * len(run_exp10.INTERLEAVINGS))
        self.assertEqual(len(transcripts), len(run_exp10.RHO_GRID) * len(run_exp10.MODES) * len(run_exp10.INTERLEAVINGS) * run_exp10.ITEMS)
        self.assertTrue(all(0 <= row["accuracy"] <= 1 for row in rows))

    def test_transcript_contains_judge_and_events(self):
        _, transcripts = run_exp10.run_grid()
        first = transcripts[0]
        self.assertEqual(first["protocol_version"], run_exp10.PROTOCOL_VERSION)
        self.assertEqual(len(first["prompt_hashes"]), run_exp10.AGENTS)
        self.assertEqual(len(first["events"]), run_exp10.AGENTS)
        self.assertIn("final", first["judge"])

    def test_retraction_protocols(self):
        rows = run_exp10.run_retraction()
        self.assertEqual(len(rows), 3)
        self.assertLess(rows[-1]["revocation_leak_rate"], rows[0]["revocation_leak_rate"])


if __name__ == "__main__":
    unittest.main()


