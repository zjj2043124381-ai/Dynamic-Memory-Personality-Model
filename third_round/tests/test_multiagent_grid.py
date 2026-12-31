from unittest import TestCase

from dmpm.multiagent_grid import (
    COORDINATION_MODES,
    MEMORY_MODES,
    run_cell,
    run_grid,
)


class MultiAgentGridTests(TestCase):
    def test_balanced_grid_has_nine_cells(self):
        grid = run_grid(cases=12, seed=17)
        self.assertEqual(len(grid), 9)
        self.assertEqual({(r["memory"], r["coordination"]) for r in grid},
                         {(m, c) for m in MEMORY_MODES for c in COORDINATION_MODES})

    def test_same_seed_is_reproducible(self):
        self.assertEqual(run_cell("governed", "gated_debate", cases=10, seed=5),
                         run_cell("governed", "gated_debate", cases=10, seed=5))

    def test_private_has_no_stale_or_lost_update(self):
        row = run_cell("private", "vote", cases=40, seed=9)
        self.assertEqual(row["stale_read_rate"], 0)
        self.assertEqual(row["lost_update_rate"], 0)

    def test_flat_conflicts_have_lower_provenance(self):
        row = run_cell("flat", "vote", cases=40, seed=9)
        self.assertEqual(row["provenance_completeness"], 0)
        self.assertGreaterEqual(row["write_write_conflict_rate"], 0)

    def test_governed_memory_has_complete_provenance(self):
        row = run_cell("governed", "gated_debate", cases=40, seed=9)
        self.assertEqual(row["provenance_completeness"], 1)
        self.assertEqual(row["lost_update_rate"], 0)

    def test_invalid_levels_and_cases_rejected(self):
        with self.assertRaises(ValueError):
            run_cell("bad", "vote")
        with self.assertRaises(ValueError):
            run_cell("private", "bad")
        with self.assertRaises(ValueError):
            run_cell("private", "vote", cases=0)

