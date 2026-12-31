import unittest

from multiagent_shared_memory import (
    COORDINATION_MODES,
    MEMORY_MODES,
    run_cell,
    run_gate_grid,
    run_grid,
)


class MultiAgentSharedMemoryTests(unittest.TestCase):
    def test_baseline_grid_is_nine_cells(self):
        grid = run_grid(cases=12, seed=17)
        self.assertEqual(len(grid), 9)
        self.assertEqual({(r["memory"], r["coordination"]) for r in grid},
                         {(m, c) for m in MEMORY_MODES for c in COORDINATION_MODES})

    def test_same_seed_is_reproducible(self):
        self.assertEqual(
            run_cell("governed", "gated_debate", cases=10, seed=5,
                     source_gate="verified", version_gate="versioned",
                     retraction_gate="hard", independence_gate="all_agents"),
            run_cell("governed", "gated_debate", cases=10, seed=5,
                     source_gate="verified", version_gate="versioned",
                     retraction_gate="hard", independence_gate="all_agents"),
        )

    def test_private_path_has_no_shared_stale_or_retraction_leak(self):
        row = run_cell("private", "vote", cases=60, seed=9)
        self.assertEqual(row["stale_read_rate"], 0)
        self.assertEqual(row["retraction_leak_rate"], 0)

    def test_flat_path_collapses_provenance(self):
        row = run_cell("flat", "vote", cases=40, seed=9)
        self.assertEqual(row["provenance_collapse_rate"], 1)
        self.assertEqual(row["provenance_completeness"], 0)

    def test_governed_strict_gates_keep_provenance(self):
        row = run_cell("governed", "gated_debate", cases=40, seed=9,
                       source_gate="verified", version_gate="versioned",
                       retraction_gate="hard", independence_gate="none")
        self.assertEqual(row["provenance_collapse_rate"], 0)
        self.assertEqual(row["provenance_completeness"], 1)

    def test_gate_grid_has_all_81_combinations(self):
        grid = run_gate_grid(cases=2, seed=17)
        self.assertEqual(len(grid), 81)
        self.assertEqual(len({(r["source_gate"], r["version_gate"],
                              r["retraction_gate"], r["independence_gate"])
                              for r in grid}), 81)

    def test_invalid_levels_and_cases_rejected(self):
        with self.assertRaises(ValueError):
            run_cell("bad", "vote")
        with self.assertRaises(ValueError):
            run_cell("private", "bad")
        with self.assertRaises(ValueError):
            run_cell("private", "vote", cases=0)
        with self.assertRaises(ValueError):
            run_cell("governed", "vote", source_gate="bad")


if __name__ == "__main__":
    unittest.main()
