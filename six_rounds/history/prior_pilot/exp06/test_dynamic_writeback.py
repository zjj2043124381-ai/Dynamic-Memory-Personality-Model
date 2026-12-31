import json
import tempfile
import unittest
from pathlib import Path

from dynamic_writeback import (
    DerivedSummary,
    DynamicMemory,
    LineageLog,
    fixture_events,
    run_experiment,
)


class DynamicWritebackTests(unittest.TestCase):
    def test_lineage_closure_includes_revision_and_descendant(self):
        log = LineageLog(fixture_events(delay=1.0))
        self.assertEqual(set(log.closure(("a0",))), {"a0", "a1", "a2"})
        self.assertEqual(log.closure(("a0",)), log.closure(reversed(("a0",))))

    def test_feedback_delay_is_not_read_before_arrival(self):
        log = LineageLog(fixture_events(delay=3.0))
        state = DynamicMemory(log)
        state.advance(2.0)
        # a0 is visible at t=0, but its feedback arrives at t=3.
        self.assertNotIn("a0", state.applied_feedback)
        self.assertIn("a0", state.pending[3.0])
        state.advance(3.0)
        self.assertIn("a0", state.applied_feedback)
        self.assertEqual(state.writeback_log[0]["feedback_at"], 3.0)

    def test_withdrawal_rebuild_removes_associative_residual(self):
        log = LineageLog(fixture_events(delay=0.0))
        state = DynamicMemory(log)
        state.advance(8.0)
        state.withdraw(("a0",))
        self.assertFalse(state.cache)
        clean = state.clone_rebuild(8.0)
        self.assertAlmostEqual(
            state.read(("review", "B"), 8.0),
            clean.read(("review", "B"), 8.0),
        )

    def test_summary_with_withdrawn_source_is_not_read(self):
        log = LineageLog(fixture_events(delay=0.0))
        state = DynamicMemory(log)
        state.advance(8.0)
        state.add_summary(DerivedSummary("mixed", ("a1", "c0"), 0.95, 8.0))
        contaminated = state.read(("review", "A"), 8.0, include_summaries=True)
        state.withdraw(("a0",))
        strict = state.read(("review", "A"), 8.0, include_summaries=True)
        no_summary = state.read(("review", "A"), 8.0, include_summaries=False)
        self.assertNotEqual(contaminated, strict)
        self.assertAlmostEqual(strict, no_summary)

    def test_run_writes_machine_readable_report_and_gates(self):
        with tempfile.TemporaryDirectory() as td:
            result = run_experiment(Path(td), delays=(0.0, 1.0), until=10.0)
            self.assertEqual(result["status"], "PARTIAL")
            self.assertEqual(result["statuses"]["real_person_external_validity"], "BLOCKED")
            self.assertEqual(result["statuses"]["event_lineage_closure"], "PASS")
            for filename in (
                "events.json", "results.csv", "summary.json", "report.json",
                "BLOCKED_PARTIAL_REPORT.md",
            ):
                self.assertTrue((Path(td) / filename).exists(), filename)
            loaded = json.loads((Path(td) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema"], "dmpm.r4.exp06.dynamic-writeback.v1")


if __name__ == "__main__":
    unittest.main()
