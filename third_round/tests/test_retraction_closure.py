import unittest
from dataclasses import replace

try:
    from dmpm.retraction_closure import (
        EVIDENCE_STATUSES,
        LAYERS,
        RetractionFixture,
        build_fixture,
        build_stress_fixture,
        run_rounds,
        run_stress_rounds,
    )
except ImportError:  # standalone copy for E:\记忆模型\exp06
    from retraction_closure import (  # type: ignore
        EVIDENCE_STATUSES,
        LAYERS,
        RetractionFixture,
        build_fixture,
        build_stress_fixture,
        run_rounds,
        run_stress_rounds,
    )


class RetractionClosureTests(unittest.TestCase):
    def test_fixture_has_all_layers_and_valid_hashes(self):
        fixture = build_fixture()
        self.assertEqual(fixture.validate(), {
            "ok": True,
            "missing_parents": [],
            "bad_hashes": [],
            "status_violations": [],
        })
        self.assertEqual({record.layer for record in fixture.records}, set(LAYERS))
        self.assertEqual(len(fixture.records), 80)
        self.assertEqual(fixture.root_for_round(0), "raw:0")

    def test_zero_one_three_ten_rounds_invalidate_every_required_layer(self):
        for count in (0, 1, 3, 10):
            fixture = build_fixture()
            result = fixture.withdraw_rounds(count)
            self.assertEqual(len(result.requested), count)
            self.assertEqual(len(result.newly_withdrawn), len(result.closure))
            for layer in LAYERS:
                row = fixture.report()["layers"][layer]
                self.assertEqual(row["total"], 10)
                if not count:
                    self.assertEqual(row["withdrawn"], 0, layer)
                else:
                    self.assertGreater(row["withdrawn"], 0, layer)

    def test_withdrawal_is_idempotent(self):
        fixture = build_fixture()
        roots = fixture.roots[:3]
        first = fixture.withdraw(roots)
        digest = fixture.report()["result_hash"]
        repeat = fixture.withdraw(roots)
        self.assertEqual(repeat.newly_withdrawn, ())
        self.assertEqual(set(repeat.already_withdrawn), set(first.closure))
        self.assertEqual(fixture.report()["result_hash"], digest)

    def test_arrival_order_does_not_change_closure(self):
        roots = build_fixture().roots[:3]
        left = build_fixture()
        right = build_fixture()
        a = left.withdraw(roots)
        b = right.withdraw(reversed(roots))
        self.assertEqual(a.closure, b.closure)
        self.assertEqual(left.report()["withdrawn"], right.report()["withdrawn"])
        self.assertEqual(left.report()["result_hash"], right.report()["result_hash"])

    def test_partial_and_blocked_labels_are_retained(self):
        fixture = build_fixture()
        before = fixture.status_counts()
        self.assertEqual(before["snapshot"]["PARTIAL"], 1)
        self.assertEqual(before["training"]["BLOCKED"], 1)
        fixture.withdraw_rounds(1)
        after = fixture.status_counts()
        self.assertEqual(after["snapshot"]["PARTIAL"], 1)
        self.assertEqual(after["training"]["BLOCKED"], 1)
        rows = {row["key"]: row for row in fixture.snapshot()["records"]}
        self.assertTrue(rows["raw:0"]["withdrawn"])
        self.assertEqual(rows["training:9"]["evidence_status"], "BLOCKED")
        self.assertIn("PARTIAL", EVIDENCE_STATUSES)
        self.assertIn("BLOCKED", EVIDENCE_STATUSES)

    def test_corrupt_derivation_hash_is_not_silently_passed(self):
        fixture = build_fixture()
        record = fixture.record("event:0")
        bad = replace(record, derivation_hash="0" * 64)
        records = tuple(bad if row.key == bad.key else row for row in fixture.records)
        broken = RetractionFixture(records, fixture.roots)
        self.assertFalse(broken.validate()["ok"])
        self.assertIn("event:0", broken.validate()["bad_hashes"])

    def test_report_contains_release_gate_and_run_matrix(self):
        result = run_rounds()
        self.assertEqual(result["round_counts"], [0, 1, 3, 10])
        self.assertEqual(set(result["runs"]), {"0", "1", "3", "10"})
        for row in result["runs"].values():
            self.assertTrue(row["idempotent"])
            self.assertTrue(row["order_invariant"])
            self.assertEqual(row["repeat_newly_withdrawn"], [])
        self.assertIn("PARTIAL", result["release_gate"])
        self.assertIn("BLOCKED", result["release_gate"])

    def test_stress_fixture_tracks_tool_plan_and_preserves_status(self):
        fixture = build_stress_fixture()
        self.assertEqual(len(fixture.records), 90)
        self.assertEqual(fixture.record("tool_plan:0").parents, ("cache:0",))
        self.assertEqual(fixture.record("snapshot:0").parents, ("tool_plan:0",))
        self.assertEqual(fixture.record("training:9").evidence_status, "BLOCKED")
        self.assertEqual(fixture.record("tool_plan:9").evidence_status, "PARTIAL")
        fixture.withdraw_rounds(3)
        self.assertEqual(fixture.state("tool_plan:0"), "WITHDRAWN")
        # The rolling derived chain intentionally propagates an early
        # withdrawal through later tool plans.
        self.assertEqual(fixture.state("tool_plan:9"), "WITHDRAWN")
        self.assertEqual(fixture.record("training:9").evidence_status, "BLOCKED")

    def test_stress_round_matrix_has_channel_counts_and_release_gate(self):
        result = run_stress_rounds()
        self.assertEqual(result["round_counts"], [0, 1, 3, 10])
        for count, row in result["runs"].items():
            self.assertIn("channel_summary", row)
            self.assertEqual(row["channel_summary"]["tool_plan"]["total"], 10)
            self.assertEqual(row["channel_summary"]["training"]["total"], 10)
            self.assertEqual(row["report"]["status"], "BLOCKED")
            if int(count) == 0:
                self.assertEqual(row["channel_summary"]["tool_plan"]["withdrawn"], 0)
            else:
                self.assertGreater(row["channel_summary"]["tool_plan"]["withdrawn"], 0)
        self.assertEqual(result["status"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()

