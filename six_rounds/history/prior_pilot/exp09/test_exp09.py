"""Unit tests for r4-exp09 outputs and collision findings."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_exp09  # noqa: E402


class Exp09Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = run_exp09.fixture_contract()
        cls.storage = run_exp09.storage_roundtrips()
        cls.pressure = run_exp09.collision_pressure()

    def test_python_json_is_byte_exact_after_roundtrip(self):
        self.assertTrue(self.fixture["json_roundtrip_byte_exact"])
        self.assertEqual(self.fixture["python_state_hash"], self.fixture["json_roundtrip_state_hash"])
        self.assertEqual(self.fixture["python_snapshot_sha256"], self.fixture["rust_like_snapshot_sha256"])

    def test_rust_like_contract_extracts_exact_snapshot(self):
        self.assertTrue(self.fixture["rust_like_extracted_byte_exact"])
        self.assertEqual(self.fixture["rust_like_snapshot_sha256"], self.fixture["python_state_hash"])

    def test_safe_storage_permutations_and_json(self):
        self.assertEqual(self.storage["status"], "PASS")
        self.assertEqual(self.storage["failures"], [])
        self.assertEqual(self.storage["permutation_and_json_checks"], run_exp09.SAFE_LOGS)

    def test_collision_detector_has_no_misses_or_false_rejections(self):
        self.assertGreater(self.pressure["expected_quantization_collisions"], 0)
        self.assertEqual(self.pressure["collision_detection_rate"], 1.0)
        self.assertEqual(self.pressure["false_rejections_on_distinct_slots"], 0)

    def test_mutable_store_boundary_finding_is_pinned(self):
        boundary = self.pressure["mutable_store_boundary"]
        self.assertTrue(boundary["canonical_log_rejected"])
        self.assertTrue(boundary["mutable_store_accepts"])
        self.assertTrue(boundary["mutable_bypasses_collision_guard"])
        self.assertNotEqual(boundary["mutable_snapshot_hash"], boundary["simultaneous_same_slot_hash"])
        self.assertEqual(boundary["status"], "BLOCKED")

    def test_report_has_partial_conclusion(self):
        report = json.loads((HERE / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["overall_status"], "PARTIAL")
        self.assertEqual(report["status_by_component"]["python_json_contract"], "PASS")
        self.assertEqual(report["status_by_component"]["mutable_storage_boundary"], "BLOCKED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
