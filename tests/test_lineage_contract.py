"""Regression tests for provenance isolation and withdrawal closure."""
import unittest
from dmpm.lineage import Record, partition


class LineageContractTests(unittest.TestCase):
    def test_withdrawal_closes_declared_derivatives_only(self):
        records = (
            Record("root", "family-a", "text", 1.0, 2.0, True),
            Record("derived", "family-a", "summary", 2.0, 3.0, True, ("root",)),
            Record("neighbor", "family-b", "text", 4.0, 5.0, True),
        )
        result = partition(records, 10.0, revoked=("root",))
        self.assertEqual(result["withdrawn"], ["derived", "root"])
        self.assertEqual(result["history"], ["neighbor"])

    def test_unapproved_or_unmapped_records_are_held(self):
        records = (
            Record("approved", "family-a", "text", 1.0, 2.0, True),
            Record("unapproved", "family-b", "text", 1.0, 2.0, False),
            Record("unmapped", None, "text", 1.0, 2.0, True),
        )
        result = partition(records, 10.0)
        self.assertEqual(result["history"], ["approved"])
        self.assertEqual(result["hold"], ["unapproved", "unmapped"])

    def test_invalid_parent_time_order_is_rejected(self):
        records = (
            Record("root", "family-a", "text", 3.0, 5.0, True),
            Record("derived", "family-a", "summary", 2.0, 4.0, True, ("root",)),
        )
        with self.assertRaises(ValueError):
            partition(records, 10.0)
