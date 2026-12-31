"""Regression tests for split manifests and event-ledger validation."""
import unittest

from dmpm.event_ledger import EventLedgerRecord
from dmpm.splits import SplitRow, canonical_manifest, validate_splits


class SplitManifestTests(unittest.TestCase):
    def row(self, split, event_root="e1", time=1.0):
        return SplitRow("p1", event_root, "s1", "q1", "text", time, split)

    def test_manifest_hash_is_stable(self):
        rows = (self.row("train"), SplitRow("p2", "e2", "s2", "q2", "text", 2., "holdout"))
        text1, digest1 = canonical_manifest(rows, seed=7)
        text2, digest2 = canonical_manifest(tuple(reversed(rows)), seed=7)
        self.assertEqual(text1, text2)
        self.assertEqual(digest1, digest2)

    def test_clusters_cannot_cross_even_for_different_people_and_roots(self):
        for source, paraphrase, field in (("s1", "q2", "source"), ("s2", "q1", "paraphrase")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                other = SplitRow("p2", "e2", source, paraphrase, "text", 2., "holdout")
                canonical_manifest((self.row("train"), other), seed=7)

    def test_event_root_cannot_cross_splits(self):
        with self.assertRaises(ValueError):
            validate_splits((self.row("train"), self.row("holdout", time=2.0)))

    def test_holdout_must_be_after_calibration(self):
        with self.assertRaises(ValueError):
            validate_splits((self.row("holdout"),), calibration_end=1.0)


class EventLedgerTests(unittest.TestCase):
    def test_record_contains_provenance_and_actions(self):
        record = EventLedgerRecord(
            person_id="p1", event_id="e1", event_root="e1",
            source_id="s1", version="v1", valid_from=1.0, valid_to=2.0,
            feedback_delay=0.5, contacted=True, read=True, trust_weight=.75,
            write_action="update", forget_action="freeze",
            restore_action="trial", parent_id=None, derivation_hash="h1",
        )
        data = record.as_dict()
        self.assertEqual(data["event_root"], "e1")
        self.assertEqual(data["trust_weight"], .75)

    def test_invalid_trust_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            EventLedgerRecord(
                "p1", "e1", "e1", "s1", "v1", 1.0, None, None,
                True, True, 1.1, "update", "freeze", "trial"
            )


if __name__ == "__main__":
    unittest.main()
