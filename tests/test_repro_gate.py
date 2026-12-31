"""Tests for the reproducibility metadata gate."""
import unittest

from dmpm.repro_gate import REQUIRED_FIELDS, canonical_record, fingerprint, validate_record


class ReproGateTests(unittest.TestCase):
    def record(self):
        return {field: field + "-value" for field in REQUIRED_FIELDS}

    def test_canonical_fingerprint_is_stable(self):
        record = self.record()
        reordered = dict(reversed(list(record.items())))
        self.assertEqual(canonical_record(record), canonical_record(reordered))
        self.assertEqual(fingerprint(record), fingerprint(reordered))

    def test_missing_metadata_is_blocked(self):
        record = self.record()
        record.pop("result_sha")
        with self.assertRaises(ValueError):
            validate_record(record)


if __name__ == "__main__":
    unittest.main()
