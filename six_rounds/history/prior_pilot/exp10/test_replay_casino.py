"""Tests for the independent CaSiNo replay."""
from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import replay_casino as r


ARCHIVE = Path(r"inputs/casino-corpus.zip")


def _fixture(path: Path, count: int = 6) -> None:
    conversations = {f"c{i}": {"meta": {"dialogue_id": i}} for i in range(count)}
    speakers = {f"s{i}": {"meta": {"speaker_id": f"s{i}"}} for i in range(2 * count)}
    rows = []
    for i in range(count):
        rows.extend([
            {"id": f"u{i}a", "conversation_id": f"c{i}", "text": "hello",
             "speaker": f"s{2*i}", "meta": {"dialogue_id": i}},
            {"id": f"u{i}b", "conversation_id": f"c{i}", "text": "submit-deal",
             "speaker": f"s{2*i+1}", "meta": {"dialogue_id": i}},
            {"id": f"u{i}c", "conversation_id": f"c{i}", "text": "accept-deal",
             "speaker": f"s{2*i}", "meta": {"dialogue_id": i, "data": "accept_deal"}},
        ])
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("casino-corpus/conversations.json", json.dumps(conversations))
        zf.writestr("casino-corpus/speakers.json", json.dumps(speakers))
        zf.writestr("casino-corpus/utterances.jsonl", "".join(json.dumps(row) + "\n" for row in rows))


class ReplayTests(unittest.TestCase):
    def test_existing_release_replays_without_download(self):
        if not ARCHIVE.exists():
            self.skipTest("fixed local CaSiNo archive is unavailable")
        manifest, checks = r.replay(ARCHIVE)
        self.assertEqual(manifest["counts"]["analyzable_dialogues"], 1016)
        self.assertEqual(manifest["design"]["train_dialogues"], 813)
        self.assertEqual(manifest["design"]["holdout_dialogues"], 203)
        self.assertEqual(checks["prefix_leakage"]["status"], "PASS")
        self.assertEqual(checks["grouped_holdout"]["status"], "PASS")
        self.assertEqual(checks["paired_future"]["status"], "BLOCKED")
        self.assertFalse(any("paired_future" in row["features"] for row in manifest["records"]))

    def test_fixture_replay_is_reproducible_and_grouped(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "casino.zip"
            _fixture(archive)
            a, checks_a = r.replay(archive, expected_sha256=None,
                                   expected_counts={"dialogs": 6, "speakers": 12, "utterances": 18})
            b, checks_b = r.replay(archive, expected_sha256=None,
                                   expected_counts={"dialogs": 6, "speakers": 12, "utterances": 18})
            self.assertEqual(a["design"]["split_hash"], b["design"]["split_hash"])
            self.assertEqual(checks_a["grouped_holdout"], checks_b["grouped_holdout"])
            self.assertEqual(a["status"], "PARTIAL")
            self.assertEqual(a["design"]["paired_future_status"], "BLOCKED")
            for record in a["records"]:
                self.assertNotIn("outcome", record["features"])
                self.assertEqual(record["paired_future_status"], "BLOCKED")

    def test_prefix_check_rejects_post_decision_id(self):
        records = [{
            "decision_id": "casino:0:first-deal",
            "features": {"history_event_ids": ["u0a", "u0c"]},
            "paired_future_status": "BLOCKED",
        }]
        audits = {"casino:0:first-deal": {"prefix_ids": {"u0a"}, "future_ids": {"u0b", "u0c"}}}
        self.assertEqual(r._check_prefix_leakage(records, audits)["status"], "BLOCKED")

    def test_manifest_validation_blocks_future_claim(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "casino.zip"
            _fixture(archive)
            manifest, _ = r.replay(archive, expected_sha256=None,
                                    expected_counts={"dialogs": 6, "speakers": 12, "utterances": 18})
            manifest["design"]["paired_future_status"] = "PASS"
            with self.assertRaises(ValueError):
                r.validate_manifest(manifest)

    def test_grouped_split_rejects_invalid_fraction(self):
        with self.assertRaises(ValueError):
            r.grouped_split([1], 7, 0.2)
        with self.assertRaises(ValueError):
            r.grouped_split([1, 2], 7, 1.0)


if __name__ == "__main__":
    unittest.main()

