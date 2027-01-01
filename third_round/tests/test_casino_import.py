import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from dmpm.casino_import import import_archive, validate_manifest, write_manifest


def _fixture(path: Path) -> None:
    conv = {
        "c0": {"meta": {"dialogue_id": 0}, "vectors": []},
        "c1": {"meta": {"dialogue_id": 1}, "vectors": []},
        "c2": {"meta": {"dialogue_id": 2}, "vectors": []},
        "c3": {"meta": {"dialogue_id": 3}, "vectors": []},
        "c4": {"meta": {"dialogue_id": 4}, "vectors": []},
    }
    speakers = {f"s{i}": {"meta": {"speaker_id": f"s{i}"}, "vectors": []} for i in range(10)}
    rows = []
    for i in range(5):
        rows.extend([
            {"id": f"u{i}a", "conversation_id": f"c{i}", "text": "hello", "speaker": f"s{2*i}", "meta": {"dialogue_id": i}},
            {"id": f"u{i}b", "conversation_id": f"c{i}", "text": "submit-deal", "speaker": f"s{2*i+1}", "meta": {"dialogue_id": i}},
            {"id": f"u{i}c", "conversation_id": f"c{i}", "text": "accept-deal", "speaker": f"s{2*i}", "meta": {"dialogue_id": i, "data": "accept_deal"}},
        ])
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("casino-corpus/conversations.json", json.dumps(conv))
        zf.writestr("casino-corpus/speakers.json", json.dumps(speakers))
        zf.writestr("casino-corpus/utterances.jsonl", "".join(json.dumps(x) + "\n" for x in rows))


class CasinoImportTests(unittest.TestCase):
    def test_grouped_import_and_leakage_guard(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "casino.zip"
            _fixture(archive)
            manifest = import_archive(archive, expected_sha256=None,
                                      expected_counts={"dialogs": 5, "speakers": 10, "utterances": 15})
            self.assertEqual(manifest["status"], "PARTIAL")
            self.assertEqual(manifest["design"]["paired_future_status"], "BLOCKED")
            self.assertEqual(manifest["counts"]["analyzable_dialogues"], 5)
            self.assertEqual(manifest["design"]["train_dialogues"] + manifest["design"]["holdout_dialogues"], 5)
            for row in manifest["records"]:
                self.assertNotIn("outcome", row["features"])
                self.assertEqual(row["paired_future_status"], "BLOCKED")

    def test_split_is_reproducible_and_dialogue_grouped(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "casino.zip"
            _fixture(archive)
            a = import_archive(archive, seed=7, expected_sha256=None,
                               expected_counts={"dialogs": 5, "speakers": 10, "utterances": 15})
            b = import_archive(archive, seed=7, expected_sha256=None,
                               expected_counts={"dialogs": 5, "speakers": 10, "utterances": 15})
            self.assertEqual(a["design"]["split_hash"], b["design"]["split_hash"])
            self.assertEqual([(r["dialogue_id"], r["split"]) for r in a["records"]],
                             [(r["dialogue_id"], r["split"]) for r in b["records"]])

    def test_validate_rejects_paired_future_or_label_leak(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "casino.zip"
            _fixture(archive)
            manifest = import_archive(archive, expected_sha256=None,
                                      expected_counts={"dialogs": 5, "speakers": 10, "utterances": 15})
            manifest["records"][0]["paired_future_status"] = "PASS"
            with self.assertRaises(ValueError):
                validate_manifest(manifest)
            manifest = import_archive(archive, expected_sha256=None,
                                      expected_counts={"dialogs": 5, "speakers": 10, "utterances": 15})
            manifest["records"][0]["features"]["outcome"] = "accept_deal"
            with self.assertRaises(ValueError):
                validate_manifest(manifest)

    def test_write_manifest_hash(self):
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "casino.zip"
            _fixture(archive)
            manifest = import_archive(archive, expected_sha256=None,
                                      expected_counts={"dialogs": 5, "speakers": 10, "utterances": 15})
            out = Path(td) / "manifest.json"
            digest = write_manifest(manifest, out)
            self.assertEqual(digest, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
