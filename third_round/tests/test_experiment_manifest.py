import json
import tempfile
import unittest
from pathlib import Path

from dmpm.experiment_manifest import ExperimentManifest, SCHEMA, load_manifest


def make_manifest(status="PARTIAL"):
    return ExperimentManifest(
        experiment_id="r3-manifest",
        seed=20261231,
        runtime={"python": "3.14.9", "implementation": "CPython", "platform": "test"},
        dependencies={"numpy": "missing"},
        budget={"cases": 96, "tokens": 0, "latency_ms": 0},
        replay={"command": "python -B run.py --seed 20261231", "input_hash": "abc"},
        inputs={"fixture": "abc"},
        outputs={"summary.json": "def"} if status == "PASS" else {},
        status=status,
        notes=("synthetic-only", "retain BLOCKED/PARTIAL"),
    )


class ExperimentManifestTests(unittest.TestCase):
    def test_round_trip_hash_is_deterministic(self):
        manifest = make_manifest()
        payload = manifest.to_json()
        restored = ExperimentManifest.from_json(payload)
        self.assertEqual(restored.manifest_hash, manifest.manifest_hash)
        self.assertEqual(json.loads(payload)["schema"], SCHEMA)

    def test_partial_and_blocked_are_preserved(self):
        for status in ("PARTIAL", "BLOCKED"):
            self.assertEqual(ExperimentManifest.from_json(make_manifest(status).to_json()).status, status)

    def test_pass_requires_replay_and_output(self):
        self.assertEqual(make_manifest("PASS").status, "PASS")
        with self.assertRaises(ValueError):
            ExperimentManifest(
                experiment_id="bad", seed=1, budget={}, replay={}, inputs={},
                outputs={}, status="PASS",
            )

    def test_tamper_is_rejected(self):
        row = json.loads(make_manifest().to_json())
        row["status"] = "PASS"
        with self.assertRaises(ValueError):
            ExperimentManifest.from_dict(row)

    def test_runtime_and_dependency_metadata_are_strings(self):
        with self.assertRaises(ValueError):
            make_manifest().__class__(
                experiment_id="bad", seed=1, budget={}, replay={}, inputs={},
                outputs={}, runtime={"python": 314}, dependencies={}, status="BLOCKED",
            )

    def test_file_round_trip(self):
        manifest = make_manifest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            manifest.write(path)
            self.assertEqual(load_manifest(path).manifest_hash, manifest.manifest_hash)

    def test_quantization_collision_is_explicitly_blocked(self):
        manifest = make_manifest()
        manifest.replay.update({
            "wire_log_hash": "same-wire",
            "raw_replay_hash": "different-raw",
            "collision_policy": "reject_before_replay",
            "collision_witness": True,
        })
        self.assertEqual(ExperimentManifest.from_json(manifest.to_json()).status, "PARTIAL")
        passed = make_manifest("PASS")
        passed.replay.update(manifest.replay)
        with self.assertRaisesRegex(ValueError, "collision witness"):
            passed.validate()


if __name__ == "__main__":
    unittest.main()
