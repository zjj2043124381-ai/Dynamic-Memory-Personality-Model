"""Compatibility checks for dmpm.compat.v1."""
import json, math, re, unittest
from itertools import permutations
from pathlib import Path
from dmpm.compatibility import (SCHEMA, _quantize, canonical_json,
    canonical_log, compatibility_fixture, compatibility_report, digest,
    log_hash, state_from_json, state_hash, state_to_json, MutableStore,
    canonical_replay)
from dmpm.plasticity import Episode, replay


class CompatibilityTests(unittest.TestCase):
    def test_fixture_hashes_agree(self):
        events = compatibility_fixture()
        report = compatibility_report()
        self.assertEqual(report["schema"], SCHEMA)
        self.assertEqual(report["log_hash"], log_hash(events))
        self.assertEqual((report["pure_hash"], report["mutable_hash"], report["json_hash"]),
                         ("7eac10b121b3bb33f17854b59ca0772ab078b2ecd92c65d901601ef0b4069453",) * 3)
        self.assertLessEqual(report["max_json_strength_error"], 5e-13)

    def test_arrival_order_is_stable(self):
        events = compatibility_fixture()
        expected = replay("compat", events, 2)
        for order in permutations(events):
            self.assertEqual(canonical_log(order), canonical_log(events))
            self.assertEqual(replay("compat", order, 2), expected)
            self.assertEqual(MutableStore("compat", order).wire_hash(2), state_hash(expected))

    def test_canonical_replay_matches_wire_fixture(self):
        state = canonical_replay("compat", reversed(compatibility_fixture()), 2)
        self.assertEqual(state_hash(state),
                         "7eac10b121b3bb33f17854b59ca0772ab078b2ecd92c65d901601ef0b4069453")

    def test_json_roundtrip_and_sorted_utf8(self):
        state = replay("compat", compatibility_fixture(), 2)
        payload = state_to_json(state)
        self.assertEqual(payload, canonical_json(json.loads(payload)))
        self.assertEqual(state_hash(state_from_json(payload)), state_hash(state))
        self.assertIn('"schema":"dmpm.compat.v1"', payload)
        self.assertNotIn(" ", payload)

    def test_rust_like_reference_bytes_match(self):
        state = replay("compat", compatibility_fixture(), 2)
        rust_file = Path(__file__).parents[1] / "rust" / "dmpm_compat.rs"
        source = rust_file.read_text(encoding="utf-8")
        match = re.search(r'const SNAPSHOT: &str = r#"(.*?)"#;', source, re.S)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), state_to_json(state))
        self.assertEqual(digest(json.loads(match.group(1))),
                         "7eac10b121b3bb33f17854b59ca0772ab078b2ecd92c65d901601ef0b4069453")

    def test_quantization_half_even(self):
        self.assertEqual(_quantize(0.3), _quantize(0.30000000000000004))
        self.assertEqual(_quantize(0.5e-12), 0)
        self.assertEqual(_quantize(1.5e-12), 2)
        self.assertEqual(_quantize(-0.5e-12), 0)
        self.assertEqual(_quantize(-1.5e-12), -2)
        self.assertEqual(_quantize(0.5 + 0.5e-12), 500000000000)
        self.assertEqual(_quantize(0.5 + 0.501e-12), 500000000001)

    def test_nan_inf_and_noninteger_wire_values_rejected(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                _quantize(value)
            with self.assertRaises(ValueError):
                canonical_json({"x": value})
        for value in (True, False, 1.0, math.nan, math.inf):
            item = {"schema": SCHEMA, "owner": "compat", "traces": [{
                "event": {"owner": "compat", "key": "x", "day_q": 0,
                          "available_q": 0, "cues": ["A"], "value_q": 0,
                          "initial_q": 600000000000},
                "strength_q": value}]}
            with self.assertRaises(ValueError):
                state_from_json(json.dumps(item, allow_nan=True))

    def test_schema_and_duplicate_rejection(self):
        state = replay("compat", compatibility_fixture(), 2)
        item = json.loads(state_to_json(state))
        item["extra"] = 1
        with self.assertRaisesRegex(ValueError, "state fields"):
            state_from_json(json.dumps(item))
        duplicate = json.loads(state_to_json(state))
        duplicate["traces"].append(duplicate["traces"][0])
        with self.assertRaisesRegex(ValueError, "repeated source"):
            state_from_json(json.dumps(duplicate))

    def test_mutable_append_batch_rolls_back(self):
        events = compatibility_fixture()
        store = MutableStore("compat", events[:1])
        with self.assertRaises(ValueError):
            store.append_batch([events[1], events[1]])
        self.assertEqual(store.events, list(events[:1]))

    def test_mutable_append_batch_rejects_wrong_type(self):
        store = MutableStore("compat", compatibility_fixture()[:1])
        before = list(store.events)
        with self.assertRaises(ValueError):
            store.append_batch([object()])
        self.assertEqual(store.events, before)
    def test_quantization_collision_is_rejected_at_wire_boundary(self):
        anchor = Episode("compat", "a", 0, 0, ("A",), 1, 0.9)
        simultaneous = Episode("compat", "b", 0, 0, ("A",), 0, 0.2)
        near_boundary = Episode("compat", "b", 0, 4e-13, ("A",), 0, 0.2)
        first = replay("compat", [anchor, simultaneous], 1)
        second = replay("compat", [anchor, near_boundary], 1)
        self.assertEqual(log_hash([anchor, simultaneous]), log_hash([anchor, simultaneous]))
        with self.assertRaisesRegex(ValueError, "near-collision"):
            canonical_log([anchor, near_boundary])
        with self.assertRaisesRegex(ValueError, "near-collision"):
            log_hash([anchor, near_boundary])
        with self.assertRaisesRegex(ValueError, "near-collision"):
            canonical_replay("compat", [anchor, near_boundary], 1)
        self.assertNotEqual(state_hash(first), state_hash(second))
        self.assertEqual(next(t.strength for t in first.traces if t.event.key == "a"), 0.9)
        self.assertAlmostEqual(next(t.strength for t in second.traces if t.event.key == "a"), 0.94675)

    def test_mutable_append_batch_rejects_wrong_owner(self):
        store = MutableStore("compat")
        foreign = Episode("other", "x", 0, 0, ("A",), 0)
        with self.assertRaises(ValueError):
            store.append_batch([foreign])


if __name__ == "__main__":
    unittest.main()
