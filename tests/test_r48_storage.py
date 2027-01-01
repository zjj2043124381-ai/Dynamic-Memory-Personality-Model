"""Synthetic retention, exact replay and event-removal checks for R48."""
from copy import deepcopy
from itertools import product
import json
from math import sqrt
import unittest
from unittest.mock import patch

from dmpm.safe_strength import State, predict
from research.round48.storage import audit


FIT = [.5, .8]
WARM = [[1, 0, 1], [2, 0, 1], [3, 0, 1]]
HISTORY = [
    [[], WARM],
    [[[0, 0], [1, 1]], [[4, 1, 0], [5, 0, 0]]],
    [[[0, 1]], []],
    [[[1, 0]], []],
    [[], [[6, 0, 1]]],
]


def size(obj):
    return len(json.dumps(obj, allow_nan=False, separators=(",", ":")).encode())


def snapshot(history, arm):
    out = []
    predict(history, arm, FIT, snapshot=out.append)
    return out[0]


class StorageTests(unittest.TestCase):
    def test_once_only_and_exact_payloads(self):
        rows = deepcopy(HISTORY)
        short = [[[], WARM], [[[0, 1]], []]]
        report = audit((iter(h) for h in [rows, short]), FIT)
        self.assertEqual(rows, HISTORY)
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["release"], "BLOCKED")
        self.assertEqual(report["accounts"], 2)
        self.assertEqual(report["targets"], 5)
        self.assertEqual(report["replayed_targets"], 5)
        self.assertEqual(report["released"], 9)
        self.assertEqual(report["checkpoints"], ["first_target", "end"])
        for label, histories in [("first_target", [short, short]), ("end", [rows, short])]:
            self.assertEqual(report[label]["n"], 2)
            for name, arm in [("compact", "switch"), ("archive", "archive")]:
                lengths = [size(snapshot(h, arm)) for h in histories]
                self.assertEqual(report[label][name+"_bytes"], sum(lengths))
                self.assertEqual(report[label][name+"_peak_bytes"], max(lengths))
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))

    def test_empty_and_unscored(self):
        empty = audit(iter(()), FIT)
        self.assertEqual(empty["accounts"], 0)
        self.assertFalse(any(empty["end"].values()))
        out = audit([[], [[[], [[0, 1, 1], [0, 1, 0]]]]], FIT)
        self.assertFalse(any(out["first_target"].values()))
        self.assertEqual(out["end"]["n"], 2)
        self.assertEqual(out["released"], 2)
        self.assertEqual(out["targets"], 0)

    def test_targets_are_never_written(self):
        other = deepcopy(HISTORY)
        for targets, _ in other:
            for row in targets:
                row[1] = object()  # deliberately not JSON serializable
        self.assertEqual(audit([other], FIT), audit([HISTORY], FIT))
        with self.assertRaisesRegex(ValueError, "three released sources"):
            audit([[[[[0, 1]], WARM]]], FIT)

    def test_rejects_wrong_restored_coefficient(self):
        restore = State.restore

        def broken(obj):
            state = restore(obj)
            state.w = .85
            return state

        with patch.object(State, "restore", side_effect=broken):
            with self.assertRaisesRegex(ValueError, "round trip"):
                audit([HISTORY], FIT)

    def test_detects_post_reload_forecast_drift(self):
        class Broken(State):
            def forecast(self, skill, fit):
                return super().forecast(skill, fit) + (1e-9 if self.n > 3 else 0.)

        with patch.object(State, "restore", side_effect=Broken.restore):
            with self.assertRaisesRegex(ValueError, "resumed forecast"):
                audit([HISTORY], FIT)

    def test_compact_state_cannot_retract_even_a_known_identical_event(self):
        # Same sources, same label totals, same warm-up coefficient.
        # Removing the same first row promotes a different fourth label.
        def run(labels):
            state = State()
            state.update([[j, 0, y] for j, y in enumerate(labels) if y is not None], FIT)
            return state

        x, y = [0, 1, 1, 1, 0], [0, 1, 1, 0, 1]
        a, b = run(x), run(y)
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertEqual(a.forecast(0, FIT), b.forecast(0, FIT))
        c, d = run([None]+x[1:]), run([None]+y[1:])
        self.assertEqual((c.w, d.w), (.72, .85))
        # Relearn the first-three rule after removing the event. Preserving
        # the old coefficient instead defines a different policy.
        self.assertAlmostEqual(c.forecast(0, FIT), sqrt(.25+.72*.11))
        self.assertAlmostEqual(d.forecast(0, FIT), sqrt(.25+.85*.11))
        c.w, d.w = a.w, b.w
        self.assertEqual(c.forecast(0, FIT), d.forecast(0, FIT))

    def test_minimum_collision_for_distinct_sources_on_one_skill(self):
        # After deletion, at least three sources must remain. For n=4,5
        # enumerate all binary histories, fixing the deleted position and
        # label as well as every field of the original compact snapshot.
        for n, expected in ((4, 0), (5, 12)):
            previous = {}
            conflicts = 0
            for labels in product((0, 1), repeat=n):
                events = [[j, 0, y] for j, y in enumerate(labels)]
                old = State()
                old.update(events, FIT)
                for j in range(n):
                    key = j, labels[j], json.dumps(old.snapshot(), sort_keys=True)
                    new = State()
                    new.update(events[:j]+events[j+1:], FIT)
                    p = new.forecast(0, FIT)
                    peers = previous.setdefault(key, [])
                    conflicts += sum(q != p for q in peers)
                    peers.append(p)
            self.assertEqual(conflicts, expected)
