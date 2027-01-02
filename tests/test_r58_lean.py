"""R58 post-lock lean path, exact prediction and cost-accounting invariants."""
from itertools import product
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from dmpm import recoverable as ref
from research.round58 import lean


def toy(winner):
    prior = {"weights": [int(p == .5) for p in ref.GRID], "home": 0.}
    row = {b: [.02 if b == winner else .01, 0., 0.] for b in ref.BRANCHES}
    if winner == "decline":
        row["exit"] = [.01, .5, .02]
    return {"prior": prior, "table": {f"{s}/{j}/pool": row
            for s, j in product((-1, 1), range(3))}}


class LeanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(lean.__file__).with_name("lock.json")
        cls.model = json.loads(path.read_bytes())["models"]["1"]

    def test_binary_histories_and_venues(self):
        rows = [(0, [(i % 2, v) for i, v in enumerate(bits)])
                for bits in product((0, 1), repeat=10)]
        self.assertEqual(lean.check(rows, self.model),
                         dict(people=1024, predictions=9216, exact=True))

    def test_truncated_blocks_fallback_and_retreat(self):
        seq = [(0, int(b)) for b in "111000111000"]
        rows = [(0, seq[:n]) for n in range(2, len(seq)+1)]
        for winner in (*ref.BRANCHES, "decline", "tie"):
            self.assertTrue(lean.check(rows, toy(winner))["exact"])
        hold = lean._batch(seq, lean._prepare(toy("hold")), True)
        self.assertEqual([t[1] for t in hold[2:5]], [.003, .003, .0015])
        self.assertEqual(hold[5][2], 0.)
        self.assertEqual(lean._batch(seq, lean._prepare(toy("decline")), True)[2],
                         (.5, 0., ref.PROBE))
        self.assertEqual(lean._batch(seq, lean._prepare(toy("tie")), True)[3][2], 0.)

    def test_no_current_or_suffix_feedback_in_prices_or_actions(self):
        seq = [(int(i % 3 == 0), int(i % 5 < 3)) for i in range(24)]
        plan = lean._prepare(self.model)
        baseline = lean._batch(seq, plan, True)
        for n in range(1, len(seq)):
            suffix = seq[:n] + [(seq[n][0], 1-seq[n][1])]
            self.assertEqual(lean._batch(suffix, plan, True), baseline[:n])

    def test_no_cached_people_or_hidden_compiler(self):
        rows = [(0, [(i % 2, i % 3 == 0) for i in range(18)])] * 3
        with patch.object(lean, "_prepare", wraps=lean._prepare) as build, \
                patch.object(ref, "Decision", side_effect=AssertionError):
            for _ in range(2):
                lean.losses(rows, self.model, "lean")
            self.assertEqual(build.call_count, 2)

    def test_model_identity_and_unmodified_references(self):
        rows = [(0, [(i % 2, i % 2) for i in range(14)])]
        self.assertEqual(lean.subset(self.model, "lean"), ref.subset(self.model, "adaptive"))
        with patch.object(ref, "fit", return_value={}) as fit:
            lean.fit({}, "lean")
            fit.assert_called_once_with({}, "adaptive")
        for arm in lean.ARMS[1:]:
            self.assertEqual(lean.losses(rows, self.model, arm), ref.losses(rows, self.model, arm))
        with self.assertRaises(ValueError):
            lean.losses(rows, self.model, "other")

    def test_reject_decision_or_worker_drift(self):
        rows = [(0, [(0, 0), (1, 1)])]
        with patch.object(lean, "_batch", return_value=[(.5, 0., ref.PROBE)]):
            with self.assertRaisesRegex(ValueError, "decision mismatch"):
                lean.check(rows, self.model)
        with patch.object(lean, "losses", side_effect=[[.5], [.5+1e-15]]):
            with self.assertRaisesRegex(ValueError, "mean mismatch"):
                lean.check(rows, self.model)
