"""Post-lock equivalence and state isolation for the R57 compact worker."""
from itertools import product
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from dmpm import forward_memory as ref
from research.round57 import compact


class CompactChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(compact.__file__).with_name("lock.json")
        cls.model = json.loads(path.read_bytes())["models"]["1"]

    def test_binary_paths_group_revision_and_eviction(self):
        rows = [[0, [(i, i % 4, v) for i, v in enumerate(bits)]]
                for bits in product((0, 1), repeat=10)]
        self.assertEqual(compact.check(rows, self.model),
                         {"people": 1024, "predictions": 9216, "exact": True})

    def test_lookup_prepared_once_per_loss_call_and_not_reused(self):
        rows = [(0, [(i, i, i % 2) for i in range(20)])] * 3
        with patch.object(compact, "_prepare", wraps=compact._prepare) as build:
            for _ in range(2):
                compact.losses(rows, self.model, "compact")
            self.assertEqual(build.call_count, 2)

    def test_fallback_probe_ties_and_budget(self):
        good = (.001, .1, .001)
        tie = (ref.PROBE, 0., 0.)
        rows = [[0, [(i, i, 0) for i in range(40)]]]
        for moments in ((good, good), (tie, good), (good, tie)):
            model = {"mu": .9, "table": {"dir1": moments, "dir-1": moments}}
            self.assertTrue(compact.check(rows, model)["exact"])
            original = list(ref.run(rows[0][1], model, "forward", True))
            self.assertIn("budget" if moments == (good, good) else
                          "current" if moments[0] == tie else "future",
                          {e.reason for e in original})

    def test_model_and_reference_paths_are_unchanged(self):
        rows = [(0, [(i, i % 3, i % 2) for i in range(17)])]
        self.assertEqual(compact.subset(self.model, "compact"), ref.subset(self.model, "forward"))
        for arm in ("forward", "window"):
            self.assertEqual(compact.losses(rows, self.model, arm), ref.losses(rows, self.model, arm))
        with self.assertRaises(ValueError):
            compact.losses(rows, self.model, "unknown")

    def test_check_rejects_trace_or_worker_drift(self):
        rows = [(0, [(0, 0, 1), (1, 1, 0)])]
        with patch.object(compact, "_stream", return_value=iter([(.5, 0, ref.PROBE)])):
            with self.assertRaisesRegex(ValueError, "decision mismatch"):
                compact.check(rows, self.model)
        with patch.object(compact, "losses", side_effect=[[.5], [.5+1e-15]]):
            with self.assertRaisesRegex(ValueError, "mean mismatch"):
                compact.check(rows, self.model)
