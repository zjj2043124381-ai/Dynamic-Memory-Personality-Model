"""Synthetic probes for transfer stratification and full-path accounting."""
from copy import deepcopy
import json
from unittest import TestCase

from research.round68 import transfer as t


A, B = [0, 0, -1, 0], [0, 0, -1, 1]
U, V = [0, 2, -1, 0], [1, 9, -1, 0]


def model():
    head = dict(arm="memory", keys=[A, B], offset=[.5, .6], beta=[0.]*5,
                prior=[.5, .5], frozen=True)
    return {k: dict(arm=k, fine=head) for k in ("reserve", "fixed", "memory")}


def packet(*pairs):
    return dict(schema="r66-frozen-v1", stage="test",
                rows=[[1, f"private{i}", "test", a, b] for i, (a, b) in enumerate(pairs)])


class TransferTests(TestCase):
    def test_novel_then_repeated_never_creates_feedback(self):
        data = packet(([], [[U, 0], [U, 1]]), ([[U, 1]], [[U, 0]]),
                      ([[U, 0], [U, 1]], [[U, 0]]), ([[A, 0], [A, 1]], [[A, 0]]))
        result = t.report(data, model())
        for group in ("unfitted_first", "unfitted_repeat", "unfitted_prior", "unfitted_conflict",
                      "fitted_conflict"):
            self.assertEqual(result["panels"][group]["events"], 1)
        self.assertEqual(result["panels"]["short"]["people"], 4)
        self.assertEqual(result["panels"]["cold"]["people"], 1)
        self.assertEqual(result["charges"]["reserve"]["moves"], 0)
        self.assertNotIn("private", json.dumps(result, allow_nan=False))

    def test_original_balance_not_reset_per_stratum(self):
        history = [[B, 1]]*5
        data = packet((history, [[A, 0], [A, 0], [A, 0], [B, 1]]))
        result = t.report(data, model())
        full = result["panels"]["fitted_prior"]["contrasts"]["memory"]["delta"]
        alone = t.report(packet((history, [[B, 1]])), model())
        self.assertGreater(alone["panels"]["all"]["contrasts"]["memory"]["delta"], .001)
        self.assertAlmostEqual(full, 0.)
        for arm in result["charges"].values():
            self.assertLessEqual(arm["max_ticks"], result["cap_ticks"])

    def test_unfitted_history_can_trigger_only_open_sparse(self):
        heads = model()
        heads["memory"]["fine"]["beta"][-1] = .3
        result = t.report(packet(([[B, 0]]*4+[[U, 1]], [[U, 0]])), heads)
        self.assertEqual(result["charges"]["reserve"]["moves"], 0)
        self.assertEqual(result["charges"]["sparse"]["moves"], 0)
        self.assertEqual(result["charges"]["sparse_open"]["moves"], 1)
        self.assertGreater(result["panels"]["all"]["contrasts"]["sparse_open"]["delta"], 0)

    def test_masks_preserve_shrinkage_denominators(self):
        heads = model()
        heads["memory"]["fine"]["beta"][0] = .2
        panel = t.report(packet(([[A, 1], [B, 1], [U, 0], [V, 1]], [[A, 0]])), heads)
        values = panel["panels"]["all"]["contrasts"]
        for name, residual in zip(t.MASKS, (.5, 1.5, .5), strict=True):
            self.assertAlmostEqual(values[name]["delta"], (.5+.2/12)**2-(.5+.2*residual/12)**2)

    def test_remapping_direct_and_carryover(self):
        history = [[V, 0]]*5
        x, z = [0, 3, -1, 0], [0, 3, -1, 1]
        heads = model()
        fine = heads["memory"]["fine"]
        fine["keys"].extend([x, z])
        fine["prior"].extend([.5, .5])
        fine["offset"].extend([.5, .6])
        native = packet((history, [[U, 0], [U, 0], [U, 0], [z, 1]]))
        alternate = packet((history, [[A, 0], [A, 0], [A, 0], [z, 1]]))
        result = t.report(native, heads, alternate)
        self.assertEqual(result["panels"]["new_support"]["events"], 3)
        self.assertEqual(result["panels"]["same_support"]["events"], 1)
        self.assertGreater(result["panels"]["new_support"]["contrasts"]["remap"]["delta"], 0.)
        self.assertLess(result["panels"]["same_support"]["contrasts"]["remap"]["delta"], 0.)

    def test_pairing_rejects_wrong_labels_people_and_renames(self):
        source = packet(([], [[U, 1], [U, 0]]))
        for other in (packet(([], [[U, 0], [U, 0]])), packet(([], [[U, 1], [A, 0]])),
                      packet(([], [[U, 1]])), packet(([], [[V, 1], [V, 0]]))):
            with self.assertRaises(ValueError):
                t.report(source, model(), other)
        renamed = deepcopy(source)
        renamed["rows"][0][1] = "other"
        with self.assertRaises(ValueError):
            t.report(source, model(), renamed)
        with self.assertRaises(ValueError):
            t.report(packet(), model())

    def test_same_pupil_weight_regardless_of_question_count(self):
        x = t._summary({"memory": [[.01]*5, [-.02]]})
        self.assertAlmostEqual(x["contrasts"]["memory"]["positive"], .005)
        self.assertAlmostEqual(x["contrasts"]["memory"]["delta"], -.005)
        self.assertEqual(x["contrasts"]["memory"]["harmed"], 1)
