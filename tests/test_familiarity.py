import importlib.util
import unittest

from dmpm.familiarity import bounds, cells, differences


def panel():
    for h in range(1, 5):
        for old in (False, True):
            for truth in (False, True):
                for k in range(8):
                    item = (h, old, truth, k)
                    yield ("a", item, h, old, truth, 2 + int(truth) + 3 * int(old))


class FamiliarityTest(unittest.TestCase):
    def test_shift_is_not_discrimination(self):
        r = differences(cells(panel())["a", 1])
        self.assertEqual(r["rating"], 3)
        self.assertEqual(r["true_at_least_5"], 1)
        self.assertEqual(r["false_at_least_5"], 1)
        self.assertEqual(r["auc"], 0)
        self.assertEqual(r["separation"], 0)

    def test_ties_and_rank_reversal(self):
        a = cells(panel())["a", 1]
        a[True, False] = [6] * 8
        self.assertEqual(differences(a)["auc"], -.5)
        a[True, False] = [7] * 8
        d = differences(a)
        self.assertGreater(d["rating"], 0)
        self.assertEqual(d["auc"], -1)

    def test_missing_repeated_and_nonbinary(self):
        rows = list(panel())
        for bad in ([], rows[1:], rows + rows[:1],
                    rows[:-1] + [("a", rows[0][1], 4, True, True, 4)],
                    rows[:-1] + [("a", "end", 4, 1, True, 4)],
                    rows[:-1] + [("a", "end", 4, True, True, 8)],
                    rows[:-1] + [("a", "end", 4, True, True, 3.2)],
                    rows[:-1] + [("a", "end", 0, True, True, 2)]):
            with self.assertRaises(ValueError):
                cells(bad)

    def test_missing_cohort(self):
        self.assertEqual(bounds(4, 3, 1, 6), [-.75, 2.25])
        self.assertEqual(bounds(4, 4, .5, 6), [.5, .5])
        with self.assertRaises(ValueError):
            bounds(4, 5, 0, 1)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_shared_item_weights(self):
        from dmpm.familiarity import crossed
        rows = list(panel())
        out = crossed(rows, 21)
        self.assertEqual(out["rating"], [3, 3])
        self.assertEqual(out["auc"], [0, 0])
        self.assertEqual(out, crossed(reversed(rows), 21))
        with self.assertRaises(ValueError):
            crossed(rows[:-1], 1)
        with self.assertRaises(ValueError):
            crossed(rows, 0)
        # Shared stimulus IDs may not switch historical truth labels.
        swap = [("b", k, h, old, not label, rating)
                for _, k, h, old, label, rating in rows]
        with self.assertRaises(ValueError):
            crossed(rows + swap, 2)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_person_reuse_order_and_dropout(self):
        from dmpm.familiarity import analyze
        x = list(panel())
        self.assertEqual(analyze(x, 130)["pointwise95"]["rating"], [3, 3])
        y = [("b", k, h, old, lab, 4) for _, k, h, old, lab, _ in x if h == 1]
        r = analyze(x + y, 0)
        self.assertEqual(r, analyze(reversed(x + y), 0))
        self.assertEqual(r["observed"], [2, 1, 1, 1])
        self.assertEqual(r["equal_phase"]["rating"], 2.625)
        with self.assertRaises(ValueError):
            analyze([row for row in x if row[2] != 4], 0)
        with self.assertRaises(ValueError):
            analyze(x, -1)
