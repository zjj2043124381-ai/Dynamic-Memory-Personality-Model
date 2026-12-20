"""Simulated list experiments with no actual words or identifiers."""

import csv
import io
from unittest.mock import patch
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import recognition as r


def fake(n=40):
    rng = np.random.default_rng(4981)
    data = np.empty((n, 5, 4, 5), int)
    for i in range(n):
        data[i, :, :, 0] = rng.permutation(20).reshape(5, 4)
        for j, slots in enumerate(r.SLOTS, start=1):
            data[i, :, :, j] = rng.integers(slots+1, size=(5, 4))
    return data


def panels():
    rows = []
    for i in range(20):
        k = 0
        for kind, n in enumerate(r.SLOTS, start=1):
            for _ in range(n):
                rows.append([1, i+5, r.DELAYS[i%4], f"{i:02}", kind, i%2, k])
                k += 1
    return rows


def stream(rows):
    f = io.StringIO()
    writer = csv.writer(f, delimiter=";")
    writer.writerow(["participant_id", "trial_number", "retention_interval", "critical_item",
                     "type_of_item", "response", "item_id"])
    writer.writerows(rows)
    f.seek(0)
    return f


@unittest.skipIf(np is None, "optional NumPy dependency")
class RecognitionTests(unittest.TestCase):
    def test_read_screen_as_unit(self):
        a = r.counts(stream(panels()[::-1]))
        self.assertEqual(a.shape, (1, 5, 4, 5))
        self.assertEqual(a[0, 4, 3].tolist(), [19, 1, 3, 2, 2])
        self.assertEqual(a[0, 0, 0].tolist(), [0, 0, 0, 0, 0])
        not_used = panels()
        for v in not_used[:8]:
            v[2] = 3
        with self.assertRaises(ValueError):
            r.counts(stream(not_used))

    def test_incomplete_or_mixed_input(self):
        for bad in (panels()[1:], panels()[:-8], panels()+panels()[:1]):
            with self.assertRaises(ValueError):
                r.counts(stream(bad))
        for column, val in [(2, 8), (3, ""), (4, 5), (5, 2), (6, "")]:
            rows = panels()
            rows[0][column] = val
            with self.assertRaises(ValueError):
                r.counts(stream(rows))
        with patch("pathlib.Path.read_bytes", return_value=b"other"):
            with self.assertRaisesRegex(ValueError, "v4"):
                r.load("file")

    def test_balanced_panels(self):
        a = fake()
        a[0, 0, 2, 0] = a[0, 0, 3, 0]
        with self.assertRaises(ValueError):
            r.examples(a)
        for i, slots in enumerate(r.SLOTS, 1):
            a = fake()
            a[3, 0, 0, i] = slots + 1
            with self.assertRaises(ValueError):
                r.examples(a)

    def test_no_leak_from_any_current_option_or_other_screen(self):
        a = fake()
        before = r.examples(a)
        a[:, 4, :, 1:] = np.array(r.SLOTS)-a[:, 4, :, 1:]
        after = r.examples(a)
        for key in before.x:
            np.testing.assert_array_equal(before.x[key], after.x[key])
        final = before.block == 4
        np.testing.assert_array_equal(before.y[final], 1-after.y[final])

    def test_two_preceding_blocks_only(self):
        a = fake()
        before = r.examples(a)
        a[0, 0, 2, 1] = 1-a[0, 0, 2, 1]
        after = r.examples(a)
        self.assertTrue((before.x["errors"][:4] != after.x["errors"][:4]).any())
        for key in before.x:
            np.testing.assert_array_equal(before.x[key][4:], after.x[key][4:])

    def test_list_person_and_time_exclusions(self):
        ex = r.examples(fake())
        for unseen in (False, True):
            used = np.zeros(len(ex.y), int)
            for train, test in r.splits(ex, unseen):
                self.assertTrue(np.all(ex.block[train] < ex.block[test].min()))
                self.assertFalse(set(ex.person[train]) & set(ex.person[test]))
                if unseen:
                    excluded = set(ex.lists[test])
                    self.assertFalse(excluded & set(ex.lists[train]))
                    self.assertFalse(excluded & set(ex.history[train].ravel()))
                used[test] += 1
            np.testing.assert_array_equal(used, ex.block == 4)

    def test_rates_and_recent_direction(self):
        data = fake()
        block = data[0, 2:4, :, 1:]
        block[:] = 0
        block[1, 0, :] = r.SLOTS
        ex = r.examples(data)
        np.testing.assert_allclose(ex.x["joint"][8, -4:], .125)
        np.testing.assert_allclose(ex.x["recent"][8, -4:], .25)
        np.testing.assert_allclose(ex.x["matched"][8, -4:], .375)
        np.testing.assert_allclose(ex.x["matched"][9, -4:], -.125)

    def test_total_and_hits_span_same_columns(self):
        ex = r.examples(fake())
        old = ex.x["joint"][:, -1]
        lure, rel, unrel = ex.x["errors"][:, -3:].T
        np.testing.assert_allclose(ex.x["total"][:, -1], 3*old+lure+2*rel+2*unrel)

    def test_sign_table_keeps_ties(self):
        data = fake(8)
        data[..., 1:] = 0
        data[0, 0, 0, 2] = 1
        data[0, 0, 3, 1] = 1
        data[1, 0, 0, 1] = 1
        data[1, 0, 3, 2] = 1
        table = r.description(data.astype(np.uint8))["signs"]
        self.assertEqual(table, [[1, 0, 0], [0, 6, 0], [0, 0, 1]])

    def test_person_refit_reproducible(self):
        data = fake()
        report = r.study(data, draws=4)
        self.assertEqual(report["intervals"], r.refit(data, 4))
        self.assertEqual(report["test"], 160)
        self.assertEqual(len(report["intervals"]), 4)
        self.assertEqual(report["main"].keys(), report["new_list"].keys())
        for section in ("main", "new_list"):
            row = report[section]
            self.assertAlmostEqual(row["gain"], row["means"]["errors"]-row["means"]["joint"])
            self.assertAlmostEqual(row["gain"], np.mean(row["by_delay"]))
        for bad in (-1, 1, True, 2.2):
            with self.assertRaises(ValueError):
                r.study(data, bad)
