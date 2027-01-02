"""Metadata-only tests. No workbook, answer values or response records."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from research.round68 import catalog as c


def sheet(grade=4):
    header, row = [None]*22, [None]*22
    for i, title in c.HEADERS.items():
        header[i] = title
    row[0], row[1], row[4], row[5] = "one", "two", "M", grade
    row[10], row[11], row[13] = "  Composite  Domain", "Example Area", "Doing"
    row[16:19], row[20] = [1, "MC", 4], "Yes"
    return header, row


class CatalogTests(TestCase):
    def test_unused_columns_are_never_dereferenced(self):
        class Guard:
            def __init__(self, row):
                self.row = row

            def __getitem__(self, i):
                if i not in c.HEADERS:
                    raise AssertionError("forbidden metadata")
                return self.row[i]
        entries, ids = c._select(map(Guard, sheet()), 4, {"one": 1, "two": 1})
        self.assertEqual(ids, {"one", "two"})
        self.assertEqual(entries, [("M", "composite domain", "doing", "Example Area")])

    def test_exclude_noneligible_before_looking_up_variables(self):
        header, row = sheet()
        for field, value in ((4, "X"), (16, 2), (17, "CR"), (18, 3), (20, "No")):
            other = list(row)
            other[field] = value
            other[0] = None
            items, _ = c._select(iter([header, other, row]), 4, {"one": 1, "two": 1})
            self.assertEqual(len(items), 1)

    def test_schema_duplicates_and_codebook_mismatch_fail(self):
        h, x = sheet()
        labels = {"one": 1, "two": 1}
        for rows, names in (([h, x, x], labels), ([h, x], dict(labels, one=2)),
                            ([h, x], {"one": 1}), (sheet(8), labels), ([h], labels)):
            with self.assertRaises(ValueError):
                c._select(iter(rows), 4, names)
        h[0], h[1] = h[1], h[0]
        with self.assertRaises(ValueError):
            c._select(iter((h, x)), 4, labels)

    def test_shared_index_preserves_lower_first_occurrence_and_masks_topic(self):
        a = c._Entry("M", "d", "x", "new")
        b = c._Entry("S", "d", "y", "new")
        u = c._Entry("M", "d", "x", "other")
        low, high = c._project([a, b], [b, u, b], "strict")
        self.assertEqual(low, [[0, 0, -1, 0], [1, 1, -1, 1]])
        self.assertEqual(high, [low[1], low[0], low[1]])
        self.assertEqual(c._project([a, b], [u, b], "strict")[0], low)
        with self.assertRaises(ValueError):
            c._project([a], [b], "fuzzy")

    def test_only_explicit_word_order_sensitivity(self):
        lower = [c._Entry("M", "measurement and geometry", "x", "new"),
                 c._Entry("S", "physical science", "x", "new")]
        upper = [c._Entry("M", "geometry and measurement", "x", "new"),
                 c._Entry("S", "physics", "x", "new")]
        low, high = c._project(lower, upper, "strict")
        self.assertNotEqual(low[0], high[0])
        low, high = c._project(lower, upper, "geometry")
        self.assertEqual(low[0], high[0])
        self.assertNotEqual(low[1], high[1])

    def test_aggregate_support_distinguishes_topic_and_item_counts(self):
        e = c._Entry("M", "d", "x", "private")
        other = c._Entry("M", "d", "x", "Private")
        fresh = c._Entry("M", "z", "x", "never")
        with patch.object(c, "_load", return_value=([e, other], [fresh, fresh, other])):
            answer = c.report(None)
            self.assertEqual(c.project(None)[0], [[0, 0, -1, 0]]*2)
        self.assertEqual(answer["area_names"]["original"]["lower"], 2)
        self.assertEqual(answer["area_names"]["casefold"]["lower"], 1)
        self.assertEqual(answer["strict"]["visible"]["unseen_items"], 2)
        self.assertEqual(answer["strict"]["visible"]["unseen_keys"], 1)
        self.assertNotIn("private", str(answer))

    def test_digest_checked_before_parsing(self):
        with TemporaryDirectory() as folder:
            Path(folder, next(iter(c.HASHES))).write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "source drift"):
                c.project(folder)
