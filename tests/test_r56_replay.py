"""Synthetic sources only. No student files are needed for these tests."""
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from research.round56.replay import rebuild


KEYS = ("school_id", "user_id", "problem_id", "template_id")
FIELDS = KEYS + ("order_id", "original", "answer_type", "correct")
MEMBER = "2012-2013-data-with-predictions-4-final.csv"


def table(columns, rows):
    out = io.StringIO(newline="")
    csv.writer(out).writerows([columns, *rows])
    return out.getvalue().encode("latin1")


def event(s=9, u=6, p=7, t=8, order=1, y=0, original=1, kind="algebra"):
    return (s, u, p, t, order, original, kind, y)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Intentionally incomplete rows. Each column alone must exile its key.
        (self.root / "skill.dat").write_bytes(table(
            KEYS + ("original",), [("01", "", 0, "NA", 0), ("", 2, "", 0, 1)]))
        with ZipFile(self.root / "r47.zip", "w") as z:
            z.writestr(MEMBER, table(KEYS[::-1] + ("note",), [
                ("", 3, "", "", "a,b"), ("004", "", "", "", "a\nb")]))
            z.writestr("unrelated.csv", table(KEYS, [(9, 6, 7, 8)]))

    def run_packet(self, rows):
        (self.root / "non-full.csv").write_bytes(table(FIELDS, rows))
        return rebuild(self.root)

    def test_exclude_each_identifier_before_reading_outcomes(self):
        rows = [event(s=1, y="?"), event(u="002", y="?"), event(p=3, y="?"),
                event(t=4, y="?"), event(p=0, y="?"), event(order=-2, y="?"),
                event(s="3.0", y="?"), event(y="?", original=0),
                event(kind="open_response", y="?")]
        self.assertEqual(self.run_packet(rows), [])

    def test_namespaces_numeric_sort_and_ordinal_reindex(self):
        rows = [event(10, 11, order=15), event(10, 11, order=3, y=1),
                event(2, 1, 4, 3, 31, 1), event(2, 1, 4, 3, 9, 0),
                event(2, 12, order=2, y=1), event(2, 12, order=9, y=1),
                event(10, 15), event(2, 5, order=11), event(2, 5, order=3)]
        self.assertEqual(self.run_packet(rows), [
            [2, [[0, 0, 0], [1, 0, 1]]], [2, [[0, 0, 0], [1, 0, 0]]],
            [2, [[0, 0, 1], [1, 0, 1]]], [10, [[0, 0, 1], [1, 0, 0]]]])

    def test_duplicate_order(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_packet([event(), event(order="01", y=1)])

    def test_cross_school_even_for_singletons(self):
        with self.assertRaisesRegex(ValueError, "cross-school"):
            self.run_packet([event(), event(s=10, order=2)])

    def test_invalid_label_and_restore_limit(self):
        old = csv.field_size_limit()
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            self.run_packet([event(y="0.5")])
        self.assertEqual(csv.field_size_limit(), old)

    def test_ambiguous_header(self):
        (self.root / "skill.dat").write_bytes(table(KEYS + ("school_id",), []))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.run_packet([])

    def test_wide_field_and_blank_lines(self):
        (self.root / "skill.dat").write_bytes(
            table(KEYS + ("other",), [(1, 2, 3, 4, "á" * 140000)]) + b"\r\n")
        self.assertEqual(self.run_packet([event(), event(order=3)]),
                         [[9, [[0, 0, 0], [1, 0, 0]]]])
