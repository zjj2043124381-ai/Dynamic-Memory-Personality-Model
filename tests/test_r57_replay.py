"""Synthetic R57 packets only. Never open an external archive in these tests."""
import csv
import io
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from research.round57.replay import rebuild


NAME = "XES3G5M/question_level/test_quelevel.csv"
HEADER = ["timestamps", "concepts", "fold", "responses", "uid", "questions"]


def record(uid, stamps="1,2", questions="3,1", concepts="2,4", answers="1,0"):
    return [stamps, concepts, -1, answers, uid, questions]


class PacketTests(unittest.TestCase):
    def packet(self, rows, copies=1, header=HEADER):
        text = io.StringIO(newline="")
        csv.writer(text).writerows([header, *rows])
        raw = text.getvalue().encode("utf-8-sig")
        with TemporaryDirectory() as work:
            path = Path(work) / "synthetic.tar.gz"
            with tarfile.open(path, "w:gz") as tar:
                for name in [NAME.replace("test_", "test_window_sequences_")] + copies*[NAME]:
                    item = tarfile.TarInfo(name)
                    item.size = len(raw)
                    tar.addfile(item, io.BytesIO(raw))
            return rebuild(path)

    def test_numeric_account_order_and_ties_before_labels(self):
        # Even q=2 is removed before sorting. First q=3 at t=4 beats a later
        # q=3 with a lower concept and label. Zero remains a valid KC.
        rows = [record(10), record(3, "4,4,4,4,2", "9,3,2,3,7",
                                   "7,10_2,1,1,9_0", "0,1,1,0,0")]
        self.assertEqual(self.packet(rows),
                         [[1, [[7, 0, 0], [3, 2, 1]]], [0, [[3, 2, 1], [1, 4, 0]]]])

    def test_padding_filter_and_singletons(self):
        rows = [record(8, "-1,0,1,2,3", "-1,1,8,9,5", "-1,1,2,1,2", "-1,1,0,1,1"),
                record(7, "0,1"), record(6, "2,2"), record(5, questions="2,2")]
        self.assertEqual(self.packet(rows), [[0, [[9, 1, 1], [5, 2, 1]]]])

    def test_cap_applies_after_parity_filter_and_chronological_sort(self):
        times = range(51, 0, -1)
        join = lambda f: ",".join(str(f(t)) for t in times)
        row = record(2, join(int), join(lambda t: 2*t+1 if t > 3 else 2),
                     join(int), join(lambda t: t % 2))
        self.assertEqual(self.packet([row]), [[0, [[2*t+1, t, t % 2] for t in range(4, 44)]]])

    def test_malformed_axis_or_score(self):
        for row in (record(4, concepts="2"), record(4, answers="0,2"),
                    record(4, concepts="0,-1")):
            with self.assertRaises(ValueError):
                self.packet([row])

    def test_repeated_numeric_id_before_support_filter(self):
        with self.assertRaisesRegex(ValueError, "duplicate user"):
            self.packet([record("05", "1,1"), record(5)])

    def test_unambiguous_source_and_restore_limit(self):
        before = csv.field_size_limit()
        for copies in (0, 2):
            with self.assertRaisesRegex(ValueError, "original test table"):
                self.packet([record(1)], copies)
        with self.assertRaisesRegex(ValueError, "ambiguous columns"):
            self.packet([], header=HEADER+["uid"])
        self.assertEqual(csv.field_size_limit(), before)
