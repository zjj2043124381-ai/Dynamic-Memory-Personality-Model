"""Synthetic arrival checks; no real data or network required."""
from collections import Counter
from io import BytesIO
from pathlib import Path
import json
import unittest

from research.round48.arrival import _account, _read, compare, quarter, CUT


class ArrivalTests(unittest.TestCase):
    def test_clocks(self):
        self.assertEqual(quarter(b"2019-01-01 00:00:00 UTC"), CUT*96)
        self.assertEqual(quarter(b"2019-01-01 23:45:00 UTC"), CUT*96+95)
        for s in (b"2019-01-01 00:05:00 UTC", b"2019-01-01 00:00:01 UTC",
                  b"2019-01-01 00:00:00", b"2019-02-29 00:00:00 UTC"):
            with self.assertRaises(ValueError):
                quarter(s)

    def test_first_tie_excludes_entire_key(self):
        d = CUT*96
        records = [(0, d), (1, d), (2, d), (3, d), (4, d+96), (4, d+96),
                   (4, d+97), (5, d+96), (5, d+97), (6, d+96), (7, d+96)]
        by = {i: i for i in range(8)}
        by[6] = None
        dropped = Counter()
        group, count, entry = _account(records, "A", by, "CCCAAAAB", dropped)
        self.assertEqual(group, "A")
        self.assertEqual(count, dict(steps=1, days=1, context=3, same_day=0))
        self.assertEqual(entry, (("A", CUT+1, "3-5"), d+96))
        self.assertEqual(dropped, dict(early=1, repeated=3, earliest_tied=1, ambiguous=1, sealed=1))

    def test_context_duplicates_and_same_day_ineligible(self):
        d = CUT*96
        parents = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 3, 6: 3}
        records = [(0, d), (1, d), (2, d), (3, d+96), (4, d+97), (5, d+193), (6, d+192)]
        dropped = Counter()
        _, count, first = _account(records, "B", parents, "CCCB", dropped)
        self.assertEqual(first, (("B", CUT+2, "3-5"), d+192))
        self.assertEqual(dropped["early"], 1)
        self.assertEqual(count["steps"], 2)

    def test_early_account_from_omitted_problem(self):
        d = CUT*96
        dropped = Counter()
        r = _account([(1, d-1), (2, d)], "A", {1: None, 2: 1}, "CC", dropped)
        self.assertEqual(r, ("empty_fit", 0, None))
        self.assertEqual(dropped, {"ambiguous": 1, "outside_time": 1})

    def test_prefix_change_and_same_bucket(self):
        # A tied four-person batch has no invented arrival order.
        snap = compare({0: [10, 10, 10, 10], 1: [11, 12, 13, 14], 2: [11, 11, 11]})
        self.assertEqual(snap["daily"]["covered"], 8)
        self.assertEqual(snap["daily"]["slots"], 2)
        self.assertEqual(snap["within_bucket"]["covered"], 4)
        self.assertEqual(snap["within_bucket"]["slots"], 1)
        self.assertEqual(snap["change"]["cells_gain_slots"], 1)
        self.assertEqual(snap["change"]["no_slot_yet"], 3)
        self.assertEqual(snap["change"]["different_probability"], 3)

    def test_read_only_metadata(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("packed replay requires NumPy")
        prefix = b"timestamp_TW,uuid,ucid,upid,ignored\n"
        for c in (b"u", b"v"):
            prefix += b"2019-01-01 00:00:00 UTC," + b"a"*44 + b"," + c + b"," + b"q"*44 + b","
            prefix += b"\xff,not-a-label\n"
        packed, bounds, banks, parents = _read(BytesIO(prefix), {b"u": 0, b"v": 1}, 2)
        self.assertEqual((len(packed), bounds, len(banks), parents), (2, [0, 2], 1, {0: None}))

    def test_public_aggregates(self):
        root = Path(__file__).resolve().parents[1]/"research"/"round48"
        r = json.loads((root/"arrival.json").read_bytes())
        self.assertEqual((r["status"], r["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(r["fit_rows"], 2719086)
        self.assertEqual(r["removed_problems"], 787)
        self.assertEqual(r["dropped"]["earliest_tied"], 84275)
        self.assertEqual([r["flow"][s] for s in "AB"], [5599, 5544])
        self.assertEqual([r["support"][s]["steps"] for s in "AB"], [284803, 323477])
        self.assertEqual(r["all"]["daily"], dict(cells=907, eligible=11143, covered=10826,
                                                 opportunity_cells=735, no_opportunity=317, slots=2460))
        self.assertEqual(r["all"]["change"]["different_probability"], 9359)
        self.assertEqual(r["all"]["change"]["no_slot_yet"], 2001)
        self.assertEqual(r["all"]["within_bucket"],
                         dict(cells=8597, eligible=11143, covered=934, opportunity_cells=199,
                              no_opportunity=10209, slots=207))
        for panel in ("daily", "within_bucket"):
            for partition in ("by_bank", "by_support"):
                for key, count in r["all"][panel].items():
                    self.assertEqual(count, sum(v[panel][key] for v in r[partition].values()))
