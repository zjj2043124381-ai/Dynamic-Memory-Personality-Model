"""Synthetic R83 tests only. Never read an educational archive."""
import hashlib
import math
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

from research.round83 import source as r


def fake_buffer(panel, values):
    raw = bytearray(155000)
    for i, (s, p, x, y) in enumerate(values):
        cols = (((51, ">i", s), (17013, ">i", p), (100337, ">d", x), (35377, ">d", y))
                if panel == "tutorial" else (
                    (51, ">i", s//100), (8723, ">i", s%100), (17395, ">d", p),
                    (43549, ">i", x), (34731, ">i", y)))
        for header, fmt, v in cols:
            struct.pack_into(fmt, raw, header+8+i*struct.calcsize(fmt), v)
    return bytes(raw)


class R83Source(unittest.TestCase):
    def test_archive_corruption_fails_before_deserialization(self):
        with patch.object(Path, "read_bytes", return_value=b"wrong"), patch.object(
                r.tarfile, "open", side_effect=AssertionError("unverified file")):
            with self.assertRaises(ValueError):
                r.inspect("unused")

    def test_reject_missing_or_unknown(self):
        with self.assertRaises(ValueError):
            r.assign(range(1, 65))
        with self.assertRaises(ValueError):
            r.assign(range(65))
        with self.assertRaises(ValueError):
            r.assign([1], "not-registered")
        with self.assertRaises(ValueError):
            r.rows("unused", "all")
        with self.assertRaises(ValueError):
            r.build("unused", "unused", "fit")

    def test_registered_partition_is_order_free(self):
        for panel, sizes in (("tutorial", (25, 10, 30)), ("alevchem", (90, 30, 100))):
            schools = list(range(1, 1+sum(sizes)))
            a = r.assign(schools+schools, panel)
            self.assertEqual(a, r.assign(reversed(schools), panel))
            self.assertEqual(tuple(list(a.values()).count(tag) for tag in r.TAGS), sizes)
            self.assertFalse(set(r.STAGES["dev"]).intersection(r.STAGES["test"]))

    def test_disjoint_keys_and_lexicographic_school_mapping(self):
        school = [(301, 9, 44, 1), (201, 3, 45, 4), (301, 1, 45, 5)]
        with patch.dict(r.SPEC["alevchem"], n=len(school)):
            keys = r._index(fake_buffer("alevchem", school), "alevchem")
        self.assertEqual(keys, [(2, 9), (1, 3), (2, 1)])
        self.assertEqual(len({r.token(panel, s, 1) for panel in r.PANELS for s in (1, 2)}), 4)

    def test_precommitted_membership_rejects_swaps_and_duplicates(self):
        roster = [(i, 1) for i in range(1, 66)]
        digest = hashlib.sha256("".join(f"{s}|{p}\n" for s, p in roster).encode()).hexdigest()
        with patch.dict(r.SPEC["tutorial"], registry=digest, n=65, people=(25, 10, 30)):
            self.assertEqual(len(r._population(roster, "tutorial")), 65)
            for other in (roster[::-1], roster[:-1]+roster[:1], roster[:-1]):
                with self.assertRaises(ValueError):
                    r._population(other, "tutorial")

    def test_no_held_label_or_baseline_calls(self):
        calls = []
        def read(i):
            calls.append(i)
            return float(i), 0
        index = [(3, 1), (2, 2), (1, 1), (3, 2)]
        for stage, expected in (("metadata", []), ("fit", [2]), ("cal", [1]),
                                ("dev", [1, 2]), ("test", [0, 3])):
            calls.clear()
            rows = r._select(index, {1: "fit", 2: "cal", 3: "test"}, stage, "tutorial", read)
            self.assertEqual(calls, expected)
            self.assertTrue(all(v[2] in r.STAGES[stage] for v in rows))

    def test_vector_masks_cover_baseline_and_y(self):
        for panel in r.PANELS:
            rows = [(101, 1, 90, 5), (104, 2, 50, 4), (119, 3, 100, 6)]
            a = fake_buffer(panel, rows)
            b = fake_buffer(panel, [(101, 1, 40, 2), rows[1], (119, 3, 130, 3)])
            chosen = (False, True, False)
            self.assertNotEqual(a, b)
            ma, mb = (r._mask(raw, panel, chosen) for raw in (a, b))
            self.assertEqual(ma, mb)
            self.assertEqual(r._source_pair(ma, 1, panel), (50., 1))
            self.assertEqual(r._mask(a, panel, [True]*3), a)

    def test_outcome_boundaries_and_missing_fail_closed(self):
        for panel, labels, expected in (("tutorial", [-1.e-6, 0., .3], [0, 1, 1]),
                                        ("alevchem", list(range(1, 7)), [0]*3+[1]*3)):
            buf = fake_buffer(panel, [(501, j+1, 8, y) for j, y in enumerate(labels)])
            self.assertEqual([r._source_pair(buf, i, panel)[1] for i in range(len(labels))], expected)
        for panel, x, y in (("tutorial", math.nan, 0), ("tutorial", 1, math.inf),
                            ("alevchem", 1, 0), ("alevchem", 1, 7), ("alevchem", -(2**31), 2)):
            with self.assertRaises(ValueError):
                r._source_pair(fake_buffer(panel, [(201, 2, x, y)]), 0, panel)

    def test_project_requires_independent_identity_and_row_equality(self):
        with patch.object(r, "_load", return_value=b"-"), patch.object(
                r, "_index", return_value=[(1, 1)]), patch.object(
                r, "_population", return_value={1: "test"}), patch.object(
                r, "_source_pair", return_value=(8., 1)):
            with patch.object(r, "_second", return_value=([(1, 2)], [])):
                with self.assertRaises(ValueError):
                    r._project("none", "tutorial", "metadata")
            with patch.object(r, "_second", return_value=([(1, 1)], [])):
                with self.assertRaises(ValueError):
                    r._project("none", "tutorial", "test")

    def test_private_packet_keeps_panel_scope(self):
        rows = [[1, "aa", "fit", 1., 1], [2, "bb", "cal", .5, 0]]
        with patch.object(r, "rows", return_value=rows), patch.object(
                r, "packet", side_effect=lambda path, stage, sig, data, counts: (sig, counts)):
            a, b = (r.build("none", "none", "dev", name) for name in r.PANELS)
        self.assertNotEqual(a[0], b[0])
        self.assertEqual(a[1]["scored"], a[1]["forecasts"])
        self.assertEqual(a[1]["cal"], dict(schools=1, scored=1))

    def test_no_target_read_even_during_enrollment(self):
        base = [[22, "a", "test", .2], [22, "b", "test", .4], [33, "c", "test", .3]]
        for mode in ("before", "enrolled", "peers_only"):
            expected = r.visible(base, mode)
            self.assertEqual(expected, r.visible([row+[object()] for row in base], mode))
            self.assertEqual(expected, r.visible([row+[0] for row in base], mode))
            self.assertEqual(expected, r.visible([row+[1] for row in base], mode))
        self.assertEqual(r.visible(base, "before"), [[.2, 0, None], [.4, 0, None], [.3, 0, None]])
        self.assertEqual(r.visible(base), [[.2, 1, .4], [.4, 1, .2], [.3, 0, None]])
        self.assertEqual(r.visible(base, "peers_only")[0], [None, 1, .4])

    def test_exact_focal_subtraction_and_reordering(self):
        frame = [[1, "a", "cal", 9.e17], [1, "b", "cal", .1], [1, "c", "cal", .2]]
        expected = r.visible(frame, "peers_only")
        self.assertEqual(expected, r.visible(frame[::-1], "peers_only")[::-1])
        self.assertEqual(expected[0][-1], .5*(.1+.2))
        frame[0][3] = -.0000001
        self.assertEqual(r.visible(frame, "peers_only")[0], expected[0])
        self.assertNotEqual(r.visible(frame, "peers_only")[1], expected[1])

    def test_snapshot_integrity(self):
        base = [[1, "a", "fit", .3]]
        for extra in ([1, "b", "test", .1], [2, "a", "fit", .2], [2, "c", "fit", math.nan]):
            with self.assertRaises(ValueError):
                r.visible([*base, extra])
        with self.assertRaises(ValueError):
            r.visible(base, "after_target")

    def test_before_does_not_even_access_destination_or_id(self):
        class EntryOnly:
            def __getitem__(self, i):
                if i != 3:
                    raise AssertionError("future enrollment or target was accessed")
                return .75
        self.assertEqual(r.visible([EntryOnly()], "before"), [[.75, 0, None]])
