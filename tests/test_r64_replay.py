"""Country and survey controls tested entirely with invented records."""
from hashlib import sha256
from math import sqrt
from pathlib import Path
from unittest import TestCase, mock

from research.round64 import replay as r
from research.round64.sampling import jrr


def example(**fields):
    raw = dict(IDCNTRY=[400]*4, IDSTUD=[31, 23, 11, 7], IDSCHOOL=[3, 2, 1, 1],
               JKZONE=[2, 2, 1, 1], JKREP=[1, 0, 1, 0], TOTWGT=[4, 2, 3, 1],
               old=[9, 2, 2, 1], new=[3, 3, 6, 4])
    raw.update(fields)
    return raw


class Replay64Tests(TestCase):
    def test_full_frame_is_not_reduced_to_scored_members(self):
        rows, full = r._project(example(), [("old", "new", 3)], "JOR")
        self.assertEqual(len(full), 4)
        self.assertEqual(len(rows), 3)
        self.assertEqual(full, sorted(full))
        self.assertEqual(rows, sorted(rows))
        self.assertEqual([x[0] for x in rows], [1, 2, 3])
        self.assertEqual(rows[-1][2:], ["test", [], [[0, 1]]])
        self.assertEqual(rows[0][3:], [[[0, 0]], [[0, 0]]])
        self.assertEqual({x[3] for x in full if x[0] == 1}, {0, 1})
        self.assertEqual([x[-1] for x in full if x[0] == 2], [2.])
        self.assertEqual(full[-1][1], sha256(b"R64|JOR|31").hexdigest())

    def test_country_collision_and_input_order(self):
        data = example()
        keys = [("old", "new", 3)]
        rows, full = r._project(data, keys, "JOR")
        reversed_data = {k: v[::-1] for k, v in data.items()}
        self.assertEqual((rows, full), r._project(reversed_data, keys, "JOR"))
        with self.assertRaisesRegex(ValueError, "country mismatch"):
            r._project(data, keys, "SVN")
        other, roster = r._project(example(IDCNTRY=[705]*4), keys, "SVN")
        self.assertTrue(set(x[1] for x in full).isdisjoint(x[1] for x in roster))
        self.assertEqual([x[2:] for x in rows], [x[2:] for x in other])

    def test_every_control_validated_even_for_unscored(self):
        for field, bad in (("JKREP", 2), ("JKREP", False), ("TOTWGT", -1),
                           ("TOTWGT", float("inf")), ("IDSTUD", 7), ("JKZONE", 0),
                           ("TOTWGT", float("nan")), ("IDCNTRY", 705), ("IDSCHOOL", 2.2)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                frame = example()
                frame[field][2] = bad
                r._project(frame, [("old", "new", 3)], "JOR")
        for key in r._DESIGN:
            with self.subTest(key=key), self.assertRaises(ValueError):
                frame = example()
                del frame[key]
                r._roster(frame, "JOR")
        with self.assertRaises(ValueError):
            r._roster(example(TOTWGT=[1, 1]), "JOR")
        with self.assertRaises(ValueError):
            r._project(example(new=[1, 2]), [("old", "new", 2)], "JOR")

    def test_skips_unregistered_columns_and_unscored_nonresponses(self):
        class OnlyDesign(dict):
            def __getitem__(self, k):
                if k not in r._DESIGN:
                    raise AssertionError("unexpected non-design column")
                return super().__getitem__(k)
        design = r._roster(OnlyDesign(example()), "JOR")
        rows, full = r._project(example(new=[None, 9, float("nan"), 96]),
                                [("old", "new", 1)], "JOR")
        self.assertEqual(sorted(design), full)
        self.assertFalse(rows)
        both, _ = r._project(example(), [("old", "new", 1), ("old", "new", 2)], "JOR")
        self.assertTrue(all([k for k, _ in item[4]] == [0, 1] for item in both))

    def test_pin_and_stage_rejection_before_decode(self):
        with mock.patch.object(Path, "read_bytes", return_value=b"changed") as reader:
            with self.assertRaises(ValueError):
                r.extract(".", "SWE")
            reader.assert_not_called()
        for country, fname in (("JOR", "asajorm8l.rdata"), ("SVN", "asasvnm8l.rdata")):
            with mock.patch.object(Path, "read_bytes", autospec=True, return_value=b"bad") as read:
                with self.assertRaisesRegex(ValueError, "unregistered"):
                    r.extract(".", country)
                read.assert_called_once_with(Path(fname))

    def test_missingness_categories_need_explicit_assignment(self):
        data = [[(None, False, None), (None, True, False), (None, True, True),
                 (6, True, True), (9, None, None), (2, True, True)],
                [(None, None, False), (float("nan"), None, None), (96, True, True),
                 (99, None, None), (5, None, None)], []]
        self.assertEqual(r.followup(data), {
            "roster": 3, "no_scorable": 2, "cells": {
                "not_assigned": 1, "absent": 1, "unknown_na": 3,
                "not_reached": 2, "omitted_or_invalid": 2, "unknown_code": 1,
                "scorable": 1}})
        for record in ((1, True, False), (9, False, None), (6, False, True),
                       (None, "absent", None), (True, None, None)):
            with self.assertRaises(ValueError):
                r.followup([[record]])

    def test_quasi_school_jrr_hand_reference(self):
        # This design has two students in school 1 but they are different
        # primary units in zone 1. Grouping by school loses that contrast.
        raw = example()
        roster = r._roster(raw, "JOR")
        differences = (1, 5, 8, 2)
        rows = [(z, u, w, d, 0) for (_, _, z, u, w), d in zip(roster, differences)]
        report = jrr(rows)
        # Direct sums. Each replicate reweights exactly one zone.
        point = (1*2+3*8+2*5+4*1)/10
        replicates = (62/12, 18/8, 34/12, 46/8)
        ref = sqrt(sum((t-point)**2 for t in replicates)/2)
        self.assertEqual(report["estimate"]["mean"], point)
        self.assertAlmostEqual(report["se"]["mean"], ref)
        self.assertEqual(report["replicates"], 4)

    def test_unknown_losses_leave_partial_coverage_and_bounds(self):
        roster = r._roster(example(), "JOR")
        # One student's paired outcome is missing, weight 3 out of 10.
        # A positive difference is observed for weights 4+1, negative for 2.
        rows = [(z, u, w, d, 0) for (_, _, z, u, w), d in
                zip(roster, (1, -1, None, 1), strict=True)]
        report = jrr(rows)
        c = report["estimate"]["coverage"]
        h = report["estimate"]["harm"]
        self.assertEqual(c, .7)
        self.assertAlmostEqual(h, 5/7)
        self.assertAlmostEqual(c*h, .5)
        self.assertAlmostEqual(c*h+(1-c), .8)
        self.assertEqual(report["replicates"], 4)
        self.assertEqual(jrr([x for x in rows if x[3] is not None])["status"], "BLOCKED")
