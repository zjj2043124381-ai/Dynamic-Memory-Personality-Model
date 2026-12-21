from dataclasses import replace
from unittest import TestCase

from dmpm.lineage import Record, demo, overlaps, partition


class LineageTests(TestCase):
    def setUp(self):
        self.a = Record("a", "x", "video", 1, 1, True, source="raw", span=(0, 30))
        self.b = Record("b", "y", "audio", 5, 5, True, source="raw", span=(23, 50))

    def test_overlap_is_transitive_across_edits(self):
        c = Record("c", "z", "text", 5, 6, True, ("b",))
        split = partition([c,self.a,self.b], 4)
        self.assertEqual(split["history"], ["a"])
        self.assertEqual(split["overlap"], ["b","c"])
        self.assertEqual(split, partition([self.a,self.b,c], 4))

    def test_adjacent_and_reused_sources(self):
        self.assertFalse(overlaps(self.a, replace(self.b, span=(30,50))))
        self.assertTrue(overlaps(self.a, replace(self.b, span=None)))
        self.assertFalse(overlaps(self.a, replace(self.b, source="other")))
        self.assertEqual(partition([self.a, replace(self.b, span=(30,50))],4)["prospective"],
                         [["b"]])

    def test_revocation_closes_descendants(self):
        q = demo()
        self.assertEqual(q["before"]["prospective"], [["five","four","three"]])
        self.assertEqual(q["before"]["old_but_late"], ["six"])
        self.assertEqual(q["after_withdrawal"]["withdrawn"], ["five","four","one","two"])
        self.assertFalse(q["after_withdrawal"]["prospective"])

    def test_unverified_authorship_and_dates_are_not_features(self):
        for bad in (dict(approved=False), dict(occurred=None), dict(available=None),
                    dict(parents=("unknown",)), dict(family=None)):
            r = replace(self.a, **bad)
            b = replace(self.b, parents=("a",))
            self.assertEqual(partition([r,b], 4)["hold"], ["a","b"])

    def test_invalid_inputs(self):
        for args in (dict(approved=1), dict(span=(4,4)), dict(available=-1),
                     dict(occurred=float("nan")), dict(parents="a")):
            with self.assertRaises(ValueError):
                replace(self.b, **args)
        for rs in ([self.a,self.a], [replace(self.a, parents=("a",))],
                   [replace(self.a, parents=("b",)),self.b]):
            with self.assertRaises(ValueError):
                partition(rs, 4)
        with self.assertRaises(ValueError):
            partition([self.a], 4, revoked="a")
