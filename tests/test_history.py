"""Version and dependency checks on artificial memories only."""

from itertools import combinations
import math
import unittest

from dmpm.history import Entry, History, Scope, audit
from dmpm.memory import Memory, predict


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.s = Scope("a", "practice", "read")
        self.x = Scope("b", "practice", "read")
        self.book = History({"g": self.s, "h": self.s, "j": self.s, "b": self.x})

    def row(self, key="a", day=0, release=None, sign=1, kind="action",
            parents=(), grants=("g",), scope=None, confidence=1):
        return Entry(Memory(key, day, sign, .5, confidence), day if release is None else release,
                     scope or self.s, grants, kind, parents)

    def test_scope_is_exact_and_grants_are_required(self):
        for change in [dict(grants=("unknown",)), dict(grants=("g", "b")),
                       dict(scope=Scope("a", "practice", "train")),
                       dict(scope=Scope("a", "exam", "read")), dict(scope=self.x)]:
            with self.assertRaises(ValueError):
                self.book.add(self.row(**change))
        self.book.add(self.row())
        self.assertEqual(self.book.read(self.x, 3).accessible, ())
        self.assertEqual(self.book.read(self.s, 3).accessible, ("a",))

    def test_invalid_inputs_do_not_change_state(self):
        for fields in [dict(grants=()), dict(grants=("g", "g")), dict(grants=["g"]),
                       dict(release=-1), dict(release=math.inf), dict(kind="confused"),
                       dict(kind="derived"), dict(parents=("unknown",)),
                       dict(kind="request", sign=.5), dict(kind="request", confidence=.5)]:
            with self.assertRaises(ValueError):
                self.book.add(self.row(**fields))
        self.assertEqual(self.book.read(self.s, 1).accessible, ())

    def test_release_is_not_occurrence(self):
        self.book.add(self.row(day=0, release=6))
        self.assertEqual(self.book.read(self.s, 5).behavior.probability, .5)
        actual = self.book.read(self.s, 6).behavior
        expected = predict([Memory("a", 0, 1, .5)], 6, baseline=math.log(2))
        self.assertEqual(actual, expected)
        with self.assertRaises(ValueError):
            self.book.add(self.row("b", 3, release=5))
        self.book.add(self.row("b", -2, release=7))
        self.assertEqual(self.book.read(self.s, 6).behavior, actual)
        self.assertEqual(self.book.read(self.s, 7).accessible, ("a", "b"))

    def test_request_is_not_training_data(self):
        self.book.add(self.row())
        self.book.add(self.row("no", 1, sign=-1, kind="request"))
        observed = self.book.read(self.s, 3, cue="a", multiplier=4)
        self.assertEqual(observed.request, -1)
        self.assertGreater(observed.behavior.probability, .5)
        self.assertEqual([k for k, _ in observed.behavior.weights], ["a"])
        with self.assertRaises(ValueError):
            self.book.read(self.s, 3, cue="no")

    def test_parent_must_exist_and_be_available_in_same_scope(self):
        self.book.add(self.row(release=1))
        for kw in (dict(parents=("missing",)), dict(parents=("a", "a")),
                   dict(parents=("a",), scope=self.x, grants=("b",)),
                   dict(parents=("a",), day=0)):
            with self.assertRaises(ValueError):
                self.book.add(self.row("d", kind="derived", release=2, **kw))
        self.book.add(self.row("d", 1, kind="derived", parents=("a",)))
        self.assertEqual(len(self.book.read(self.s, 2).behavior.weights), 1)

    def test_correction_closes_all_descendants_and_old_key_cannot_return(self):
        self.book.add(self.row(kind="request"))
        self.book.add(self.row("note", 1, kind="derived", parents=("a",), grants=("h",)))
        self.book.add(self.row("copy", 2, kind="derived", parents=("note",), grants=("h",)))
        self.book.add(self.row("new", 3, release=5, sign=-1,
                               kind="request", grants=("j",)), replaces="a")
        self.assertEqual(self.book.read(self.s, 4).accessible, ("a", "note", "copy"))
        self.assertEqual(self.book.read(self.s, 5).accessible, ("new",))
        self.assertEqual(self.book.read(self.s, 6).request, -1)
        self.assertEqual(self.book.revoke("j"), 1)
        self.assertIsNone(self.book.read(self.s, 6).request)
        self.assertEqual(self.book.read(self.s, 6).accessible, ())
        with self.assertRaises(ValueError):
            self.book.add(self.row("new", 6, kind="request"))
        with self.assertRaises(ValueError):
            self.book.add(self.row("older", 2, release=7, kind="request"))
        self.book.add(self.row("later", 7, kind="request"))
        self.assertEqual(self.book.read(self.s, 8).request, 1)

    def test_no_automatic_supersession_or_stale_derivations(self):
        self.book.add(self.row(kind="request"))
        for change in [dict(kind="action"), dict(kind="request", scope=self.x, grants=("b",))]:
            with self.assertRaises(ValueError):
                self.book.add(self.row("z", 1, **change), replaces="a")
        with self.assertRaises(ValueError):
            self.book.add(self.row("next", 4, kind="request"))
        self.book.add(self.row("next", 2, kind="request"), replaces="a")
        with self.assertRaises(ValueError):
            self.book.add(self.row("d", 3, kind="derived", parents=("a",)))
        self.book.withdraw("a")
        self.assertEqual(self.book.read(self.s, 4).accessible, ("next",))

    def test_withdrawal_removes_direct_and_joint_dependency_in_all_views(self):
        self.book.add(self.row())
        self.book.add(self.row("joint", 1, grants=("g", "h")))
        self.book.add(self.row("unrelated", 1, grants=("j",), sign=-1))
        self.book.add(self.row("profile", 1, kind="derived", parents=("joint", "unrelated")))
        self.book.add(self.row("cache", 1, kind="derived", parents=("profile",)))
        self.assertEqual(self.book.revoke("h"), 3)
        self.assertEqual(self.book.revoke("h"), 0)
        self.assertEqual(self.book.read(self.s, 1).accessible, ("a", "unrelated"))
        with self.assertRaises(ValueError):
            self.book.read(self.s, 1, cue="joint")
        with self.assertRaises(ValueError):
            self.book.add(self.row("again", 2, grants=("h",)))

    def test_recomputed_intercept_and_readout_match_fresh_fit(self):
        rows = [self.row(str(i), i, sign=(-1)**i, confidence=(i+1)/6) for i in range(6)]
        for size in range(7):
            for removed in combinations(range(6), size):
                a, b = History({"g": self.s}), History({"g": self.s})
                for i, row in enumerate(rows):
                    a.add(row)
                    if i not in removed:
                        b.add(row)
                for i in removed:
                    self.assertEqual(a.withdraw(str(i)), 1)
                    self.assertEqual(a.withdraw(str(i)), 0)
                for day in (0, 3, 7, 40):
                    self.assertEqual(a.read(self.s, day), b.read(self.s, day))

    def test_counterexamples_are_reproducible(self):
        result = audit()
        c = result["cases"]
        self.assertEqual(c["case"], 3600)
        self.assertEqual((c["pooled_wrong"], c["direct_only_wrong"]), (2312, 1332))
        self.assertEqual((c["pooled_wrong55"], c["direct_only_wrong55"]), (2050, 1122))
        self.assertEqual((c["explicit_wrong"], c["revived"]), (0, 0))
        self.assertGreater(c["missing_link"], c["declared_link"])
        self.assertEqual((c["after_request"], c["after_action"]), (-1, 1))
        low, neutral, high, _ = result["pooled"]
        self.assertLess(low, .5)
        self.assertAlmostEqual(neutral, .5)
        self.assertGreater(high, .5)
