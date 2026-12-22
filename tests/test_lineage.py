from dataclasses import replace
from itertools import combinations, permutations, product
from unittest import TestCase

from dmpm.lineage import (
    Record, Revision, corroboration_demo, demo, history_at, overlaps, partition, root_bounds,
)


class SourceBoundTests(TestCase):
    def test_parent_rows_have_to_describe_the_known_prefix(self):
        self.assertEqual(root_bounds([]), (0, 0))
        self.assertEqual(root_bounds([(), (), (0,1)], missing_edges=1), (1, 2))
        self.assertEqual(root_bounds([(), (), (0,1), ()], missing_edges=1), (2, 3))
        self.assertEqual(root_bounds([(), (0,)], missing_edges=10), (1, 1))
        for rows in ("", None, [(0,)], [(1,), ()], [(), (-1,)], [(), (0,0)],
                     [(), (False,)], [(), None], [[], ()]):
            with self.assertRaises(ValueError):
                root_bounds(rows)
        for k in (-1, True, .5):
            with self.assertRaises(ValueError):
                root_bounds([()], missing_edges=k)

    def test_bounds_are_sharp_across_all_four_record_completions(self):
        # 0 absent, 1 reported, 2 present but not reported.
        edges = list(combinations(range(4), 2))
        for budget in (0, 1, 2, 3):
            feasible = {}
            for flags in product((0,1,2), repeat=len(edges)):
                if flags.count(2) > budget:
                    continue
                obs = [edge for edge, label in zip(edges, flags) if label == 1]
                rows = tuple(tuple(i for i,j in obs if j == k) for k in range(4))
                roots = 4-len({j for (i,j), label in zip(edges, flags) if label != 0})
                feasible.setdefault(rows, set()).add(roots)
            self.assertEqual(len(feasible), 64)
            for rows, can in feasible.items():
                low, high = root_bounds(rows, missing_edges=budget)
                self.assertEqual(can, set(range(low, high+1)))

    def test_components_are_for_leakage_control_not_vote_counting(self):
        result = corroboration_demo()
        self.assertEqual(result["audit"], {
            "graphs":64, "two_or_more":43, "missed_by_components":17,
            "robust_two":12, "undecided":31, "deletions":192, "false_two":44,
            "robust_false_two":0,
        })
        self.assertAlmostEqual(result["bridge_mass"], 1.03923048454)
        x, y = result["distinct"], result["derivative"]
        self.assertAlmostEqual(x["strength"], .33436444033)
        self.assertAlmostEqual(y["strength"], .21766373979)
        self.assertAlmostEqual(x["query_z"]-y["query_z"], .03047089733)
        self.assertEqual(y["strength"], result["uncertain"]["strength"])
        self.assertNotEqual(y["roots"], result["uncertain"]["roots"])


class LineageTests(TestCase):
    def setUp(self):
        self.a = Record("a", "x", "video", 1, 1, True, source="raw", span=(0, 30))
        self.b = Record("b", "y", "audio", 5, 5, True, source="raw", span=(23, 50))

    def test_five_fragments_have_order_independent_evaluation_clusters(self):
        # A-B overlap, B-D lineage, D-C overlap. C and E only meet at 28.
        def fragment(key, source, left, family=None, parents=()):
            day = 0 if key == "a" else 2
            return Record(key, family or key, "audio", day, day, True,
                          parents=parents, source=source, span=(left, left + 10))

        a, b = fragment("a", "raw1", 0), fragment("b", "raw1", 9)
        d = fragment("d", "raw2", 9, "b", ("b",))
        c, e = fragment("c", "raw2", 18), fragment("e", "raw2", 28)
        for batch in permutations([a, b, c, d, e]):
            part = partition(batch, 1)
            self.assertEqual(part["history"], ["a"])
            self.assertEqual(part["overlap"], ["b", "c", "d"])
            self.assertEqual(part["prospective"], [["e"]])
        apart = partition([replace(a, span=(0, 9)), b, c, d, e], 1)
        self.assertEqual(apart["overlap"], [])
        self.assertEqual(apart["prospective"], [["b", "c", "d"], ["e"]])
        self.assertEqual(partition([a, b, c, d, e], 1, revoked=["b"])["withdrawn"],
                         ["b", "d"])
        parallel = replace(d, parents=())
        self.assertEqual(partition([a, b, c, parallel, e], 1, revoked=["b"])["withdrawn"],
                         ["b"])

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


class VersionHistoryTests(TestCase):
    def setUp(self):
        self.a = Revision("note", 1, Record("a", "day", "text", 3, 4, True))
        self.b = Revision("note", 2, replace(self.a.record, key="b", available=12))

    def test_future_edits_do_not_replace_the_past(self):
        for t in range(258):
            old = replace(self.a, record=replace(self.a.record, occurred=t, available=t))
            later = replace(self.b, record=replace(self.b.record, occurred=t, available=t+1))
            extra = Revision("note", 3, replace(later.record, key="c", available=t+2))
            for ledger in ([later, old], [old, replace(later, record=replace(
                    later.record, approved=False))], [extra, old, later]):
                self.assertEqual(history_at(ledger, t)["history"], ["a"])
        self.assertEqual(history_at([self.b, self.a, self.a], 12)["history"], ["b"])

    def test_release_precedes_version_and_family_is_not_identity(self):
        c = Revision("voice", 1, replace(self.a.record, key="voice", medium="audio"))
        same = replace(self.a, record=replace(self.a.record, available=12))
        self.assertEqual(history_at([self.b, same, c], 12)["history"], ["b", "voice"])
        later = replace(same, record=replace(same.record, available=13))
        self.assertEqual(history_at([self.b, later], 13)["history"], ["a"])

    def test_no_fallback_after_refusal_or_ambiguous_release(self):
        for r in (replace(self.b.record, approved=False), replace(self.b.record, available=None)):
            chosen = history_at([self.a, replace(self.b, record=r)], 14)
            self.assertEqual(chosen["history"], [])
            self.assertEqual(chosen["blocked_items"], ["note"])

    def test_rebuild_descendants_and_withdraw_whole_logical_items(self):
        s = Revision("summary", 1, Record("s", "day", "text", 3, 5, True, ("a",)))
        x = Revision("index", 1, Record("x", "day", "text", 3, 6, True, ("s",)))
        batch = [x, s, self.b, self.a]
        self.assertEqual(history_at(batch, 9)["history"], ["a", "s", "x"])
        self.assertEqual(history_at(batch, 12)["history"], ["b"])
        new = Revision("summary", 2, replace(s.record, key="s2", available=13, parents=("b",)))
        self.assertEqual(history_at(batch+[new], 13)["history"], ["b", "s2"])
        result = history_at(batch+[new], 13, revoked=["a"])
        self.assertEqual(result["history"], [])
        self.assertEqual(result["withdrawn"], ["a", "b", "s", "s2", "x"])

    def test_conflicting_manifests_fail_closed(self):
        for v in (replace(self.b, version=1), replace(self.b, record=self.a.record),
                  replace(self.a, record=replace(self.a.record, family="other"))):
            with self.assertRaises(ValueError):
                history_at([self.a, v], 10)
        for value in (0, 1.2, True):
            with self.assertRaises(ValueError):
                replace(self.a, version=value)
        with self.assertRaises(ValueError):
            history_at([self.a], 10, revoked="a")
        with self.assertRaises(ValueError):
            history_at([self.a], 10, revoked=["missing"])

    def test_unrelated_records_and_order_do_not_change_selection(self):
        alt = Revision("parallel", 1, Record("p", "day", "audio", 3, 3, True))
        for batch in ([alt, self.a, self.b], [self.b, self.a, alt], [self.a, self.b, alt]):
            self.assertEqual(history_at(batch, 10, revoked=["b"])["history"], ["p"])
            self.assertEqual(history_at(batch, 12)["history"], ["b", "p"])
