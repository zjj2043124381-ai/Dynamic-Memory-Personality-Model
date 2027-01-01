"""Synthetic slot order and weight controls. No data dependencies."""
from collections import Counter
from copy import deepcopy
import unittest

from research.round48 import source, ties


def stamp(day=1, quarter=0):
    return f"2019-02-{day:02} 12:{quarter*15:02}:00 UTC".encode("ascii")


def packet():
    # Target records interleave with the context keys. Source 0 occurs twice.
    index = [(0, 0, "C"), (0, 0, "C"), (1, 0, "C"), (2, 0, "C"),
             (3, 0, "C"), (4, 0, "C"), (5, 0, "C"), (6, 0, "C"),
             (7, 0, "C"), (8, 0, "A"), (9, 1, "A")]
    events = [(stamp(), 0, 1), (stamp(), 1, 0), (stamp(), 2, 1),
              (stamp(), 3, 1), (stamp(), 4, 0), (stamp(), 5, 1),
              (stamp(1, 1), 6, 0), (stamp(1, 1), 7, 1),
              (stamp(2), 8, 0), (stamp(2), 9, 0), (stamp(2), 10, 1)]
    events.reverse()
    h, _ = source.days(events, index, Counter())
    return h, events, index


class TieTests(unittest.TestCase):
    def test_only_c_inside_a_slot_moves(self):
        h, events, index = packet()
        before = deepcopy(h)
        c = Counter()
        original, rev, kept = ties.variants(h, events, index, c)
        self.assertEqual(h, before)
        self.assertEqual(h, original)
        a = h[0][1]
        self.assertEqual(rev[0][1], a[:6][::-1]+a[6:][::-1])
        self.assertEqual(kept[0][1], a[:4]+a[4:6][::-1]+a[6:][::-1])
        self.assertEqual(rev[1], h[1])
        self.assertEqual(kept[1], h[1])
        self.assertEqual(ties._prefix(original), (4, .72))
        self.assertEqual(ties._prefix(kept), (4, .72))
        self.assertEqual(ties._prefix(rev), (3, .85))
        self.assertEqual(c["reversed_weight_changes"], 1)
        self.assertEqual(c["tied_slots"], 2)
        self.assertEqual(c["tied_context_steps"], 8)
        self.assertEqual(c["context_steps"], 9)

    def test_no_ties_no_changes(self):
        _, events, index = packet()
        events = [(stamp(1+q//4, q % 4), q, y) for _, q, y in events]
        h, _ = source.days(events, index, Counter())
        counts = Counter()
        histories = ties.variants(h, events, index, counts)
        self.assertTrue(all(x == h for x in histories))
        self.assertEqual(counts["tied_slots"], 0)
        scores, changed, prior = ties.replay([histories], [.5, .4], counts)
        self.assertEqual(len(prior), 1)
        for m in ties.MODES:
            self.assertEqual(scores["original"], scores[m])
        self.assertFalse(any(changed.values()))

    def test_same_slot_duplicate_time_order_has_a_visible_effect(self):
        h, events, index = packet()
        counts = Counter()
        histories = ties.variants(h, events, index, counts)
        scores, changed, _ = ties.replay([histories], [.5, .4], counts)
        self.assertGreater(changed["reverse", "q", "targets"], 0)
        self.assertGreater(changed["fixed_prefix", "q", "targets"], 0)
        for arm in ("switch", "person48"):
            self.assertEqual(scores["original"][arm], scores["fixed_prefix"][arm])
        self.assertEqual(changed["fixed_prefix", "window", "targets"], 0)

    def test_inconsistent_context_and_bad_slot_fail(self):
        h, events, index = packet()
        altered = deepcopy(h)
        altered[0][1][0][2] = 0
        with self.assertRaises(ValueError):
            ties.variants(altered, events, index, Counter())
        bad = [(t.replace(b"12:00", b"12:07"), q, y) for t, q, y in events]
        with self.assertRaises(ValueError):
            ties.variants(h, bad, index, Counter())

    def test_upper_tail_has_fractional_final_account(self):
        self.assertAlmostEqual(ties.tail([1., .5]+[0.]*19), 20.5/21)
        self.assertEqual(ties.tail([-.5, -.1]), -.1)


class ExactTieTests(unittest.TestCase):
    def test_every_label_and_permitted_order(self):
        from itertools import permutations, product

        layouts = (
            ((0, 1, 2, 3),),            # one of four sources excluded
            ((0, 0, 1), (2,)),          # earliest label ambiguous
            ((0,), (0, 1, 1, 2, 3)),    # earlier labels survive repetitions
            ((0, 1), (0, 1, 2, 2), (3,)),
            ((0,), (1,), (2,), (0, 3, 4)),
            ((0, 1, 2), (0, 1, 2)),
        )
        seen = set()
        for layout in layouts:
            for labels in product((0, 1), repeat=sum(map(len, layout))):
                values = iter(labels)
                batches = [[(s, s % 2, next(values)) for s in slot] for slot in layout]
                before = deepcopy(batches)
                expected = set()
                for order in product(*(permutations(slot) for slot in batches)):
                    first = {}
                    for slot in order:
                        for src, _, y in slot:
                            first.setdefault(src, y)
                    expected.add(.72 if all(list(first.values())[:3]) else .85)
                possible = ties.possible(batches)
                self.assertIsInstance(possible, frozenset)
                self.assertEqual(possible, expected, batches)
                self.assertEqual(batches, before)
                seen.add(possible)
        self.assertEqual(seen, {frozenset([.72]), frozenset([.85]), frozenset([.72, .85])})

    def test_insufficient_distinct_sources_after_repeats(self):
        for batches in ([], [[(3, 0, 1)]*4], [[(1, 0, 1), (2, 0, 1)], [(1, 0, 0)]]):
            with self.assertRaises(ValueError):
                ties.possible(batches)

    def test_opposite_labels_and_sharp_common_bounds(self):
        from itertools import product
        from math import sqrt

        grid = (.01, .02, .1, .25, .49, .5, .51, .75, .9, .98, .99)
        for i, a in product(grid, repeat=2):
            lo, hi = ties.overlap(i, a)
            def bound(w, y):
                return (1-w)*(i-y)**2+w*(a-y)**2
            weights = (.72, .85)
            left = max(min(i, a), 1-sqrt(min(bound(w, 1) for w in weights)))
            right = min(max(i, a), sqrt(min(bound(w, 0) for w in weights)))
            self.assertAlmostEqual(lo, left, places=13)
            self.assertAlmostEqual(hi, right, places=13)
            mirror = ties.overlap(1-i, 1-a)
            self.assertAlmostEqual(1-hi, mirror[0], places=13)
            self.assertAlmostEqual(1-lo, mirror[1], places=13)
            if i == a:
                self.assertEqual((lo, hi), (i, i))
            elif left > right:
                self.assertGreater(lo, hi)
            else:
                for p, y, w in product((lo, hi), (0, 1), weights):
                    self.assertLessEqual((p-y)**2, bound(w, y)+1e-14)
                self.assertGreater((1-lo+1e-8)**2, min(bound(w, 1) for w in weights))
                self.assertGreater((hi+1e-8)**2, min(bound(w, 0) for w in weights))
        self.assertGreater(*ties.overlap(.5, .51))
        self.assertLess(*ties.overlap(.99, .01))


class ResolutionTests(unittest.TestCase):
    def test_no_ambiguity_preserves_the_control(self):
        for strong in (False, True):
            for w in (.72, .85):
                x = ties.resolve(.6, .25, strong, w, False)
                self.assertEqual(len(set(x)), 1)
                self.assertEqual(ties.resolve(.4, .4, strong, w, True), (.4,)*5)

    def test_no_common_interval_has_positive_minimal_excess(self):
        i, a = .5, .7
        def excess(p):
            return max((p-y)**2-(1-w)*(i-y)**2-w*(a-y)**2 for y in (0, 1) for w in (.72, .85))
        for w in (.72, .85):
            for strong in (False, True):
                *others, p = ties.resolve(i, a, strong, w, True)
                self.assertAlmostEqual(p, .6544)
                self.assertAlmostEqual(excess(p), .00543936)
                for q in others+[p-1e-6, p+1e-6]:
                    self.assertGreater(excess(q), excess(p))
                self.assertAlmostEqual(1-p, ties.resolve(1-i, 1-a, strong, w, True)[-1])

    def test_common_interval_uses_requested_side(self):
        lo, hi = ties.overlap(.4, .8)
        self.assertLess(lo, hi)
        for w in (.72, .85):
            self.assertEqual(ties.resolve(.4, .8, True, w, True)[-1], hi)
            self.assertEqual(ties.resolve(.4, .8, False, w, True)[-1], lo)


if __name__ == "__main__":
    unittest.main()
