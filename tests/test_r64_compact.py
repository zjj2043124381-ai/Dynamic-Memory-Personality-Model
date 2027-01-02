"""Synthetic controls for the independent compact base scorer."""
from copy import deepcopy
from itertools import product
from random import Random
from unittest import TestCase

from dmpm import transfer_memory as ref
from research.round64 import compact as c


CATALOG = [[0, 0, 0, 0], [0, 1, 1, 0], [1, 2, 1, 1], [1, 0, 2, 2]]


def model(frozen=False):
    return dict(frozen=frozen, mean=[.5, .32, .73, .43],
                base=[[.1, .2, -.3, -.4],
                      [.33, -.17, .45, .52, -.15, .24, -.19, .34, -.06]],
                first={"0": [50, 2., 30]}, returns={}, capacity={})


def path(ys, history=()):
    return (10, "unused", "fit", history, [(j % 4, y) for j, y in enumerate(ys)])


def scores(row, frozen=False):
    return list(c.base_forecasts(row, c.compile_model(CATALOG, model(frozen))))


class CompactTests(TestCase):
    def test_bitwise_equality_on_short_complete_binary_paths(self):
        indexed = ref.indexed(CATALOG)
        for frozen in (False, True):
            full = model(frozen)
            sub = ref.subset(full, "base")
            compact = c.compile_model(CATALOG, sub)
            self.assertEqual(compact, c.compile_model(CATALOG, full))
            for history in ([], [(3, 1)], [(2, 1), (1, 0), (3, 1)]):
                for ys in product((0, 1), repeat=6):
                    r = path(ys, history)
                    wanted = [p.probability.hex() for p in ref.predict_path(r, indexed, sub, "base")]
                    got = [p.hex() for p in c.base_forecasts(r, compact)]
                    self.assertEqual(got, wanted)

    def test_long_repeated_topics_both_clocks(self):
        rng = Random(64004)
        def events(n):
            return [(rng.randrange(4), rng.getrandbits(1)) for _ in range(n)]
        row = [55, "seat", "fit", events(907), events(1025)]
        for frozen in (False, True):
            expected = [p.probability.hex() for p in ref.predict_path(
                row, ref.indexed(CATALOG), model(frozen), "base")]
            self.assertEqual([v.hex() for v in scores(row, frozen)], expected)

    def test_sparse_codes_and_unrelated_catalog(self):
        # A million-ID gap does not allocate a million category cells.
        sparse = [[x*1_000_000+9 for x in row] for row in CATALOG]
        trained = model()
        comp = c.compile_model(sparse, trained)
        self.assertEqual(comp.categories, 11)
        self.assertEqual(c.compile_model(CATALOG, trained), comp)
        extended = deepcopy(trained)
        extended["mean"].append(.68)
        extended["base"][0].append(1.1)
        larger = c.compile_model(sparse+[[10**12]*4], extended)
        self.assertEqual(larger.categories, 15)
        row = path([1, 0, 0], [(0, 1)])
        self.assertEqual(list(c.base_forecasts(row, larger)), scores(row))

    def test_distinct_fields_and_clock_controls(self):
        compact = c.compile_model(CATALOG, model())
        self.assertEqual(len(set(compact.catalog[0][0])), 4)
        left, right = path([0, 1]), path([1, 1])
        self.assertEqual(scores(left)[0], scores(right)[0])
        self.assertNotEqual(scores(left)[1], scores(right)[1])
        self.assertEqual(scores(left, True), scores(right, True))
        self.assertNotEqual(scores(left), scores(path([0, 1], [(2, 0)])))
        self.assertEqual(scores(path([])), [])

    def test_strict_label_barrier_and_no_future_length(self):
        class Protected:
            def __getitem__(self, ix):
                if ix != 0:
                    raise AssertionError("early feedback")
                return 0
        class Stream:
            def __iter__(self):
                yield Protected()
                raise AssertionError("early request")
            def __len__(self):
                raise AssertionError("length")
        for frozen in (False, True):
            comp = c.compile_model(CATALOG, model(frozen))
            one = (0, None, None, iter(()), Stream())
            self.assertEqual(next(c.base_forecasts(one, comp)), scores(path([1]), frozen)[0])
        comp = c.compile_model(CATALOG, model(True))
        frozen_row = (0, None, None, [], [Protected()]*2)
        p, q = c.base_forecasts(frozen_row, comp)
        self.assertEqual(p, q)

    def test_independent_state_and_snapshot(self):
        trained, tags = model(), deepcopy(CATALOG)
        comp = c.compile_model(tags, trained)
        trained["mean"][0] = 0.
        tags[1][1] = 2
        row = path([0, 0, 1])
        left, right = (c.base_forecasts(row, comp) for _ in range(2))
        self.assertEqual(next(left), next(right))
        self.assertEqual(list(left), list(right))
        self.assertEqual(list(c.base_forecasts(row, comp)), scores(row))

    def test_no_silent_clipping_or_wrapping_bad_inputs(self):
        for bad in (None, -1, 4, .5, True):
            for row in ((1, 2, "fit", [(bad, 1)], [(0, 1)]),
                        (1, 2, "fit", [], [(bad, 1)])):
                with self.assertRaises(ValueError):
                    scores(row)
        for bad in (2, float("nan"), -1, None):
            pred = c.base_forecasts(path([bad]), c.compile_model(CATALOG, model()))
            next(pred)
            with self.assertRaises(ValueError):
                next(pred)
        for changes in ({"base": [[], [0.]*9]}, {"frozen": 1},
                        {"mean": [.1, .2, .3, float("nan")]}, {"mean": [2.]*4},
                        {"base": [[0.]*4, [0.]*8]}):
            with self.assertRaises(ValueError):
                c.compile_model(CATALOG, {**model(), **changes})
        for row in ([0]*3, [-1, 0, 0, 0], [None]*4):
            with self.assertRaises(ValueError):
                c.compile_model([row]+CATALOG[1:], model())

    def test_boundary_clipping(self):
        trained = model()
        trained["base"][0] = [-500., 500., -30., 30.]
        comp = c.compile_model(CATALOG, trained)
        self.assertEqual(list(c.base_forecasts(path([1]*4), comp)), [.01, .99, .01, .99])
