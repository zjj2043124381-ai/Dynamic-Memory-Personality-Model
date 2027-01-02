"""Synthetic clocks, input boundaries and bit-level comparison with R63."""
from copy import deepcopy
from itertools import product
from math import exp, fsum
from random import Random
from unittest import TestCase

from dmpm import transfer_memory as ref
from research.round64 import fast_controls as fast


ITEMS = [[0, 0, 0, 0], [0, 1, 1, 1], [1, 0, 1, 0], [1, 0, 0, 2]]
WIDTH = {"base": 9, "logit": 14, "window": 2, "ema": 2}


def model(frozen=False, seed=64091):
    rng = Random(seed)
    result = dict(frozen=frozen, mean=[.17, .71, .43, .65])
    for head, width in WIDTH.items():
        result[head] = [[rng.uniform(-1, 1) for _ in ITEMS],
                        [rng.uniform(-.5, .5) for _ in range(width)]]
    return result


def row(history, values):
    return [5, "unused", "fit", history, [(j % 4, y) for j, y in enumerate(values)]]


def clocks():
    for arm in ("logit", "window", "ema", "equal", "dynamic_q"):
        for frozen in ((False,) if arm == "dynamic_q" else (False, True)):
            yield arm, frozen


def expected(r, fitted, arm):
    return [x.probability.hex() for x in ref.predict_path(r, ref.indexed(ITEMS), fitted, arm)]


def actual(r, compiled):
    return [x.hex() for x in fast.forecasts(r, compiled)]


class FastControlsTests(TestCase):
    def test_all_short_histories_and_full_vs_subset_heads(self):
        for arm, frozen in clocks():
            fitted = model(frozen)
            comp = fast.compile_model(ITEMS, ref.subset(fitted, arm), arm)
            self.assertEqual(comp, fast.compile_model(ITEMS, fitted, arm))
            for history in ([], [(3, 1)], [(1, 0), (0, 1)]):
                for ys in product((0, 1), repeat=4):
                    r = row(history, ys)
                    self.assertEqual(actual(r, comp), expected(r, fitted, arm))
            self.assertEqual(actual(row([], []), comp), [])

    def test_isolated_slope_and_adversarial_coefficients(self):
        r = row([(1, 1), (1, 1), (2, 0)], [0, 0, 1, 1, 1, 0, 0])
        for arm, frozen in clocks():
            for head in ref.needed(arm, frozen):
                for i in range(WIDTH[head]):
                    fitted = model(frozen)
                    beta = [0.] * WIDTH[head]
                    beta[i] = (-1)**i * 1.3
                    fitted[head] = [[.1]*4, beta]
                    got = fast.compile_model(ITEMS, fitted, arm)
                    self.assertEqual(actual(r, got), expected(r, fitted, arm))
            clipped = model(frozen)
            for head in WIDTH:
                clipped[head][0] = [-1000., 1000., -50., 50.]
            comp = fast.compile_model(ITEMS, clipped, arm)
            self.assertEqual(actual(r, comp), expected(r, clipped, arm))

    def test_long_paths_rotations_and_reordered_history(self):
        for seed in (64112, 64115, 64119):
            rng = Random(seed)
            def events(n):
                return [(rng.randrange(4), float(rng.getrandbits(1))) for _ in range(n)]
            past, future = events(201), events(271)
            for arm, frozen in clocks():
                fitted = model(frozen, seed)
                compiled = fast.compile_model(ITEMS, fitted, arm)
                for order in (past, past[::-1]):
                    r = [0, "x", "recover", order, future]
                    self.assertEqual(actual(r, compiled), expected(r, fitted, arm))

    def test_labels_read_on_resumption_and_never_for_frozen(self):
        trace = []
        class Guard:
            def __init__(self, index):
                self.index = index

            def __getitem__(self, key):
                trace.append((self.index, key))
                return (self.index, 1)[key]

        class Stream:
            def __len__(self):
                raise AssertionError("future count")

            def __iter__(self):
                yield Guard(0)
                yield Guard(1)

        for arm, frozen in clocks():
            trace.clear()
            comp = fast.compile_model(ITEMS, model(frozen), arm)
            replay = fast.forecasts([None, None, None, iter(()), Stream()], comp)
            next(replay)
            self.assertEqual(trace, [(0, 0)])
            next(replay)
            allowed = [(0, 0), (1, 0)] if frozen else [(0, 0), (0, 1), (1, 0)]
            self.assertEqual(trace, allowed)
            self.assertEqual(list(replay), [])
            self.assertEqual(trace, allowed if frozen else allowed+[(1, 1)])

    def test_reward_only_after_delivery(self):
        fitted = model()
        ps = (.01, .99, .5, .5)
        for head, bias in zip(WIDTH, (-1000., 1000., 0., 0.), strict=True):
            fitted[head] = [[bias]*4, [0.]*WIDTH[head]]
        comp = fast.compile_model(ITEMS, fitted, "dynamic_q")
        for y in (0, 1):
            a, b = fast.forecasts(row([(0, 1)]*20, [y, 1]), comp)
            self.assertEqual(a, .5)
            ws = [exp(12*(.25*(-(p-y)**2))) for p in ps]
            self.assertEqual(b, fsum(p*w for p, w in zip(ps, ws))/fsum(ws))
            self.assertEqual(b > a, y == 1)

    def test_unrelated_sparse_metadata_and_disjoint_fields(self):
        wide = [[10**6 * j + 55 for j in tags] for tags in ITEMS]
        for arm, frozen in clocks():
            fitted = model(frozen)
            comp = fast.compile_model(wide, fitted, arm)
            self.assertEqual(comp, fast.compile_model(ITEMS, fitted, arm))
            if arm in ("window", "ema"):
                self.assertEqual(comp.buckets, ())
            else:
                self.assertEqual(len(set(comp.buckets[0])), 4)
            more = deepcopy(fitted)
            more["mean"].append(.39)
            for head in WIDTH:
                more[head][0].append(-1.7)
            larger = fast.compile_model(wide + [[10**12]*4], more, arm)
            r = row([(0, 0), (1, 1)], [1, 0, 0, 1, 1])
            self.assertEqual(actual(r, comp), actual(r, larger))

    def test_interleaved_generators_no_cross_person_or_future_contamination(self):
        a, b = row([], [0, 1, 0]), row([(2, 1)], [1, 0, 1])
        for arm, frozen in clocks():
            fitted = model(frozen)
            items = deepcopy(ITEMS)
            comp = fast.compile_model(items, fitted, arm)
            fitted["mean"][0] = .77
            items[2][3] = 3
            for head in WIDTH:
                fitted[head][1][0] += .99
            left, right = (fast.forecasts(r, comp) for r in (a, b))
            self.assertEqual([(p.hex(), q.hex()) for p, q in zip(left, right, strict=True)],
                             list(zip(expected(a, model(frozen), arm),
                                      expected(b, model(frozen), arm), strict=True)))

    def test_unobserved_sequential_label_never_becomes_zero(self):
        for arm in fast.ARMS:
            comp = fast.compile_model(ITEMS, model(), arm)
            for y in (None, 2, -1, True, float("nan")):
                seq = fast.forecasts(row([], [y, 1]), comp)
                first = next(seq)
                self.assertEqual(first, next(fast.forecasts(row([], [0]), comp)))
                with self.assertRaises(ValueError):
                    next(seq)
                with self.assertRaises(ValueError):
                    actual(row([(0, y)], [0]), comp)
            for item in (None, -1, 4, True, 1.5):
                for r in (row([(item, 0)], [1]), [0, "x", "fit", [], [(item, 1)]]):
                    with self.assertRaises(ValueError):
                        actual(r, comp)

    def test_no_invented_clock_or_missing_head(self):
        for arm in ("dynamic_q", "base", "bad"):
            with self.assertRaises(ValueError):
                fast.compile_model(ITEMS, model(True), arm)
        for arm in fast.ARMS:
            for bad in ({"mean": [0.]}, {"mean": [float("nan")]*4},
                        {"mean": [1.1]*4}, {"frozen": None}):
                with self.assertRaises(ValueError):
                    fast.compile_model(ITEMS, {**model(), **bad}, arm)
            for head in ref.needed(arm, False):
                fitted = model()
                del fitted[head]
                with self.assertRaises(ValueError):
                    fast.compile_model(ITEMS, fitted, arm)
                for values in (([0.]*3, [0.]*WIDTH[head]), ([0.]*4, []),
                               ([0.]*4, [float("inf")]*WIDTH[head])):
                    with self.assertRaises(ValueError):
                        fast.compile_model(ITEMS, {**fitted, head: values}, arm)
            for tags in ([0, 0, 0], [-1, 1, 0, 0], [False]*4):
                with self.assertRaises(ValueError):
                    fast.compile_model([tags]+ITEMS[1:], model(), arm)
