"""Synthetic, independent tests for the R65 three-level predictor."""
from copy import deepcopy
from random import Random
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch

from research.round65 import fast as f


CATALOG = [[0, 0, 0, 0], [0, 1, 1, 2], [1, 1, 0, 1], [0, 0, 0, 2]]


def sample():
    return dict(items=deepcopy(CATALOG), rows=[
        [1, "a", "fit", [(0, 1), (1, 1)], [(2, 1), (0, 1), (1, 0)]],
        [2, "b", "fit", [(2, 0)], [(1, 0)]],
        [1, "c", "fit", [], [(0, 1), (3, 0)]],
        [3, "d", "first", [(3, 0)], [(2, 0)]],
        [4, "e", "recover", [], [(1, 1)]],
    ])


def manual(r, model, mode="base"):
    """Slow full prefix scans, no state tables or integer mass indexing."""
    mu = model["mean"]
    intercept, slopes = model["fast"]
    past = [(i, y, .625) for i, y in r[3]]
    for j, label in r[4]:
        groups = (past,
                  [e for e in past if CATALOG[e[0]][0] == CATALOG[j][0]],
                  [e for e in past if CATALOG[e[0]][::2] == CATALOG[j][::2]])
        score = 0.
        for k, (group, c) in enumerate(zip(groups, (8, 4, 2), strict=True)):
            if k < {"item": 0, "person": 1, "subject": 2, "base": 3}[mode]:
                rsum = sum(weight*(y-mu[i]) for i, y, weight in group)
                score += slopes[k]*rsum/(c+sum(w for _, _, w in group))
        p = intercept[j]+score*4*mu[j]*(1-mu[j])
        yield min(.99, max(.01, p))
        past.append((j, label, 1.))


class FastBaseTests(TestCase):
    def test_fit_satisfies_full_weighted_normal_equations(self):
        # Check all intercept and slope gradients without reproducing the
        # implementation's eliminated system or 3x3 solver.
        data = sample()
        fitted = f.fit(data)
        mu = fitted["mean"]
        self.assertEqual(mu, [.6, .6, .4, .5])
        intercept, slopes = fitted["fast"]
        residual = [.08*(a-p) for a, p in zip(intercept, mu)] + [.2*b for b in slopes]
        for r in data["rows"][:3]:
            past = [(i, y, .625) for i, y in r[3]]
            for j, y in r[4]:
                x = [float(i == j) for i in range(4)]
                for indices, pseudo in (([], 8), ([0], 4), ([0, 2], 2)):
                    same = [(k, t, w) for k, t, w in past
                            if all(CATALOG[k][i] == CATALOG[j][i] for i in indices)]
                    d = sum((t-mu[k])*w for k, t, w in same)
                    x.append(4*mu[j]*(1-mu[j])*d/(pseudo+sum(v[2] for v in same)))
                p = sum(a*b for a, b in zip(x, intercept+slopes, strict=True))
                for k in range(len(x)):
                    residual[k] += x[k]*(p-y)/len(r[4])
                past.append((j, y, 1.))
        self.assertLess(max(map(abs, residual)), 1e-12)

    def test_other_development_folds_untouched(self):
        data = sample()
        wanted = f.fit(data)
        data["rows"][3:] = [(99, None, "first"), (0, None, "recover")]
        self.assertEqual(f.fit(data), wanted)
        data["rows"].append([9, "test", "test", [], []])
        with self.assertRaises(ValueError):
            f.fit(data)

    def test_target_feedback_cannot_change_its_own_forecast(self):
        fitted = f.fit(sample())
        for backend in ("dense", "sparse"):
            comp = f.compile_model(CATALOG, fitted, backend=backend)
            paths = [list(f.forecasts([None, None, None, [], [(0, y), (0, 0)]], comp))
                     for y in (0, 1)]
            self.assertEqual(paths[0][0], paths[1][0])
            self.assertNotEqual(paths[0][1], paths[1][1])
            self.assertEqual(paths[0][0], fitted["fast"][0][0])

    def test_no_peeking_at_current_answer_or_future_length(self):
        trace = []
        class Event:
            def __getitem__(self, i):
                trace.append(i)
                return (0, 1)[i]
        class Stream:
            def __len__(self):
                raise AssertionError("target count")
            def __iter__(self):
                yield Event()
                trace.append("next")
                yield Event()

        for backend in ("dense", "sparse"):
            trace.clear()
            compiled = f.compile_model(CATALOG, f.fit(sample()), backend=backend)
            output = f.forecasts([None, None, None, iter(()), Stream()], compiled)
            next(output)
            self.assertEqual(trace, [0])
            next(output)
            self.assertEqual(trace, [0, 1, "next", 0])
            self.assertEqual(list(output), [])
            self.assertEqual(trace, [0, 1, "next", 0, 1])

    def test_equivalence_across_cache_limit_and_scope_masks(self):
        rng = Random(65119)
        def events(n):
            return [(rng.randrange(4), rng.randrange(2)) for _ in range(n)]
        fitted = f.fit(sample())
        for n in (0, 1, 4, 8, 104):
            row = [None, None, None, events(n), events(79)]
            for mode in f.MODES:
                compiled = [f.compile_model(CATALOG, fitted, backend=k, mode=mode)
                            for k in ("dense", "sparse")]
                a, b = ([v.hex() for v in f.forecasts(row, c)] for c in compiled)
                self.assertEqual(a, b)
                for v, w in zip(a, manual(row, fitted, mode), strict=True):
                    self.assertAlmostEqual(float.fromhex(v), w, places=14)

    def test_distinct_subjects_with_same_topic_code(self):
        model = dict(mean=[.5]*4, frozen=False, fast=[[.5]*4, [0., 0., 1.]])
        comp = f.compile_model(CATALOG, model)
        def first(j):
            return next(f.forecasts([0, None, None, [(0, 1)], [(j, 0)]], comp))
        self.assertEqual(first(2), .5)
        self.assertEqual(first(1), .5)
        self.assertGreater(first(3), .5)
        self.assertEqual(first(3), first(0))

    def test_replay_and_interleaved_state_isolation(self):
        data = sample()
        fitted = f.fit(data)
        comp = f.compile_model(data["items"], fitted)
        expected = [list(f.forecasts(r, comp)) for r in data["rows"]]
        self.assertEqual(f.losses(data, fitted), [
            fmean((p-y)**2 for p, (_, y) in zip(values, r[4], strict=True))
            for r, values in zip(data["rows"], expected, strict=True)])
        fitted["fast"][0][0] = -100.
        data["items"][1][0] = 99
        left, right = (f.forecasts(r, comp) for r in data["rows"][:2])
        self.assertEqual(next(left), expected[0][0])
        self.assertEqual(list(right), expected[1])
        self.assertEqual(list(left), expected[0][1:])
        self.assertEqual(list(f.forecasts(data["rows"][0], comp)), expected[0])

    def test_sparse_fallback_large_number_of_distinct_keys(self):
        sparse = [[10**9+j, 0, 10**8, 2] for j in range(35)]
        model = dict(mean=[.4]*35, frozen=False, fast=[[.5]*35, [1., 2., 3.]])
        comp = f.compile_model(sparse, model)
        self.assertFalse(comp.dense)
        self.assertEqual(comp.size, 70)
        self.assertFalse(comp.cache)
        alternate = f.compile_model(sparse, model, backend="dense")
        row = (0, None, None, [(34, 0)], [(34, 1), (0, 0), (15, 1)])
        self.assertEqual(list(f.forecasts(row, comp)), list(f.forecasts(row, alternate)))

    def test_invalid_item_label_and_missing_response(self):
        for backend in ("dense", "sparse"):
            compiled = f.compile_model(CATALOG, f.fit(sample()), backend=backend)
            for item in (-1, 4, 1.2, True, None):
                with self.assertRaises(ValueError):
                    next(f.forecasts((0, None, None, [], [(item, 1)]), compiled))
            for y in (2, -1, None, float("nan"), True):
                path = f.forecasts((0, None, None, [], [(1, y)]), compiled)
                next(path)
                with self.assertRaises(ValueError):
                    next(path)

    def test_model_and_training_validation(self):
        good = f.fit(sample())
        for change in (dict(frozen=True), dict(mean=[]), dict(mean=[.5, .7, 2., .4]),
                       dict(fast=[[.4]*4, [0., 0., float("inf")]]),
                       dict(fast=[[.4]*4, []])):
            with self.assertRaises(ValueError):
                f.compile_model(CATALOG, dict(good, **change))
        for items in ([], [[-1, 0, 0, 0]], [[1, 2]], [[False, 0, 0, 0]]):
            with self.assertRaises(ValueError):
                f.compile_model(items, good)
        with self.assertRaises(ValueError):
            f.fit(dict(items=CATALOG, rows=[]))
        with self.assertRaises(ValueError):
            f.fit(dict(items=CATALOG, rows=[(0, None, "fit", [], [])]))

    def test_foreign_manifest_refused_before_block_read(self):
        with patch("pathlib.Path.read_bytes", return_value=b'{"stage":"test"}') as read:
            with self.assertRaises(ValueError):
                f.development("synthetic")
            read.assert_called_once()
