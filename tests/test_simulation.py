import json
import math
from itertools import islice
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from dmpm import simulation as sim
from dmpm.__main__ import _contrasts, _estimate, examples
from dmpm.simulation import Trial


class StreamTests(unittest.TestCase):
    def test_shifted_stream_and_exact_adjacency(self):
        seed, shifted = 1, 1 + 0x6D2B79F5
        self.assertEqual(list(islice(sim._uniform(seed), 1, 9)),
                         list(islice(sim._uniform(shifted), 8)))
        self.assertTrue(sim.overlap([seed, shifted], 2))
        self.assertFalse(sim.overlap([seed, shifted], 1))

    def test_wraparound_and_capacity(self):
        step = 0x6D2B79F5
        seeds = [(-2 * step) % 2**32, step]
        self.assertTrue(sim.overlap(seeds, 4))
        self.assertFalse(sim.overlap(seeds, 3))
        self.assertTrue(sim.overlap([1, 1 + 2**32], 1))
        self.assertFalse(sim.overlap([1, 1 + 2**31], 2**31))
        self.assertTrue(sim.overlap([1, 1 + 2**31, 7], 2**31))
        self.assertFalse(sim.overlap([], 1))
        self.assertFalse(sim.overlap([1], 2**32))

    def test_cross_person_overlap_between_runs(self):
        # Run 2 person 16 starts 343 draws after run 1 person 1.
        step = 0x9E3779B9
        self.assertEqual(list(islice(sim._uniform(1), 343, 409)),
                         list(islice(sim._uniform(17773 + 15 * step), 66)))
        self.assertFalse(sim.overlap([1, 17773], 409))
        streams = (s + i * step for s in (1, 17773) for i in range(96))
        self.assertTrue(sim.overlap(streams, 409))
        self.assertFalse(sim.overlap((s + i * step for s in (1, 2) for i in range(96)), 409))

    def test_invalid_stream_parameters(self):
        for draws in (0, -1, True, 1.5, 2**32 + 1):
            with self.subTest(draws=draws), self.assertRaises(ValueError):
                sim.overlap([1], draws)
        for seed in (False, 1.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                sim.overlap([seed], 1)


class RecoveryTests(unittest.TestCase):
    def test_default_seed_regression(self):
        # The first three rows were independently computed by the browser model.
        reference = {
            "null": (0.693147180560, 0.705243830084, 0.704407199385),
            "shared": (0.524779646336, 0.550511830955, 0.553093831509),
            "individual": (0.528499964162, 0.500275534176, 0.582491185631),
            "mismatch": (0.583986860191, 0.603146007690, 0.624107211804),
        }
        for world, losses in reference.items():
            with self.subTest(world=world):
                row = sim.experiment(world)
                self.assertAlmostEqual(row.common_loss, losses[0], places=10)
                self.assertAlmostEqual(row.personal_loss, losses[1], places=10)
                self.assertAlmostEqual(row.swapped_loss, losses[2], places=10)
                self.assertAlmostEqual(row.gain, row.common_loss - row.personal_loss)
                self.assertAlmostEqual(row.swap_penalty, row.swapped_loss - row.personal_loss)

    def test_mismatch_changes_the_response_law(self):
        # At lag = 2h, hyperbolic decay gives 1/3 and exponential decay gives 1/4.
        threshold = 0.1 + 0.8 / (1 + math.exp(-1))
        rng = iter([0.45, 0.9, threshold - 1e-6, 0.45, 0.9, threshold + 1e-6])
        self.assertEqual(sim._trials(rng, 2, 2, True), (Trial(1, 4, 1), Trial(1, 4, 0)))

    def test_reproducible_without_shared_random_state(self):
        expected = sim.experiment("mismatch", 123)
        self.assertNotEqual(expected, sim.experiment("mismatch", 124))
        self.assertEqual(expected, sim.experiment("mismatch", 123))

    def test_all_fit_inputs_exclude_holdout(self):
        # Mark every holdout label as zero and inspect all calibration data.
        sizes = []

        def scripted_trials(rng, h, n, mismatch):
            return (Trial(1, 1, int(n == sim.HISTORY)),) * n

        def checked_fit(rows):
            sizes.append(len(rows))
            self.assertTrue(all(t.response == 1 for t in rows))
            return 0.0

        with patch.object(sim, "_trials", scripted_trials), patch.object(sim, "_fit", checked_fit):
            row = sim.experiment("shared")
        self.assertEqual(sizes, [64 * 24] + [24] * 128)
        self.assertAlmostEqual(row.common_loss, math.log(2))
        self.assertEqual(row.gain, 0)

    def test_swapping_keeps_rows_fixed_and_gives_each_person_equal_weight(self):
        held_out = [[Trial(1, 1, 1)] * 9, [Trial(1, 1, 0)]]
        row = sim._score(0, [12, 0], held_out)
        p = 1 / (1 + math.exp(-3 * 2 ** (-1 / 12)))
        self.assertAlmostEqual(row.personal_loss, (-math.log(p) + math.log(2)) / 2)
        self.assertAlmostEqual(row.swapped_loss, (-math.log(1 - p) + math.log(2)) / 2)
        self.assertGreater(row.swap_penalty, 0)

    def test_invalid_world_or_seed(self):
        with self.assertRaises(ValueError):
            sim.experiment("unknown")
        for seed in (False, 0, 1.5, 2**31):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                sim.experiment("null", seed)

    def test_demo_probabilities(self):
        result = examples()
        self.assertAlmostEqual(result["neutral_day3"], 0.2474156848920558)
        self.assertAlmostEqual(result["cued_day3"], 0.4459980233789761)


def _rows(xs, lag=12):
    """Encode x = (2y - 1)s with s fixed at +1."""
    return [Trial(1, lag, int(x == "+")) for x in xs]


def _gain(history, future, development="-", *, history_lag=12, future_lag=12):
    common, (personal,) = sim._fit_baselines([_rows(development)], [_rows(history, history_lag)])
    rows = _rows(future, future_lag)
    return sim._loss(common, rows) - sim._loss(personal, rows)


class CounterexampleTests(unittest.TestCase):
    def test_a_independent_fair_history_and_future(self):
        cells = [_gain(h, f) for h in "+-" for f in "+-"]
        self.assertAlmostEqual(sum(cells) / 4, -0.129133048711, delta=1e-8)

    def test_b_exact_tie_depends_on_grid_order(self):
        history = _rows("+", 0)
        self.assertEqual(sim.GRID, (0, 1.5, 3, 6, 12))
        self.assertEqual(len({sim._loss(h, history) for h in sim.GRID[1:]}), 1)
        self.assertEqual(sim._fit(history), 1.5)
        self.assertAlmostEqual(_gain("+", "+", "++-", history_lag=0), -0.300433965485, delta=1e-8)
        with patch.object(sim, "GRID", sim.GRID[::-1]):
            self.assertEqual(sim._fit(history), 12)
            self.assertAlmostEqual(_gain("+", "+", "++-", history_lag=0), 0.185457728132, delta=1e-8)

    def test_c_one_changed_future_response(self):
        self.assertAlmostEqual(_gain("++-", "++-"), 0.056276174445, delta=1e-8)
        self.assertAlmostEqual(_gain("++-", "+--"), -0.193723825555, delta=1e-8)

    def test_d_only_future_delay_changes(self):
        self.assertAlmostEqual(_gain("++-", "++-"), 0.056276174445, delta=1e-8)
        self.assertAlmostEqual(_gain("++-", "++-", future_lag=1.5), -0.224935733538, delta=1e-8)

    def test_e_deliberately_leaking_future_into_fit_reverses_gain(self):
        history, future = "+", "-"
        honest = _gain(history, future, "++-")
        leaked = _gain(history + future, future, "++-")
        self.assertAlmostEqual(honest, -0.564542271868, delta=1e-8)
        self.assertAlmostEqual(leaked, 0.443723825555, delta=1e-8)

    def test_f_equal_people_vs_equal_trials(self):
        common, fitted = sim._fit_baselines([_rows("-")], [_rows("+"), _rows("+")])
        self.assertEqual(fitted, [12, 12])
        first, second = _rows("+++"), _rows("-")
        per_person = sim._score(common, fitted, [first, second]).gain
        per_trial = sim._loss(common, first + second) - sim._loss(fitted[0], first + second)
        self.assertAlmostEqual(per_person, -0.258266097423, delta=1e-8)
        self.assertAlmostEqual(per_trial, 0.116733902577, delta=1e-8)

    def test_extra_delays_work_for_mixtures_and_leave_sampler_unchanged(self):
        self.assertEqual(sim.LAGS, (1, 2, 4, 8, 16))
        posterior = (0, 0, 0, 1, 0)
        rows = [Trial(-1, t, 0) for t in (0, 1.5, 12, 2.75, 16)]
        self.assertAlmostEqual(sim._pooled_loss(posterior, rows), sim._loss(6, rows), delta=1e-8)
        for lag in (-1, math.inf, -math.inf, math.nan):
            with self.subTest(lag=lag):
                with self.assertRaises(ValueError):
                    sim._fit(_rows("+", lag))
                with self.assertRaises(ValueError):
                    sim._pooled_loss(posterior, _rows("-", lag))


class FactorialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = sim.analyze_seed()

    def test_shared_draw_schedule_and_endpoints(self):
        self.assertEqual(sim.DRAWS_PER_SEED, 32448)
        self.assertEqual(sim.FACTORIAL, tuple(f"{i:03b}" for i in range(8)))
        draws = tuple(islice(sim._uniform(sim.DEFAULT_SEED), 32448))
        predictors = None
        for name in sim.WORLDS + sim.FACTORIAL + sim.SCALE_CONTROLS:
            with self.subTest(name=name):
                rng = iter(draws)
                dev, truth, histories, tests = sim._sample(name, rng)
                self.assertIsNone(next(rng, None))
                current = [(s, t) for rows in dev + histories + tests for s, t, y in rows]
                if predictors is None:
                    predictors = current
                self.assertEqual(current, predictors)
                if name in sim.FACTORIAL:
                    u = draws[64 * 73::217]  # One scale draw per evaluation person.
                    expected = [1.5 * 8**x if name[0] == "1" else
                                (1.5 if x < 0.5 else 12.0) for x in u]
                    self.assertEqual(truth, expected)
                elif name in sim.SCALE_CONTROLS:
                    u = draws[64 * 73::217]
                    if name == "grid_matched":
                        xs = [sum(x >= t for t in (.125, .5, .875)) for x in u]
                    else:
                        xs = [1.5 + math.copysign(math.sqrt(.75), x-.5) for x in u]
                    self.assertEqual(truth, [1.5 * 2**x for x in xs])
        for code, world in (("000", "individual"), ("111", "mismatch")):
            self.assertEqual(sim.analyze(code), self.results[world])
            self.assertEqual(self.results[code], self.results[world])

    def test_independent_loss_reference(self):
        # Independent JS calculation: products of probabilities, MAP tolerance 1e-14,
        # and direct enumeration of all 128 x 127 ordered non-self pairs.
        reference = {
            "null": (0.705243830084, 0.706291501770, 0.693667303043),
            "shared": (0.550511830955, 0.553949770424, 0.525964427284),
            "000": (0.500275534176, 0.569098285655, 0.491081421177),
            "001": (0.606677975796, 0.645352997331, 0.587237413054),
            "010": (0.500186942654, 0.542427499359, 0.490092293124),
            "011": (0.605703284244, 0.633935192087, 0.586837990714),
            "100": (0.491366278680, 0.515714188560, 0.479404078433),
            "101": (0.599973941624, 0.617973624751, 0.575265762837),
            "110": (0.487577466075, 0.499928934087, 0.474619842705),
            "111": (0.603146007690, 0.614911016327, 0.579620684016),
        }
        for name, (personal, other, pooled) in reference.items():
            with self.subTest(name=name):
                row = self.results[name]
                self.assertAlmostEqual(row.personal_loss, personal, places=10)
                self.assertAlmostEqual(row.all_other_loss, other, places=10)
                self.assertAlmostEqual(row.pooled_loss, pooled, places=9)
                self.assertAlmostEqual(row.all_other_penalty, other - personal, places=10)
                self.assertAlmostEqual(row.pooled_gain, row.common_loss - pooled, places=9)
                self.assertAlmostEqual(row.update_gain, row.prior_loss - row.pooled_loss)
                self.assertAlmostEqual(row.pooled_gain, row.common_loss - row.prior_loss + row.update_gain)

    def test_confusion_counts_true_rows_and_fitted_columns(self):
        expected = {
            "null": {0: (114, 14, 0, 0, 0)},
            "shared": {2: (3, 30, 45, 34, 16)},
            "individual": {1: (9, 37, 14, 3, 3), 4: (0, 2, 3, 14, 43)},
        }
        for name, rows in expected.items():
            matrix = self.results[name].confusion
            self.assertEqual(matrix, tuple(rows.get(j, (0,) * 5) for j in range(5)))
            self.assertEqual(sum(map(sum, matrix)), 128)
        for name in ("mismatch", *sim.FACTORIAL[1:]):
            self.assertIsNone(self.results[name].confusion)

    def test_all_others_keep_equal_parameters_and_equal_person_weight(self):
        yes, no = Trial(1, 1, 1), Trial(1, 1, 0)
        # Each h=0 owner receives both the other h=0 and h=12. The last receives two zeros.
        rows = [[yes] * 9, [yes], [no]]
        p = 1 / (1 + math.exp(-3 * 2 ** (-1 / 12)))
        expected = (2 * math.log(2) - math.log(p)) / 3
        self.assertAlmostEqual(sim._all_other_loss([0, 0, 12], rows), expected)
        self.assertAlmostEqual(sim._all_other_loss([0] * 3, rows), math.log(2))
        with self.assertRaises(ValueError):
            sim._all_other_loss([0], [[yes]])

    def test_invalid_factor_or_seed(self):
        for name in ("01", "200", None):
            with self.assertRaises(ValueError):
                sim.analyze(name)
        for seed in (False, 0, 1.5, 2**31):
            with self.assertRaises(ValueError):
                sim.analyze_seed(seed)


class PoolingTests(unittest.TestCase):
    def test_map_fixed_point_uses_one_total_likelihood_per_person(self):
        development = [[Trial(1, 1, 1)] * 8, [Trial(1, 1, 0)] * 2]
        prior, iterations = sim._fit_prior(development)
        self.assertGreater(iterations, 1)
        self.assertAlmostEqual(sum(prior), 1)
        p = [0.5 if not h else 1 / (1 + math.exp(-3 * 2 ** (-1 / h))) for h in sim.GRID]
        a = [w * x**8 for w, x in zip(prior, p)]
        b = [w * (1 - x)**2 for w, x in zip(prior, p)]
        for j, w in enumerate(prior):
            self.assertAlmostEqual(w, (1 + a[j] / sum(a) + b[j] / sum(b)) / 7, delta=1e-9)
        with self.assertRaisesRegex(RuntimeError, "converge"):
            sim._fit_prior(development, max_iter=1)

    def test_stable_posterior_and_probability_mixture(self):
        likes = sim._likelihoods([Trial(1, 1, 0)] * 4096)
        self.assertEqual(sim._posterior((0.2,) * 5, likes), [1, 0, 0, 0, 0])
        p = 1 / (1 + math.exp(-3 * 2 ** (-1 / 12)))
        mixed = sim._pooled_loss((0.5, 0, 0, 0, 0.5), [Trial(1, 1, 1)])
        self.assertAlmostEqual(mixed, -math.log((0.5 + p) / 2))
        self.assertLess(mixed, (-math.log(0.5) - math.log(p)) / 2)

    def test_prior_mixes_probabilities_once_and_weights_people_equally(self):
        yes, no = [Trial(1, 1, 1)], [Trial(1, 1, 0)]
        data = ([yes, no], [1.5, 12], [yes, no], [yes * 9, no])
        with patch.object(sim, "_sample", return_value=data):
            row = sim.analyze("individual")
        p = sum(w * (0.5 if h == 0 else 1 / (1 + math.exp(-3 * 2 ** (-1 / h))))
                for w, h in zip(row.prior, sim.GRID))
        self.assertAlmostEqual(row.prior_loss, (-math.log(p) - math.log(1 - p)) / 2)

    def test_holdout_cannot_change_fits_or_posterior_and_histories_stay_local(self):
        yes = (Trial(1, 1, 1),) * 3
        no = (Trial(1, 1, 0),) * 3

        def read(first_history, test):
            data = ([yes, no], [1.5, 12], [first_history, yes], [test, test])
            with patch.object(sim, "_sample", return_value=data), \
                 patch.object(sim, "_pooled_loss", wraps=sim._pooled_loss) as score:
                result = sim.analyze("individual")
                return result, [call.args[0] for call in score.call_args_list]

        original, posteriors = read(yes, yes)
        changed, after = read(yes, no)
        self.assertEqual(original.prior, changed.prior)
        self.assertEqual(original.confusion, changed.confusion)
        self.assertEqual(posteriors, after)
        self.assertNotEqual(original.pooled_loss, changed.pooled_loss)
        local, updated = read(no, yes)
        self.assertEqual(original.prior, local.prior)
        self.assertEqual(original.prior_loss, local.prior_loss)
        self.assertNotEqual(original.update_gain, local.update_gain)
        self.assertNotEqual(posteriors[0], updated[0])
        self.assertEqual(posteriors[1], updated[1])


class CommandTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "dmpm", *args],
            cwd=Path(__file__).resolve().parents[1],
            text=True, capture_output=True, timeout=30,
        )

    def test_json_output_and_aggregation(self):
        command = self.run_cli("--json", "--runs", "2", "--seed", "7")
        self.assertEqual(command.returncode, 0, command.stderr)
        output = json.loads(command.stdout)
        self.assertTrue(output["synthetic"])
        self.assertEqual(output["runs"], 2)
        self.assertEqual(output["first_seed"], 7)
        self.assertTrue({"loss", "design", "examples"} <= output.keys())
        original = {"common_loss", "personal_loss", "swapped_loss", "gain", "swap_penalty"}
        for values in output["world_means"].values():
            self.assertTrue(original <= values.keys())
            self.assertIs(type(values["positive_gain_runs"]), int)
        self.assertEqual(set(output["world_means"]), set(sim.WORLDS))
        gains = [sim.experiment("individual", seed).gain for seed in (7, 8)]
        result = output["world_means"]["individual"]
        self.assertAlmostEqual(result["gain"], sum(gains) / 2)
        self.assertEqual(result["positive_gain_runs"], sum(gain > 0 for gain in gains))
        self.assertAlmostEqual(result["update_gain"], result["prior_loss"] - result["pooled_loss"])

    def test_factorial_uses_within_seed_contrasts(self):
        # Columns 000..111. Endpoint differences are 10, 20, 30.
        rows = [[10, 14, 4, 6, 16, 20, 14, 20],
                [20, 24, 14, 16, 36, 40, 34, 40],
                [30, 34, 24, 26, 56, 60, 54, 60]]
        effects = [_contrasts(dict(zip(sim.FACTORIAL, row))) for row in rows]
        for key, expected in (("scale", 19), ("kernel", -4), ("noise", 4), ("111-000", 20)):
            self.assertAlmostEqual(_estimate([r[key] for r in effects])["mean"], expected)
        self.assertAlmostEqual(_estimate([r["111-000"] for r in effects])["mcse"], 10/math.sqrt(3))
        self.assertIsNone(_estimate([1.0])["mcse"])

    def test_fixed_panel_metadata_and_invalid_combinations(self):
        result = self.run_cli("--panel", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["permutation"]["assignments"], 70)
        self.assertNotIn("first_seed", report)
        for args in (("--panel", "--seed", "1"), ("--panel", "--cue"),
                     ("--people", "--json"), ("--rolling", "--stride", "0"),
                     ("--bootstrap", "1"), ("--search", "dense")):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli(*args).returncode, 2)

    def test_bad_seed_interval_or_run_count(self):
        for args in (("--seed", "2147483647", "--runs", "2"), ("--runs", "0")):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli(*args).returncode, 2)

    def test_cli_rejects_overlapping_streams_before_scoring(self):
        for args in (("--longitudinal", "--seed", "1", "--runs", "2", "--stride", "17772"),
                     ("--rolling", "--seed", "1", "--runs", "2", "--stride", "1831565813"),
                     ("--selection", "--runs", "200000"),
                     ("--factorial", "--runs", "200000")):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("streams overlap", result.stderr)
