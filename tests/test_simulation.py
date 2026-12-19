import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from dmpm import simulation as sim
from dmpm.__main__ import examples
from dmpm.simulation import Trial


class RecoveryTests(unittest.TestCase):
    def test_default_seed_regression(self):
        # The first three rows were independently computed by the browser model.
        reference = {
            "null": (0.693147180560, 0.705243830084, 0.704407199385),
            "shared": (0.524779646336, 0.550511830955, 0.553093831509),
            "individual": (0.528499964162, 0.500275534176, 0.582491185631),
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
        self.assertEqual(set(output["world_means"]), set(sim.WORLDS))
        gains = [sim.experiment("individual", seed).gain for seed in (7, 8)]
        result = output["world_means"]["individual"]
        self.assertAlmostEqual(result["gain"], sum(gains) / 2)
        self.assertEqual(result["positive_gain_runs"], sum(gain > 0 for gain in gains))

    def test_bad_seed_interval_or_run_count(self):
        for args in (("--seed", "2147483647", "--runs", "2"), ("--runs", "0")):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli(*args).returncode, 2)
