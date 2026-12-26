import math
import unittest
from dataclasses import replace

from dmpm.seeking import (Willingness, error_persistence, estimate, gaze, keyboard,
                          observational_twins, sample_row, willingness)


def row(first="left", **extras):
    r = dict(Participant="x", participant="x", Trial="1", Session="Fixed",
             LeftTime="2", RightTime="1", Left_Gazetime_New="500", Right_Gazetime_New="1300",
             LEFT_PRESENTATION_TIME_REV="1000", RIGHT_PRESENTATION_TIME_REV="2000",
             Response1=first, Response2="right", Conf1=".8", Conf2=".9",
             DotNumberLeft="23", DotNumberRight="20", CipResponse='["\'right\'", "\'left\'"]')
    r["ChosenTime"], r["UnchosenTime"] = ("2", "1") if first == "left" else ("1", "2")
    return {**r, **extras}


class WillingnessTests(unittest.TestCase):
    def test_wave_local_items_and_nonreturnees(self):
        a = [Willingness(i, 1, v) for i, v in enumerate((1, -3, 1))]
        b = [Willingness(i, 7, v) for i, v in enumerate((3, -1))]
        out = willingness(a, b, draws=0)
        self.assertEqual((out["first_people"], out["returnees"]), (3, 2))
        p = 2.5 / 4
        self.assertEqual(out["baseline"], p)
        self.assertEqual(out["later_rate"], 0.5)
        expected_score = -(math.log((1 + 10 * p) / 11) + math.log(1 - 10 * p / 11)) / 2
        self.assertAlmostEqual(out["personal_nll"], expected_score)
        self.assertGreater(out["shuffled_minus_own"]["mean"], 0)

    def test_no_followup_in_fit_and_balanced_weight(self):
        a = [Willingness(i, 1, v) for i, v in enumerate((1, -3))]
        b = [Willingness(0, i, -1) for i in range(3)] + [Willingness(1, 2, 1)]
        out = willingness(a, b, draws=30)
        self.assertEqual(out["later_rate"], 0.5)
        self.assertEqual(out["baseline"], willingness(a, a)["baseline"])
        self.assertLess(out["population_minus_own"]["mean"], 0)
        self.assertEqual(out, willingness(reversed(a), reversed(b), draws=30))

    def test_sharp_person_level_attrition_bounds(self):
        import itertools

        # Two unknown people, with opposite response histories.
        a = [Willingness(i, 1, r) for i, r in enumerate((1, -1, 2, -2))]
        b = [Willingness(i, 4, r) for i, r in enumerate((1, -1))]
        metric = willingness(a, b, draws=0)["brier"]
        completions = []
        for values in itertools.product((1, -1), repeat=2):
            follow = b + [Willingness(i, 4, r) for i, r in enumerate(values, 2)]
            outcome = willingness(a, follow, draws=0)["brier"]
            self.assertIsNone(outcome["missing_mean_gain_at_break_even"])
            completions.append(outcome["returnee_gain"]["mean"])
        lo, hi = metric["full_cohort_bounds"]
        self.assertAlmostEqual(lo, min(completions))
        self.assertAlmostEqual(hi, max(completions))
        self.assertLess(lo, 0)
        self.assertGreater(metric["returnee_gain"]["mean"], 0)
        self.assertAlmostEqual(hi, 0.25 - (5 / 11) ** 2)

    def test_bad_keys(self):
        a = [Willingness(1, 1, 2), Willingness(2, 2, -2)]
        for invalid in (a[:1], a + a, a + [Willingness(3, 3, 1)]):
            with self.assertRaises(ValueError):
                willingness(a, invalid)
        with self.assertRaises(ValueError):
            Willingness(1, 1, 0)
        with self.assertRaises(ValueError):
            Willingness(True, 1, 1)

    def test_cluster_summary(self):
        self.assertEqual(estimate([3] * 9, 40, 8)["conditional_95"], [3, 3])
        for values, draws in (([], 1), ([math.nan], 13), ([1, 2], -1)):
            with self.assertRaises(ValueError):
                estimate(values, draws, 8)


class SamplingTests(unittest.TestCase):
    def test_duration_revision_is_condition_specific(self):
        fixed = sample_row(row(), "Fixed")
        self.assertEqual(fixed.chosen, 0.5)
        self.assertEqual(fixed.other, 1.3)
        self.assertEqual(fixed.old_gap, 1)
        self.assertEqual(sample_row(row("right"), "Fixed").chosen, 1.3)
        free = sample_row(row(Session="Free"), "Free")
        self.assertEqual(free.chosen, 2)
        contrast = gaze([free], [fixed], draws=0)
        self.assertAlmostEqual(contrast["free_minus_fixed_seconds"]["mean"], 1.8)
        self.assertEqual(contrast["old_columns_seconds"]["mean"], 0)

    def test_equal_person_means_and_quality_strata(self):
        a = sample_row(row(Session="Free"), "Free")
        b = sample_row(row(Left_Gazetime_New="1300"), "Fixed")
        c = replace(a, person="y", chosen=1.0)
        d = replace(b, person="y")
        bad = sample_row(row(Trial="2", Left_Gazetime_New="3040", Conf2="1.02",
                             DotNumberLeft="20"), "Fixed")
        res = gaze([a, c], [b, bad, d], draws=0)
        self.assertEqual(res["fixed"]["clean_trials"], 2)
        self.assertEqual(res["fixed"]["ties"], 1)
        self.assertEqual(res["fixed"]["over_window"], 1)
        self.assertEqual(res["fixed"]["outside_confidence_scale"], 1)
        self.assertEqual(res["sensitivity_seconds"]["mean"], 0.5)
        with self.assertRaises(ValueError):
            gaze([a, c], [b])
        with self.assertRaises(ValueError):
            gaze([a], [bad])

    def test_first_key_standardization_and_skips(self):
        left = sample_row(row(), "keyboard")
        right = sample_row(row("right", Trial="2"), "keyboard")
        none = sample_row(row(Trial="3", CipResponse="['None']", LeftTime="0",
                              RightTime="0", ChosenTime="0", UnchosenTime="0"), "keyboard")
        x = keyboard([left, right, none, replace(right, trial="4")])
        self.assertEqual(x["no_key"], 1)
        self.assertEqual(x["balanced_first_key_agreement"]["mean"], 0.5)
        self.assertEqual(x["left_key_rate"], 0)
        with self.assertRaises(ValueError):
            keyboard([left, right, right])

    def test_two_exact_worlds_and_sharp_bounds(self):
        import itertools

        res = observational_twins((187, 117, 135, 194))
        self.assertAlmostEqual(res["viewing_first"]["effect"], 187 / 304 - 135 / 329)
        self.assertEqual(res["latent_first"]["effect"], 0)
        self.assertEqual(res["consistency_bounds"], [-252 / 633, 381 / 633])
        # Enumerate every missing binary potential outcome in tiny tables.
        for cells in itertools.product(range(3), repeat=4):
            a, b, c, d = cells
            if not min(a + b, c + d, a + c, b + d):
                with self.assertRaises(ValueError):
                    observational_twins(cells)
                continue
            n = sum(cells)
            effects = [(a - c + sum(z[a + b:]) - sum(z[:a + b])) / n
                       for z in itertools.product((0, 1), repeat=n)]
            bounds = observational_twins(cells)["consistency_bounds"]
            self.assertEqual(bounds, [min(effects), max(effects)])
        for bad in ((3, -1, 1, 2), (True, 2, 3, 4), (1, 3, 1.1, 2)):
            with self.assertRaises(ValueError):
                observational_twins(bad)

    def test_error_orientation_and_ties(self):
        # Dot count on the right is lower. Initial right is an error.
        r = sample_row(row("right", Session="Free"), "Free")
        self.assertTrue(r.initial_wrong)
        correct = sample_row(row(Session="Free", Trial="8"), "Free")
        self.assertFalse(correct.initial_wrong)
        rows = [r, replace(r, trial="2", final="left"),
                replace(r, trial="3", chosen=3),
                replace(r, trial="4", chosen=3, final="left"),
                replace(r, trial="5", chosen=r.other),
                replace(r, trial="6", tie=True), correct]
        result = error_persistence(rows)
        self.assertEqual(result["counts"], [1] * 4)
        self.assertEqual(result["equal_time_excluded"], 1)

    def test_bad_data(self):
        for args, arm in ((dict(Session="Free"), "Fixed"),
                          (dict(ChosenTime="9", Session="Free"), "Free"),
                          (dict(CipResponse="[]"), "keyboard"),
                          (dict(Right_Gazetime_New="nan"), "Fixed"),
                          (dict(Right_Gazetime_New="-3"), "Fixed"),
                          (dict(LeftTime="0.5"), "keyboard")):
            with self.assertRaises(ValueError):
                sample_row(row(**args), arm)
