import json
import unittest
from math import log1p
from statistics import fmean

from dmpm import savings


class SavingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = savings.study()

    def test_source_and_time_order(self):
        r = self.report
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)
        self.assertFalse(r["synthetic"])
        self.assertEqual((r["source"]["table"], r["source"]["license"]), (3, "CC BY 4.0"))
        self.assertEqual(set(r["curves"]), {"Ebbinghaus", "Mack", "Seitz", "Dros"})
        self.assertEqual(r["curves"]["Dros"]["savings"][-1], .041)
        for name, curve in r["curves"].items():
            minutes = (19, 63, 525) if name == "Ebbinghaus" else (20, 60, 540)
            self.assertEqual(curve["days"], [t / 1440 for t in minutes] + [1, 2, 6, 31])
            self.assertEqual([f["test_days"] for f in curve["folds"]], [2, 6, 31])
            for i, f in enumerate(curve["folds"], start=4):
                self.assertEqual((f["n_train"], f["train_end_days"]), (i, curve["days"][i - 1]))
                self.assertEqual(f["observed"], curve["savings"][i])
                other = savings._curve(minutes, curve["savings"][:i] + [.9] * (7 - i))
                for k, model in f["models"].items():
                    changed = other["folds"][i - 4]["models"][k]
                    for field in ("prediction", "raw_prediction", "h_days", "a", "b", "train_sse"):
                        self.assertEqual(model[field], changed[field])

    def test_same_half_life_and_offered_grid(self):
        times = [0, .5, 1, 3, 6, 12]
        for name, kernel in savings._KERNELS.items():
            self.assertAlmostEqual(kernel(1), .5, places=14)
            y = [.21 + .68 * kernel(t / 4) for t in times]
            fit = savings._predict(times, y, 55)[name]
            self.assertEqual(fit["h_days"], 4)
            self.assertAlmostEqual(fit["prediction"], .21 + .68 * kernel(55 / 4))
            self.assertAlmostEqual(fit["a"], .68)
            self.assertAlmostEqual(fit["b"], .21)
            self.assertAlmostEqual(fit["train_sse"], 0)

    def test_degenerate_curves_and_negative_savings(self):
        t = [0, 1, 3, 9]
        for values in ([.5] * 4, [.1, .2, .3, .4]):
            models = savings._predict(t, values, 20)
            for k in (*savings._KERNELS, "logtime"):
                self.assertEqual(models[k]["a"], 0)
                self.assertIsNone(models[k]["h_days"])
                self.assertEqual(models[k]["prediction"], fmean(values))
        line = savings._predict(t, [.9, .7, .5, .2], 1000)["logtime"]
        self.assertLess(line["prediction"], 0)
        self.assertEqual(line["prediction"], line["raw_prediction"])
        for times, target in [([1, 2, 3], 4), ([1, 2, 2, 3], 4), (t, 9)]:
            with self.assertRaises(ValueError):
                savings._predict(times, [.5] * len(times), target)

    def test_forecasts_survive_removing_all_future_values(self):
        curves = self.report["curves"]

        def prefix(n):
            return {p: dict(days=c["days"], savings=c["savings"][:n]) for p, c in curves.items()}

        five, six = self.report["frozen_five"], self.report["selection_six"]
        self.assertEqual(savings._frozen_five(prefix(5)), five["by_curve"])
        selected = savings._selection_six(prefix(6))
        for rule in ("self", "others"):
            self.assertEqual(selected[rule], six[rule]["by_curve"])
            for name, row in selected[rule].items():
                donors = [name] if rule == "self" else [p for p in curves if p != name]
                loss = {
                    k: fmean(f["models"][k]["ae_pp"]
                             for p in donors for f in curves[p]["folds"][:2])
                    for k in savings._MODELS
                }
                winner = min(loss, key=loss.get)
                forecast = curves[name]["folds"][-1]["models"][winner]["prediction"]
                self.assertEqual(row, dict(model=winner, prediction=forecast))
        self.assertAlmostEqual(six["self"]["mae_pp"], 5.8657046343)
        self.assertAlmostEqual(six["others"]["mae_pp"], 6.9680569412)

    def test_frozen_horizons(self):
        five = self.report["frozen_five"]
        self.assertEqual(five["test_days"], [6, 31])
        self.assertAlmostEqual(five["observed_mean_drop_pp"], 5.625)
        for k in savings._MODELS:
            errors = [[], []]
            for name, c in self.report["curves"].items():
                row = five["by_curve"][name][k]
                a, b = row["predictions"]
                fit = c["folds"][1]["models"][k]
                self.assertEqual(a, fit["prediction"])
                expected = a
                if fit["h_days"] is not None:
                    expected = fit["b"] + fit["a"] * savings._KERNELS[k](31 / fit["h_days"])
                elif k == "logtime":
                    expected = fit["b"] - fit["a"] * log1p(31 / c["days"][0])
                self.assertAlmostEqual(b, min(1., expected))
                self.assertAlmostEqual(row["drop_pp"], 100 * (a - b))
                for i, value in enumerate((a, b)):
                    errors[i].append(100 * abs(value - c["savings"][5 + i]))
            self.assertEqual(five["mae_pp"][k], list(map(fmean, errors)))
        self.assertAlmostEqual(five["mean_drop_pp"]["dual"], .0000360813)
        self.assertAlmostEqual(five["mae_pp"]["dual"][1], 11.0662028295)

    def test_equal_curve_weights_and_omissions(self):
        curves = self.report["curves"]
        for mode, n in [("longest", 1), ("rolling", 3)]:
            group = self.report[mode]
            self.assertEqual(group["n_predictions"], 4 * n)
            for model in ("single", "dual", "hyperbolic", "power", "logtime", "last", "mean"):
                errors = {}
                for name, curve in curves.items():
                    rows = curve["folds"][-n:]
                    errors[name] = fmean(
                        100 * abs(f["observed"] - f["models"][model]["prediction"]) for f in rows
                    )
                    self.assertAlmostEqual(errors[name], group["by_curve"][name]["mae_pp"][model])
                self.assertAlmostEqual(fmean(errors.values()), group["mae_pp"][model])
                for skip, summary in group["leave_one_out"].items():
                    wanted = fmean(e for k, e in errors.items() if k != skip)
                    self.assertAlmostEqual(wanted, summary["mae_pp"][model])
                    self.assertAlmostEqual(wanted - summary["mae_pp"]["dual"],
                                           summary["minus_dual_pp"][model])
        final = self.report["longest"]
        self.assertAlmostEqual(final["mae_pp"]["last"], 5.625)
        self.assertAlmostEqual(final["minus_dual_pp"]["single"], 1.0138203501)
        self.assertAlmostEqual(self.report["rolling"]["minus_dual_pp"]["single"], .6887557336)

    def test_measurement_is_not_an_independent_sample(self):
        report = self.report["measurement"]
        by_count = report["repetitions"]
        self.assertEqual([round(x, 3) for x in by_count["savings"]],
                         self.report["curves"]["Dros"]["savings"])
        sec = report["seconds"]
        self.assertEqual(list(map(sum, zip(*sec["inputs"]))), [125760, 92185])
        self.assertAlmostEqual(sec["savings"][5], 3475/18830)
        self.assertAlmostEqual(sec["savings"][-1], 1515/16835)
        self.assertEqual(self.report["curves"]["Dros"]["savings"][-1], .041)
        self.assertNotEqual(sec["longest"], self.report["longest"]["mae_pp"])

    def test_separate_recognition_extrapolation(self):
        data = self.report["recognition"]
        printed = data["printed"]
        reconstructed = data["recomputed"]["inputs_pp"]
        self.assertEqual(printed["inputs_pp"][-1][-1], 11)
        self.assertEqual(reconstructed[-1][-1], 9)
        self.assertEqual(printed["interaction_pp"], [3, 2, 7])
        for model, error in (("power", 6.1187), ("logtime", 4.8808)):
            self.assertAlmostEqual(printed["scores"][model]["mae_pp"], error, delta=.00006)
            self.assertEqual(printed["scores"][model]["over"], 6)
            self.assertLess(printed["predicted_interaction_pp"][model], 2)
        # Sensitivity to common calibration: the two metrics can disagree.
        shifts = printed["minus_six_pp"]
        self.assertGreater(shifts["power"]["mae_pp"], shifts["logtime"]["mae_pp"])
        self.assertLess(shifts["power"]["mse_pp2"], shifts["logtime"]["mse_pp2"])
        self.assertAlmostEqual(printed["predictions_pp"]["power"][0],
                               35 * (35/49) ** (log1p(6)/log1p(143)))
