"""Offline tests using synthetic choices and observed rewards only."""

import json
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import bandit as b, transfer as tr


@unittest.skipIf(np is None, "optional NumPy dependency")
class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3805)
        cls.a = rng.integers(1, 3, (11, 2, 72))
        cls.r = rng.integers(1, 100, cls.a.shape)
        cls.ids = tr._folds(len(cls.a), tr.SEED)
        cls.locks, _ = tr._freeze(cls.a[:, 0], cls.r[:, 0], cls.ids)
        cls.report = tr.study(cls.a, cls.r)

    def test_split_and_only_training_people_reach_global_fit(self):
        seed = 98731
        order = np.random.Generator(np.random.PCG64(seed)).permutation(len(self.a))
        expected = np.array_split(order, 5)
        ids = tr._folds(len(self.a), seed)
        self.assertFalse(np.array_equal(ids, self.ids))
        with patch.object(b, "_fit", wraps=b._fit) as fit:
            report = tr.study(self.a, self.r, seed=seed)
        self.assertEqual(fit.call_count, 5)
        self.assertEqual(report["design"]["seed"], seed)
        for k, test in enumerate(expected):
            np.testing.assert_array_equal(np.flatnonzero(ids == k), np.sort(test))
            row = report["folds"][k]
            self.assertEqual(row["test_people"], len(test))
            self.assertEqual(row["train_people"], len(self.a)-len(test))
            for actual, data in zip(fit.call_args_list[k].args, (self.a, self.r)):
                np.testing.assert_array_equal(actual, data[ids != k, 0])

    def test_calibration_score_equations_and_hard_selection(self):
        x = np.stack(list(b._features(self.a[:, 0], self.r[:, 0])), axis=1)
        y = (self.a[:, 0] == 2).astype(float)
        for fold in range(5):
            train = self.ids != fold
            population, _, _ = b._fit(self.a[train, 0], self.r[train, 0])
            for i in np.flatnonzero(~train):
                for regime, locks in self.locks.items():
                    lock = locks[i]
                    for name, fit in lock.fits.items():
                        self.assertFalse(fit.intercepts.flags.writeable or fit.slopes.flags.writeable)
                        if name == "zero_history_strong":
                            self.assertEqual(fit.intercepts[0], 0.)
                            np.testing.assert_array_equal(fit.slopes, population["strong"].slopes)
                            continue
                        ref = population[name]
                        self.assertEqual((fit.scale, fit.cols), (ref.scale, ref.cols))
                        np.testing.assert_array_equal(fit.slopes[1:], ref.slopes[1:])
                        z = fit.intercepts[0] + x[i][:, fit.cols] @ fit.slopes
                        residual = y[i] - 1/(1 + np.exp(-z))
                        self.assertAlmostEqual(residual.sum(), fit.intercepts[0], places=8)
                        change = fit.slopes[0] - ref.slopes[0]
                        target = x[i, :, 0] @ residual if regime == "with_inertia" else 0.
                        self.assertAlmostEqual(change, target, places=8)
                        if name in b._PERSONAL:
                            losses = []
                            for j in b._PERSONAL[name]:
                                z = fit.intercepts[0] + x[i][:, (0, 1, j)] @ fit.slopes
                                losses.append(np.logaddexp(0, (1-2*y[i])*z).sum())
                            chosen = lock.personal[name]
                            self.assertFalse(chosen.flags.writeable)
                            self.assertEqual(chosen[0], b._PERSONAL[name][np.argmin(losses)])

    def _assert_same_lock(self, before, after):
        self.assertEqual(before.fits.keys(), after.fits.keys())
        self.assertEqual(before.personal.keys(), after.personal.keys())
        for name, fit in before.fits.items():
            current = after.fits[name]
            self.assertEqual((fit.scale, fit.cols), (current.scale, current.cols))
            np.testing.assert_array_equal(fit.intercepts, current.intercepts)
            np.testing.assert_array_equal(fit.slopes, current.slopes)
        for name in before.personal:
            np.testing.assert_array_equal(before.personal[name], after.personal[name])

    def test_new_person_does_not_calibrate_fold_mate_or_zero_history(self):
        i, j = np.flatnonzero(self.ids == 0)[:2]
        changed = self.a[:, 0].copy()
        changed[i] = 1
        other, _ = tr._freeze(changed, self.r[:, 0], self.ids)
        for regime, original in self.locks.items():
            after = other[regime]
            self._assert_same_lock(original[j], after[j])
            no_history = "zero_history_strong"
            np.testing.assert_array_equal(original[i].fits[no_history].slopes,
                                          after[i].fits[no_history].slopes)
            self.assertNotEqual(original[i].fits["strong"].intercepts[0],
                                after[i].fits["strong"].intercepts[0])

    def test_fold_mate_reward_isolation_and_person_permutation(self):
        ids = np.array([0, 0, 1, 2, 3, 4])
        a, r = self.a[:6], self.r[:6]
        changed = r.copy()
        changed[1, 0] = 100-r[1, 0]
        order = np.array([1, 0, 2, 3, 4, 5])
        for block in (0, 1):
            x = np.stack(list(b._features(a[:, block], r[:, block])), axis=1)
            permuted = np.stack(list(b._features(a[order, block], r[order, block])), axis=1)
            self.assertFalse(np.array_equal(x[0], x[1]))
            np.testing.assert_array_equal(permuted, x[order])

        # Subjects 0 and 1 share a held-out fold. Swapping just these two leaves
        # their four training rows in the same order, so bitwise equality is fair.
        base, _ = tr._freeze(a[:, 0], r[:, 0], ids)
        other, _ = tr._freeze(a[:, 0], changed[:, 0], ids)
        swapped, _ = tr._freeze(a[order, 0], r[order, 0], ids[order])
        for key in ("intercept_only", "with_inertia"):
            self._assert_same_lock(base[key][0], other[key][0])
            self.assertNotEqual(base[key][1].fits["strong"].intercepts[0],
                                other[key][1].fits["strong"].intercepts[0])
            for i in (0, 1):
                self._assert_same_lock(base[key][order[i]], swapped[key][i])
            first = tr._score(a[:, 1], r[:, 1], base[key])
            second = tr._score(a[:, 1], changed[:, 1], other[key])
            reordered = tr._score(a[order, 1], r[order, 1], swapped[key])
            for name, scores in first.items():
                np.testing.assert_array_equal(scores[0], second[name][0])
                np.testing.assert_array_equal(scores[order[:2]], reordered[name][:2])

    def test_block_two_never_enters_calibration_and_last_reward_is_irrelevant(self):
        a, r = self.a.copy(), self.r.copy()
        a[:, 1], r[:, 1] = 3-a[:, 1], 100-r[:, 1]
        with patch.object(tr, "_freeze", wraps=tr._freeze) as freeze:
            changed = tr.study(a, r)
        freeze.assert_called_once()
        for arg, raw in zip(freeze.call_args.args[:2], (self.a, self.r)):
            np.testing.assert_array_equal(arg, raw[:, 0])
        self.assertEqual(self.report["folds"], changed["folds"])
        for key in self.locks:
            self.assertEqual(self.report[key]["diagnostics"], changed[key]["diagnostics"])
            self.assertNotEqual(self.report[key]["models"], changed[key]["models"])
        r = self.r.copy()
        r[:, :, -1] = 100-r[:, :, -1]
        self.assertEqual(self.report, tr.study(self.a, r))

    def test_person_weighting_fold_means_and_difference_of_gains(self):
        self.assertEqual(self.report, json.loads(json.dumps(self.report, allow_nan=False)))
        x = np.stack(list(b._features(self.a[:, 1], self.r[:, 1])), axis=1)
        y = (self.a[:, 1] == 2).astype(float)
        rows = {}
        for key, locks in self.locks.items():
            section = self.report[key]
            scores = {}
            for name, model in section["models"].items():
                pairs = []
                for i, lock in enumerate(locks):
                    base = name.removeprefix("personal_")
                    fit = lock.fits[base]
                    cols = fit.cols if base == name else (0, 1, lock.personal[base][0])
                    z = fit.intercepts[0] + x[i][:, cols] @ fit.slopes
                    p = 1/(1+np.exp(-z))
                    pairs.append([-np.log(np.where(y[i], p, 1-p)).mean(), ((p-y[i])**2).mean()])
                scores[name] = np.asarray(pairs)
                np.testing.assert_allclose([model["log_loss"], model["brier"]],
                                           scores[name].mean(axis=0), atol=1e-14)
            rows[key] = scores
            for name, paired in section["paired"].items():
                left, right = name.split("_minus_")
                self._check_pair(paired, scores[left]-scores[right])
        adjusted = self.report["inertia_adjustment"]
        reduction = {k: rows["intercept_only"][k]-rows["with_inertia"][k]
                     for k in rows["intercept_only"]}
        for k, pair in adjusted["loss_reduction"].items():
            self._check_pair(pair, reduction[k])
        for k in ("single", "dual", "q"):
            self._check_pair(adjusted["personal_gain_reduction"][k],
                             reduction[k]-reduction["personal_" + k])

    def _check_pair(self, stats, diff):
        for metric, values in zip(("log_loss", "brier"), diff.T):
            item = stats[metric]
            self.assertAlmostEqual(item["mean"], values.mean())
            self.assertAlmostEqual(item["se"], values.std(ddof=1)/np.sqrt(len(values)))
            means = [values[self.ids == j].mean() for j in range(5)]
            np.testing.assert_allclose(item["fold_means"], means, atol=1e-14)
            self.assertEqual(item["positive_folds"], sum(v > 0 for v in means))

    def test_pure_inertia_cannot_create_a_reward_memory_gain(self):
        t = np.arange(72)
        profiles = np.array([1+t % 2, 1+(t//6) % 2])
        a = np.repeat(np.tile(profiles, (5, 1))[:, None, :], 2, axis=1)
        report = tr.study(a, np.full_like(a, 50))
        self.assertGreater(report["inertia_adjustment"]["loss_reduction"]["strong"]
                           ["log_loss"]["mean"], .1)
        for key in self.locks:
            for k in ("single", "dual", "q"):
                pair = report[key]["paired"][f"{k}_minus_personal_{k}"]
                self.assertEqual(pair["log_loss"]["ties"], len(a))
                self.assertEqual(report[key]["diagnostics"]["personal_counts"][k],
                                 [len(a), 0, 0, 0, 0, 0])

    def test_reject_invalid_inputs(self):
        a, r = self.a, self.r
        for bad_a, bad_r in ((a[:4], r[:4]), (a[:, :1], r[:, :1]), (a, r[:, 0]),
                             (a[:, :, 1:], r[:, :, 1:]), (a*0, r), (a.astype(bool), r),
                             (a.astype(str), r), (a, r*0), (a, r+100), (a, r*np.nan),
                             (a, r*np.inf), (a, r.astype(complex))):
            with self.assertRaises(ValueError):
                tr.study(bad_a, bad_r)
        for seed in (True, -1, 2**64, 1.25, "123"):
            with self.assertRaises(ValueError):
                tr.study(a, r, seed=seed)

    def test_mixture_against_direct_trial_probabilities(self):
        x = np.stack(list(b._features(self.a[:, 1], self.r[:, 1])), axis=1)
        y = (self.a[:, 1] == 2).astype(float)
        mixture = self.report["probability_mixture"]
        for key, locks in self.locks.items():
            for name in ("single", "dual", "q"):
                section = mixture[key][name]
                shared, hard = np.empty_like(y), np.empty_like(y)
                for i, lock in enumerate(locks):
                    fit = lock.fits[name]
                    for prob, col in ((shared, fit.cols[-1]), (hard, lock.personal[name][0])):
                        z = fit.intercepts[0] + x[i][:, (0, 1, col)] @ fit.slopes
                        prob[i] = 1 / (1 + np.exp(-z))
                same = np.all(shared == hard, axis=1)
                self.assertEqual(section["identical_predictions"], int(same.sum()))

                def losses(p):
                    return (-np.log(np.where(y, p, 1-p)), (y-p)**2)

                for label, w in (("hard", 1.), ("primary", .25), ("sensitivity", .5)):
                    model = section[label]
                    self.assertEqual(model["weight"], w)
                    actual = losses((1-w)*shared + w*hard)
                    for metric, ref, new in zip(("log_loss", "brier"), losses(shared), actual):
                        self.assertAlmostEqual(section["shared"][metric], ref.mean())
                        stats = model[metric]
                        d = (new - ref).mean(axis=1)
                        self.assertAlmostEqual(stats["mean"], new.mean())
                        self.assertAlmostEqual(stats["gain"], -d.mean())
                        self.assertAlmostEqual(stats["mean_positive_excess"], np.maximum(d, 0).mean())
                        self.assertEqual(stats["improved_rate"], (d < -1e-12).mean())
                        self.assertEqual(stats["harmed_rate"], (d > 1e-12).mean())
                        self.assertEqual(stats["other_ties"], ((abs(d) <= 1e-12) & ~same).sum())
                    worst = (actual[0] - losses(shared)[0]).max()
                    self.assertAlmostEqual(model["log_loss"]["max_trial_excess"], worst)
                    if w < 1:
                        self.assertLessEqual(worst, model["log_bound"] + 1e-14)

    def test_reversal_and_strict_jensen_gap(self):
        # Two people, one observed success each. Hard loses, a quarter mix wins.
        p = np.array([[.99], [.15]])
        z = np.log(p / (1-p))
        out = tr._mixture(np.ones_like(p), np.zeros_like(p), z)
        self.assertEqual(out, tr._mixture(np.zeros_like(p), np.zeros_like(p), -z))
        for metric in ("log_loss", "brier"):
            hard, shared = out["hard"][metric]["mean"], out["shared"][metric]
            quarter = out["primary"][metric]
            self.assertGreater(hard, shared)
            self.assertLess(quarter["mean"], shared)
            self.assertGreater(out["sensitivity"][metric]["mean"], shared)
            self.assertLess(quarter["mean"], .75*shared + .25*hard)
            self.assertGreater(quarter["mean_positive_excess"], 0)
            self.assertEqual(quarter["harmed_rate"], .5)

    def test_underflow_bound_and_distinct_ties(self):
        a = np.array([[-10000.], [-1000.], [0.], [1000.]])
        h = np.array([[-10000.], [-2000.], [1e-16], [2000.]])
        out = tr._mixture(np.ones_like(a), a, h)
        self.assertEqual(out["identical_predictions"], 1)
        equal = tr._mixture(np.ones_like(a), a, a)
        for label, w in (("primary", .25), ("sensitivity", .5)):
            trial = out[label]["log_loss"]
            self.assertEqual(trial["other_ties"], 2)
            self.assertEqual(trial["harmed_rate"], .25)
            self.assertEqual(out[label]["brier"]["other_ties"], 3)
            self.assertAlmostEqual(trial["max_trial_excess"], -np.log(1-w))
            self.assertAlmostEqual(trial["mean_positive_excess"], -np.log(1-w)/4)
            good = tr._mixture(np.ones((1, 1)), a[:1], -a[:1])[label]
            self.assertAlmostEqual(good["log_loss"]["mean"], -np.log(w))
            self.assertAlmostEqual(good["brier"]["mean"], (1-w)**2)
            for metric in ("log_loss", "brier"):
                self.assertEqual(equal[label][metric]["mean"], equal["shared"][metric])
                for field in ("gain", "improved_rate", "harmed_rate", "mean_positive_excess"):
                    self.assertEqual(equal[label][metric][field], 0.)

    def test_mixture_no_future_or_fold_mate_leakage(self):
        i, j = np.flatnonzero(self.ids == 0)[:2]
        a, r = self.a.copy(), self.r.copy()
        r[j] = 100 - r[j]
        a[j] = 3 - a[j]
        changed, _ = tr._freeze(a[:, 0], r[:, 0], self.ids)
        for key, locks in self.locks.items():
            for name in ("single", "dual", "q"):
                first = tr._prediction_pair(self.a[:, 1], self.r[:, 1], locks, name)
                second = tr._prediction_pair(a[:, 1], r[:, 1], changed[key], name)
                np.testing.assert_array_equal(first[:, i], second[:, i])
                act, reward = a[i:i+1, 1].copy(), r[i:i+1, 1].copy()
                act[:, 32:] = 3 - act[:, 32:]
                reward[:, 32:] = 100 - reward[:, 32:]
                third = tr._prediction_pair(act, reward, [locks[i]], name)
                np.testing.assert_array_equal(first[:, i, :33], third[:, 0, :33])

    def test_peer_scale_excludes_own_duplicates(self):
        loss = np.array([[0., 1e28, 1e29], [5., 0., 3.], [4., 2., 0.]])
        weights = np.array([[1., 1., 1.], [3., 0., 0.], [1., 0., 2.]])
        picked = tr._peer_scales(loss, weights)
        np.testing.assert_array_equal(picked[:, 0], [1, 0, 2])
        loss[0] = [1e29, 0., 1e28]
        np.testing.assert_array_equal(tr._peer_scales(loss, weights)[:, 0], picked[:, 0])
        self.assertEqual(tr._TEMPS[0], 1.)
        self.assertLess(tr._TEMPS[1], tr._TEMPS[2])

    def test_early_temperature_cannot_use_later_scores(self):
        rng = np.random.default_rng(2132)
        raw = rng.normal(size=(8, 72))
        y = raw > 0
        x = tr._temperature_costs(raw, y)
        raw[:, 24:] *= -1000
        z = tr._temperature_costs(raw, y)
        np.testing.assert_array_equal(x[0], z[0])
        self.assertTrue(np.isfinite(z[1]).all())
        self.assertGreater(z[1][0, 0, 0], x[1][0, 0, 0])
        np.testing.assert_allclose(z[1][:, 0, 0], np.logaddexp(
            0, (1.-2*y[:, 24:])*raw[:, 24:]).sum(axis=1))

    def test_optimistic_isotonic_bound_against_all_partitions(self):
        from itertools import product
        from math import log

        z = np.array([-2., -1., -1., 2.])
        for answers in product((0, 1), repeat=4):
            target = np.array(answers)
            fit = tr._pav_bound(z, target)
            feasible = []
            for first, last in product((0, 1), repeat=2):
                parts = np.split(target, [j for j, keep in [(1, first), (3, last)] if keep])
                p = [x.mean() for x in parts]
                if p != sorted(p):
                    continue
                log_loss = sum(-log(q if y else 1-q) for x, q in zip(parts, p) for y in x)
                sq = sum(((x-q)**2).sum() for x, q in zip(parts, p))
                feasible.append((log_loss/4, sq/4))
            for k, label in enumerate(("log_loss", "brier")):
                self.assertAlmostEqual(fit[label], min(v[k] for v in feasible))
        self.assertEqual(tr._pav_bound(z, np.array([0, 0, 1, 1]))["brier"], .125)

    def test_person_auc_ties_and_pairs_without_both_choices(self):
        y = np.array([[True, False, True, False], [True]*4])
        scores = np.array([np.zeros((2, 4)), y.astype(float)])
        w = np.array([[1., 1.], [1., 1.], [0., 2.]])
        auc = tr._within_rank(y, scores, False, w)
        self.assertEqual((auc["single"], auc["q"], auc["people"], auc["pairs"]), (.5, 1., 1, 4))
        self.assertEqual(auc["draws"], 1)
        self.assertEqual(tr._within_rank(y, scores, True, w), dict(people=0, pairs=0))
        y[0] = [True, True, False, True]
        self.assertEqual(tr._within_rank(y, scores, True, w)["pairs"], 1)

    def test_personal_readout_reproduces_uncalibrated_risk(self):
        report = tr.study(self.a, self.r, readout=True)
        observed = report.pop("calibration")
        online = report.pop("online")
        self.assertEqual(report, self.report)
        for name in ("single", "q"):
            for key in ("log_loss", "brier"):
                self.assertAlmostEqual(online["models"][name][key],
                                       observed["models"][name]["raw"][key])
        for name in ("posterior", "anchored", "switch", "anchored_static"):
            self.assertAlmostEqual(online["models"][name]["vs_q"]["mean"],
                                   report["online_gains"]["q_minus_"+name])
        for name in ("single", "q"):
            raw = observed["models"][name]["raw"]
            for metric, value in raw.items():
                self.assertAlmostEqual(value, report["with_inertia"]["models"][
                    "personal_"+name][metric])
                self.assertLessEqual(observed["test_label_lower_bounds"][name][
                    "pooled"][metric], value+1e-13)
        self.assertEqual(observed["refits"], 1999)
        json.dumps(observed, allow_nan=False)

    def test_unchanged_logits_on_every_scale(self):
        y = np.tile([0, 1], (5, 36)).astype(bool)
        z = np.zeros((2, 5, 72))
        value = tr._calibration(y, z, np.arange(5), draws=13)
        self.assertEqual(value, tr._calibration(y, z, np.arange(5), draws=13))
        for item in value["single_minus_q"].values():
            self.assertEqual(item["ties"], 5)
            self.assertEqual(item["interval"], [0., 0.])
        self.assertEqual(value["models"]["single"]["inverse_temperature_min_median_max"][
            "peers"], [1., 1., 1.])

    def test_training_tie_can_invert_gain(self):
        a = np.tile([1, 1, 2, 2], (5, 2, 18))
        r = np.full_like(a, 99)
        r[0, 0] = 50
        for constant in (False, True):
            if constant:
                a[0, 1] = 1
            result = tr.study(a, r)
            for key in ("intercept_only", "with_inertia"):
                primary = result[key]["paired"]["single_minus_personal_single"]["log_loss"]
                self.assertGreater(primary["mean"] * (1 if constant else -1), .02)
                check = result[key]["prefer_shared_on_tie"]["single"]
                self.assertEqual((check["tied_people"], check["changed_people"]), (1, 1))
                self.assertEqual(check["gain"]["log_loss"]["mean"], 0.)
                self.assertEqual(check["gain"]["brier"]["mean"], 0.)

    def test_sequential_scores_are_exact_path_probabilities(self):
        import itertools

        rng = np.random.default_rng(13)
        loss = -np.log(rng.uniform(.025, .975, (2, 3, 7)))
        for flip in (0., 1/24, .5):
            scores, weight = tr._track(loss, flip)
            for i in range(3):
                for t in range(1, 8):
                    prob = 0.
                    for path in itertools.product((0, 1), repeat=t):
                        p = .5*np.exp(-loss[path[0], i, 0])
                        for j in range(1, t):
                            p *= (1-flip if path[j-1] == path[j] else flip)
                            p *= np.exp(-loss[path[j], i, j])
                        prob += p
                    self.assertAlmostEqual(np.exp(-scores[i, :t].sum()), prob, places=12)
            np.testing.assert_allclose(weight[:, 0], .5)
        for bad in (-1e-4, .50001, np.nan):
            with self.assertRaises(ValueError):
                tr._track(loss, bad)

    def test_forecast_weight_precedes_current_action(self):
        rng = np.random.default_rng(14)
        p = rng.uniform(.01, .99, (2, 3, 9))
        original, weight = tr._track(-np.log(p), 1/24)
        changed = p.copy()
        changed[:, :, 4:] = 1.-p[:, :, 4:]
        revised, after = tr._track(-np.log(changed), 1/24)
        np.testing.assert_array_equal(weight[:, :5], after[:, :5])
        np.testing.assert_array_equal(original[:, :4], revised[:, :4])
        np.testing.assert_allclose(np.exp(-original[:, 4])+np.exp(-revised[:, 4]), 1.)
        self.assertGreater(float(np.max(abs(weight[:, 5]-after[:, 5]))), 1.e-3)

    def test_cumulative_protection_and_probability_mixing(self):
        rng = np.random.default_rng(15)
        loss = -np.log(rng.uniform(.0001, .999, (2, 7, 52)))
        curves, _ = tr._online_scores(loss)
        single, q = loss.cumsum(axis=2)
        for label, base, mass in (("posterior", single, .5),
                                  ("anchored_static", single, .75),
                                  ("anchored", curves["switch"].cumsum(axis=1), .5)):
            cumulative = curves[label].cumsum(axis=1)
            expected = -np.logaddexp(np.log(1-mass)-base, np.log(mass)-q)
            np.testing.assert_allclose(cumulative, expected, atol=1.e-12)
            self.assertLessEqual(np.max(cumulative-q), -np.log(mass)+1.e-12)
        # Whole-sequence protection preserves who beats Q, including unfavorable cases.
        before = curves["switch"].sum(axis=1) < q[:, -1]
        after = curves["anchored"].sum(axis=1) < q[:, -1]
        np.testing.assert_array_equal(before, after)
        self.assertGreater(np.max(abs(curves["fixed_75"]-curves["anchored_static"])), .01)

    def test_symmetry_of_score_reversal_has_a_limited_scope(self):
        rng = np.random.default_rng(16)
        data = -np.log(rng.uniform(.02, .98, (2, 9, 12)))
        natural = tr._track(data, 1/24)[0].sum(axis=1)
        reverse = tr._track(data[:, :, ::-1], 1/24)[0].sum(axis=1)
        permuted = tr._track(data[:, :, np.roll(np.arange(12), 2)], 1/24)[0].sum(axis=1)
        np.testing.assert_allclose(natural, reverse, atol=1.e-12)
        self.assertGreater(float(np.max(abs(permuted-natural))), .001)
        self.assertTrue(np.isfinite(tr._track(data*1.e6, 1/24)[0]).all())

    def test_hindsight_weight_has_endpoints_mixtures_and_ties(self):
        first = np.array([[.8, .8], [.2, .2], [.8, .2], [.7, .3]])
        second = np.array([[.2, .2], [.8, .8], [.2, .8], [.7, .3]])
        x = -np.log(np.stack((first, second)))
        curve, weight = tr._hindsight(x)
        np.testing.assert_allclose(weight, [0., 1., .5, .5], atol=1.e-12)
        np.testing.assert_allclose(np.exp(-curve[2]), .5)
        # It is a lower bound only among *fixed* per-trial mixtures.
        for w in np.linspace(0., 1., 101):
            loss = -np.log(first*(1-w)+second*w)
            self.assertTrue((loss.sum(axis=1) >= curve.sum(axis=1)-1.e-12).all())

    def test_reduced_two_model_refit_matches_the_full_protocol(self):
        copies = np.arange(len(self.a))
        i, j = np.flatnonzero(self.ids == 0)[:2]
        copies[i] = j
        a, r = self.a[copies], self.r[copies]
        ids = self.ids[copies]
        self.assertTrue(np.array_equal(ids, self.ids))
        locks = tr._freeze(a[:, 0], r[:, 0], ids)[0]["with_inertia"]
        logits = np.stack([tr._prediction_pair(a[:, 1], r[:, 1], locks, key)[1]
                           for key in ("single", "q")])
        train, test = (np.stack(list(b._features(a[:, k], r[:, k])), axis=1)
                       for k in (0, 1))
        reduced, grid = tr._refit_logits(train, test, (a[:, 0] == 2).astype(float), ids)
        np.testing.assert_allclose(reduced, logits, atol=1.e-10)
        np.testing.assert_allclose(reduced[:, i], reduced[:, j])
        _, other = tr._refit_logits(train, test*7., (a[:, 0] == 2).astype(float), ids)
        np.testing.assert_array_equal(grid, other)

    def test_paired_refit_reuses_counts_and_matches_fixed_intervals(self):
        weights = tr._counts(self.ids, 5, 924039)
        for group in np.unique(self.ids):
            mask = self.ids == group
            np.testing.assert_array_equal(weights[:, mask].sum(axis=1), mask.sum())
        logits = np.stack([tr._prediction_pair(self.a[:, 1], self.r[:, 1],
                           self.locks["with_inertia"], name)[1] for name in ("single", "q")])
        online = tr._online(self.a[:, 1] == 2, logits, self.ids, draws=5, shuffles=9)
        bootstrap = tr._online_refit(self.a, self.r, 5)
        self.assertEqual(bootstrap, tr._online_refit(self.a, self.r, 5))
        self.assertLess(online["order"]["max_total_reversal_error"], 1.e-10)
        for counts in bootstrap["fold_counts"].values():
            self.assertEqual(sum(counts), 5*tr.FOLDS)
        for name in ("switch", "anchored", "anchored_static", "posterior"):
            result = bootstrap["comparisons"]["q_minus_"+name]
            fixed = online["models"][name]["vs_q"]
            np.testing.assert_allclose(result["fixed"], fixed["interval"], atol=1.e-10)
            self.assertAlmostEqual(result["mean"], fixed["mean"])
        json.dumps([online, bootstrap], allow_nan=False)

    def test_online_bootstrap_requires_both_switches(self):
        with patch.object(b, "load_public", return_value=(self.a, self.r)), \
                patch.object(b, "_checks", side_effect=lambda *args: {}), \
                patch.object(b, "_refit_intervals", return_value={}), \
                patch.object(tr, "_online_refit", return_value={"draws": 5}) as fit:
            b.public_study(None, 5)
            b.public_study(None, checks=True)
            fit.assert_not_called()
            report = b.public_study(None, 5, checks=True)
            fit.assert_called_once_with(self.a, self.r, 5)
            self.assertEqual(report["checks"]["online_bootstrap"], {"draws": 5})
