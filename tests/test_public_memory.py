"""Small invented records exercise the public-data analyses without a download."""
from dataclasses import replace
from itertools import product
from math import isfinite
from random import Random
from unittest import TestCase, skipIf

from dmpm import reactivation as a

try:
    import numpy as np
    import scipy
except ModuleNotFoundError:
    np = None
else:
    from dmpm import revaluation as v, versions as u


class PeripheralTests(TestCase):
    def test_dprime_is_corrected_and_symmetric(self):
        self.assertEqual(a.discriminability(3, 6, 3, 6), 0)
        good = a.discriminability(6, 6, 0, 6)
        self.assertTrue(isfinite(good))
        self.assertAlmostEqual(good, -a.discriminability(0, 6, 6, 6))
        with self.assertRaises(ValueError):
            a.discriminability(1, 0, 2, 2)

    def test_hit_and_false_alarm_are_different_estimands(self):
        rows = []
        for i, (group, hits, false) in enumerate((("RI", 4, 0), ("RI", 1, 2),
                                                  ("RC", 2, 1), ("RC", 1, 3))):
            for j in range(8):
                old = int(j < 4)
                yes = int(j % 4 < (hits if old else false))
                rows.append(dict(Phase="Testing", ID=str(i), Group=group, Trial=str(j),
                                 Response=str(yes), Accuracy=str(int(yes == old)),
                                 Condition=str(old), RT="600"))
        result = a.summarize(rows, objects=True)
        individual = result.audit["components_mean_corrected_dprime"]
        aggregate = result.audit["components_z_of_mean_raw_rates"]
        self.assertAlmostEqual(individual["total"], sum(result.vectors()[0])/2 -
                               sum(result.vectors()[1])/2)
        self.assertGreater(individual["false_alarm"], 0)
        self.assertNotAlmostEqual(individual["total"], aggregate["total"])
        self.assertIsNone(a.rate_components({"RI": [.5, .5], "RC": [.5, 1.]}))
        self.assertIsNone(a.rate_components({"RI": [.4, .3]}))

    def test_pooled_rates_count_trials_instead_of_people(self):
        rows = []
        for i, (arm, n, hits) in enumerate((("RI", 4, 3), ("RI", 8, 2), ("RC", 4, 2))):
            for j in range(2*n):
                old, yes = int(j < n), int(j % n < (hits if j < n else n//2))
                rows.append(dict(Phase="Testing", ID=str(i), Group=arm, Trial=str(j),
                                 Response=str(yes), Accuracy=str(int(yes == old)),
                                 Condition=str(old), RT="600"))
        scores = a.summarize(rows, objects=True).audit
        self.assertEqual(scores["components_z_of_mean_raw_rates"]["total"], 0.)
        trial = scores["components_z_of_pooled_raw_rates"]
        self.assertEqual(trial["false_alarm"], 0.)
        self.assertAlmostEqual(trial["total"], a.NORMAL.inv_cdf(5/12))

    def test_one_exchange_bounds_match_enumeration(self):
        for x, y in (([3, 5, 6], [0, 1]), ([1, 2], [7, 3, 2]), ([0], [0])):
            swapped = [((sum(x)-u+v)/len(x) - (sum(y)-v+u)/len(y))
                       for u in x for v in y]
            result = a.label_stress((x, y))
            for observed, expected in zip(result["one_pair"], (min(swapped), max(swapped))):
                self.assertAlmostEqual(observed, expected)
        for count in range(1, 10):
            val = a.label_stress(([1]*count, [0]*count))
            self.assertEqual(val["min_pairs_to_erase_direction"], (count+1)//2)
        self.assertEqual(a.label_stress(([1], [1]))["min_pairs_to_erase_direction"], 0)
        with self.assertRaises(ValueError):
            a.label_stress(([], [1]))

    def test_different_rt_rules_and_ambiguous_trials(self):
        rows = [dict(Phase="Testing", ID="one", Group="RI", Trial=str(j),
                     Response=str(y), Condition=str(x), Accuracy=str(int(x == y)), RT=str(t))
                for j, (y, x, t) in enumerate([(1,1,250),(0,0,2500),(0,1,210),(0,1,199)])]
        self.assertEqual(a.summarize(rows, objects=True).audit["retained"], 2)
        self.assertEqual(a.summarize(rows, objects=True, low_ms=200).audit["retained"], 3)
        self.assertEqual(a.summarize(rows, objects=True, trim=False).audit["retained"], 4)
        sample = a.summarize(rows + rows[:1], objects=True)
        self.assertEqual(sample.audit["extra_keys"], 1)
        self.assertEqual(sample.vectors(clean=True), ([], []))
        for bad in (dict(Accuracy="0"), dict(RT="NaN"), dict(Group="RC"), dict(Response="?")):
            with self.assertRaises(ValueError):
                a.summarize(rows + [{**rows[0], **bad}], objects=True)

    def test_same_label_draws_reverse_exactly(self):
        x, b = a._draw(([1,2,4],[0,1]), 67, Random(7))
        self.assertAlmostEqual(x, 7 / 3 - .5)
        lower, upper = a._report(x, b)["interval"]
        self.assertEqual(a._report(-x, [-v for v in b])["interval"], [-upper,-lower])

    def test_unscorable_subject_still_audited(self):
        r = dict(Phase="Testing", ID="z", Group="RI", Trial="1", Accuracy="1",
                 Condition="1", Response="1", RT="300")
        sample = a.summarize([r], objects=True)
        self.assertEqual(sample.audit["people"], 1)
        self.assertEqual(sample.audit["scorable"], 0)

    def test_faces_separate_from_objects(self):
        base = dict(Phase="Testing", ID="p", Group="RC", Trial="1", Stim="a", Recall="1")
        c = a.summarize([base, dict(base, Stim="b", Recall="0"),
                         dict(base, Phase="Learning")], objects=False)
        self.assertEqual(c.vectors(), ([], [.5]))
        self.assertEqual(c.audit["extra_keys"], 0)
        with self.assertRaises(ValueError):
            c.vectors({})


def synthetic_choice(experiment=4):
    return v.Person(experiment, np.array([.1,.3,.5,.8]), np.array([.1,.1,.8,.8]),
                    np.array([.8,.2,.8,.2]), np.eye(4, dtype=bool)[[1,0,3,2]],
                    np.array([[2,0],[2,0],[0,2]]), np.array([[0,1,0],[0,1,1],[2,3,1]]),
                    2 / 3, True, 0, 0)


@skipIf(np is None, "requires numpy and scipy")
class ChoiceTests(TestCase):
    def test_gate_and_matched_controls(self):
        p = synthetic_choice()
        self.assertTrue(np.all(v.write_feature(p, "append") == 0))
        self.assertTrue(np.all(v.write_feature(p, "direct")[[1,3]] == 0))
        # The weak pair never clears the .2 onset in these three trials.
        self.assertTrue(np.all(v.write_feature(p)[[1,3]] == 0))
        strong = replace(p, pairing=np.full(4, .8))
        self.assertTrue(np.any(v.write_feature(strong)[[1,3]] != 0))
        self.assertTrue(np.all(v.write_feature(p, "monotone") >= 0))
        self.assertFalse(np.allclose(v.write_feature(p), v.write_feature(p, reverse=True)))
        m = v._matrix(np.ones(4), p, "misbound")
        self.assertTrue(np.all(m[p.related] == 0))
        self.assertTrue(np.all((m > 0).sum(axis=0) == 1))

    def test_no_access_to_probes(self):
        p = synthetic_choice()
        reference = v.item_features(p)
        changed = v.item_features(replace(p, probe=p.probe[:0]))
        for k, a0 in reference.items():
            np.testing.assert_array_equal(a0, changed[k])
            if k not in ("conditioning", "history"):
                np.testing.assert_array_equal(a0[:, :-1], reference["history"])

    def test_likelihood_compression(self):
        p = synthetic_choice()
        f = v.item_features(p)["history"]
        block = v._block(p, f)
        self.assertEqual(len(block[0]), 2)
        b = np.linspace(-1, 1, f.shape[1]+1)
        loss = []
        for i, j, y in p.probe:
            logit = b[0] + b[1:] @ (f[i] - f[j])
            loss.append(np.logaddexp(0,logit) - y * logit)
        self.assertAlmostEqual(v._loss(block, b), np.mean(loss))
        self.assertAlmostEqual(v._loss(v._block(p, f, True), b), loss[0])

    def test_phase_order_and_missing(self):
        x = np.zeros((3, 12))
        x[:, 0] = [1,2,3]
        x[:, 11] = [1, np.nan, 2]
        self.assertEqual(v._valid(x).shape[0], 2)
        with self.assertRaises(ValueError):
            v._valid(x[::-1])
        x[1, 11] = 5
        with self.assertRaises(ValueError):
            v._valid(x)

    def test_fixed_logit_shift_identity_and_opposite_residuals(self):
        # Refit opposes the added column. Net shift is +2 from a neutral logit.
        b, c = np.array([0.]), np.array([-1., 3.])
        block = (np.ones((1, 2)), np.array([.6]), np.array([1.]))
        stats = v.shift_diagnostic([block], b, c)
        self.assertAlmostEqual(stats["added_alignment"], .3)
        self.assertAlmostEqual(stats["refit_alignment"], -.1)
        self.assertAlmostEqual(stats["gain"], v._loss((block[0][:, :-1], *block[1:]), b)
                               - v._loss(block, c))
        self.assertLess(stats["gain"], 0)
        self.assertGreater(stats["quarter_gain"], 0)
        self.assertEqual(stats["positive_slope_but_worse"], 1)
        flipped = v.shift_diagnostic([(block[0], 1-block[1], block[2])], b, c)
        self.assertEqual(flipped["nonpositive_slope"], 1)
        for key in ("gain", "quarter_gain", "half_gain"):
            self.assertLess(flipped[key], 0)
        neutral = v.shift_diagnostic([block], b, np.array([0., 0.]))
        self.assertEqual(neutral["gain"], 0.)
        self.assertEqual(neutral["kl_cost"], 0.)

    def test_transfer_shift_equals_observed_loss_difference(self):
        for first in (True, False):
            report = v.transfer([synthetic_choice(e) for e in range(1, 6)],
                                n=9, first_only=first)
            for item in report.values():
                stats = item["logit_shift"]
                self.assertAlmostEqual(stats["gain"], item["gain"], places=12)
                self.assertAlmostEqual(stats["alignment"], stats["added_alignment"] +
                                       stats["refit_alignment"], places=12)
                self.assertGreaterEqual(stats["kl_cost"], -1e-14)

    def test_post_is_transfer_only(self):
        source = [synthetic_choice(e) for e in range(1, 5)]
        post = replace(synthetic_choice(5), included=False)
        self.assertFalse(v.eligible(post))
        with self.assertRaises(ValueError):
            v.eligible(replace(post, included=None))
        fit = v.transfer(source + [post], n=5)
        baseline = v.transfer(source, n=5)
        self.assertEqual(fit[5]["train"], 3)
        self.assertEqual(fit[4]["gate_coefficient"], fit[5]["gate_coefficient"])
        for k, rows in baseline.items():
            self.assertEqual(rows, fit[k])

    def test_unoffered_partition_is_about_inputs(self):
        p = synthetic_choice()
        counts = v.unoffered([p])
        self.assertEqual(counts["linked"]["same"], 2)
        self.assertEqual(sum(counts["untouched"].values()), 0)
        q = replace(p, choices=np.array([[0,1],[1,0]]))
        self.assertEqual(v.unoffered([q])["untouched"]["same"], 2)

    def test_transfer_excludes_other_test_and_preserves_study(self):
        p = [synthetic_choice(e) for e in range(1, 5) for _ in range(2)]
        stats = v.transfer(p, n=10, refits=3)
        self.assertEqual([s["train"] for s in stats.values()], [4,4,4,6])
        changed = [replace(row, probe=np.array([[0,1,1]])) if row.experiment == 4
                   else row for row in p]
        new = v.transfer(changed, n=10, refits=3)
        for i in (1,2,3):
            self.assertEqual(stats[i], new[i])
        self.assertEqual(stats[4]["gate_coefficient"], new[4]["gate_coefficient"])
        self.assertNotEqual(stats[4]["loss"], new[4]["loss"])
        with self.assertRaises(ValueError):
            v.transfer(p[:4], n=3)


def synthetic_versions(n=10):
    return [dict(id=i, dia_name=j, mod=u.MODS[(i+j)%4], en_freq=(3,5)[i%2],
                 diff_rating=1+(2*i+j)%7, corr_O=(i+j)%2, corr_M=(i*j)%2)
            for i,j in product(range(n), repeat=2)]


@skipIf(np is None, "requires numpy and scipy")
class VersionsTests(TestCase):
    def test_source_calibration_and_order_are_separate_from_recognition(self):
        a, b, c = u.source_demo()["cases"]
        self.assertAlmostEqual(a["joint_lower"], .0777613884)
        self.assertAlmostEqual(b["joint_lower"], .0579999208)
        self.assertEqual(c["joint_lower"], 0.)
        self.assertEqual([x["first_positive_count"] for x in (a, b, c)], [591, 618, 695])
        counts = ((318, 105, 118, 44), (316, 105, 104, 54))
        for case in (a, b):
            k = case["first_positive_count"]
            for j in (k-1, k):
                check = u.source_bound(2400, 1476, j, counts[::-1], 400,
                                       equal_order=case["equal_order"])
                self.assertEqual(check["joint_lower"] > 0, j == k)

    def test_source_bounds_do_not_manufacture_a_positive_claim(self):
        anchors = ((0, 0, 0, 0),)*2
        none = u.source_bound(100, 0, 0, anchors, 100, equal_order=False)
        self.assertEqual(none["joint_lower"], 0.)
        self.assertIsNone(none["first_positive_count"])
        impossible = u.source_bound(100, 100, 100, anchors, 100, equal_order=True)
        self.assertFalse(impossible["compatible"])
        self.assertIsNone(impossible["joint_lower"])
        saturated = u.source_bound(100, 100, 100, ((100,)*4,)*2, 100,
                                   equal_order=False)
        self.assertTrue(saturated["compatible"])
        self.assertEqual(saturated["joint_lower"], 0.)
        self.assertIsNone(saturated["first_positive_count"])
        for n, both, correct, rows, margin in [(1, 2, 1, anchors, 0),
                                                (10, 1, 2, anchors, 0),
                                                (10, 1, True, anchors, 0),
                                                (10, 2, 1, anchors[:1], 0),
                                                (10, 2, 1, ((0, 0, 0, 101),)*2, .1),
                                                (10, 2, 1, anchors, float("nan"))]:
            with self.assertRaises(ValueError):
                u.source_bound(n, both, correct, rows, 100, equal_order=False, drift=margin)

    def test_checked_targets(self):
        self.assertEqual(u._score(dict(conf_O=4, weighted_O=1, corr_O=1), "O"), 1)
        self.assertEqual(u._score(dict(conf_M=3, weighted_M=0, corr_M=0), "M"), 0)
        self.assertIsNone(u._score(dict(conf_M=None), "M"))
        for c in [0,2,7]:
            with self.assertRaises(ValueError):
                u._score(dict(conf_O=c, weighted_O=1, corr_O=1), "O")

    def test_crossed_split(self):
        r = synthetic_versions()
        masks = []
        for train, test in u.partitions(r):
            masks.append(test)
            for key in ("dia_name", "id"):
                vals = np.array([row[key] for row in r])
                self.assertFalse(set(vals[train]) & set(vals[test]))
        np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(len(r)))
        with self.assertRaises(ValueError):
            list(u.partitions(r, folds=11))

    def test_forecast_uses_no_recognition_response_as_feature(self):
        r = synthetic_versions()
        x = u._features(r)
        x2 = u._features([{**row, "corr_O":0, "corr_M":1} for row in r])
        for key in x:
            np.testing.assert_array_equal(x[key], x2[key])
        r[0]["diff_rating"] = None
        with self.assertRaises(ValueError):
            u._features(r)

    def test_joint_scores_and_uncertainty(self):
        r = synthetic_versions(8)
        z = u.predict_joint(r, folds=2, draws=11)
        for unit in ("person", "dialogue"):
            s = z[unit]
            self.assertEqual(s["n"], 8)
            self.assertAlmostEqual(s["gain"], s["loss"]["rating"] - s["loss"]["write_proxy"])
            self.assertEqual(s["conditional_interval"],
                             s["comparisons"]["rating"]["conditional_interval"])
        r[0]["corr_M"] = 2
        with self.assertRaises(ValueError):
            u.predict_joint(r, folds=2, draws=11)

    def test_repeated_measures(self):
        r = []
        rng = Random(25)
        for i,j,k in product(range(9), range(3), range(2)):
            w = rng.randrange(4)
            r.append(dict(id=i, type=("Original","Surface","Gist")[j], en_freq=(3,5)[k],
                          mod=("Unchanging_repeated","SL","GL")[j], conf_O=w+3,
                          weighted_O=w, corr_O=int(w>0)))
        out = u.old_version(r)
        self.assertLessEqual(out["gg_df"][0], 2)
        self.assertGreaterEqual(out["gg_df"][0], 1)
        self.assertAlmostEqual(out["gg_df"][0]*8, out["gg_df"][1])
        with self.assertRaises(ValueError):
            u.old_version(r[1:])
