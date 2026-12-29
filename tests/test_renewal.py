import unittest
from unittest.mock import patch
from itertools import combinations, permutations, product

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import renewal as r


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class Renewal(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(330)
        self.grid = (self.rng.uniform(.15, .85, (8, 150, 7)),
                     self.rng.integers(2, size=(8, 150)),
                     self.rng.integers(5, size=(8, 150)))
        self.target = tuple(x[:3].copy() for x in self.grid)

    def test_information_set_during_and_after_pause(self):
        other = tuple(x.copy() for x in self.target)
        other[0][:, 25:50, 1:] = .999
        with patch.object(r.g, "STEPS", 2):
            a, b = [r.build(self.grid, data) for data in (self.target, other)]
        # 10 = read probe, pause. 101 = same followed by recovery.
        for node in (2, 4, 5, 11, 23):
            np.testing.assert_array_equal(a.info[:, node], b.info[:, node])
            np.testing.assert_allclose(a.gain[:, node], b.gain[:, node], atol=1.e-14)
        self.assertFalse(np.allclose(a.info[:, 3], b.info[:, 3]))

    def test_decision_precedes_entire_block(self):
        changed = tuple(x.copy() for x in self.target)
        changed[0][:, 75:] = .98
        changed[1][:, 75:] = 1-changed[1][:, 75:]
        changed[2][:, 75:] = 0
        with patch.object(r.g, "STEPS", 2):
            a, b = [r.build(self.grid, data) for data in (self.target, changed)]
        np.testing.assert_array_equal(a.info[:, :8], b.info[:, :8])
        np.testing.assert_allclose(a.gain[:, :4], b.gain[:, :4])
        self.assertFalse(np.allclose(a.gain[:, 4:8], b.gain[:, 4:8]))

    def test_outcome_not_in_its_own_inputs(self):
        other = tuple(x.copy() for x in self.target)
        other[1][:, 50:] = 1-other[1][:, 50:]
        for node in (2, 3):
            np.testing.assert_array_equal(r.observed(self.target, node)[:, 0],
                                          r.observed(other, node)[:, 0])

    def test_full_path_reconstructs_published_guard(self):
        with patch.object(r.g, "STEPS", 3):
            tree = r.build(self.grid, self.target)
            locked = r.g.paid_path(self.grid, self.target)[:, :, 0]
        np.testing.assert_allclose(r.schedules(tree.gain)[:, -1], locked.mean(1), atol=1.e-14)
        np.testing.assert_allclose(tree.gain[:, [0, 1, 3, 7, 15, 31]],
                                   locked.reshape(3, 6, 25).mean(2), atol=1.e-14)

    def test_every_schedule_cost_when_prediction_identical(self):
        t = (np.full_like(self.target[0], .55), *self.target[1:])
        with patch.object(r.g, "STEPS", 2):
            menu = r.schedules(r.build(self.grid, t).gain)
        for k, z in enumerate(product([0, 1], repeat=5)):
            trace = (1,)+z
            restart = sum(a < b for a, b in zip(trace, z))
            self.assertEqual(r.payoff(k), (sum(trace), restart))
            expect = -((r.READ+r.CHECK)*sum(trace)+r.RESUME*restart)/6
            np.testing.assert_allclose(menu[:, k], expect, atol=1.e-14)

    def test_mask_to_plan_and_number_of_checks(self):
        rule = np.zeros((32, 32), bool)
        for i in range(32):
            for step in range(1, 6):
                rule[i, 2**(step-1):2**step] = bool(i & 2**(5-step))
        paths, cost = r.follow(rule)
        np.testing.assert_array_equal(paths, np.arange(32))
        np.testing.assert_allclose(cost, 5*r.CHECK/6)
        stops, charge = r.follow(rule, permanent=True)
        for k, s in enumerate(stops):
            text = format(k+32, "b")
            kept = len(text.split("0")[0])
            self.assertEqual(r.payoff(s), (kept, 0))
            self.assertAlmostEqual(charge[k], min(5, kept)*r.CHECK/6)

    def test_asymmetric_action_depends_on_previous_status(self):
        x = np.array([[[[1., 1.], [1., 1.], [0., 1.]],
                       [[1., 0.], [1., 1.], [1., 2.]]]])
        out = r.decide(x, np.array([1, 2]))
        np.testing.assert_array_equal(out, [[[False, True, False], [True, False, False]]])

    def test_no_returns_leave_recovery_error_undefined(self):
        tree = r.Tree(None, np.full((4, 32), .01), np.zeros(4))
        rule = np.ones((4, 32), bool)
        info = r.diagnostic(tree, rule, np.zeros((4, 32, 2)), *r.follow(rule),
                            r.schedules(tree.gain))
        self.assertEqual(info["restarts"], 0)
        self.assertIsNone(info["errors"]["resume"]["rate"])
        self.assertEqual(info["forced"]["now"], 4)
        self.assertAlmostEqual(info["forced"]["early"], -4*r.CHECK/6)
        self.assertEqual(info["switchable"], 0)

    def test_waiting_and_reopening_have_different_regrets(self):
        gain = np.zeros((2, 32))
        gain[:, 2] = [.06, -.06]
        tree = r.Tree(None, gain, np.zeros(2))
        rule = np.zeros((2, 32), bool)
        rule[1, 2] = True
        out = r.diagnostic(tree, rule, np.zeros((2, 32, 2)), *r.follow(rule),
                           r.schedules(gain))
        self.assertEqual(out["errors"]["resume"]["wrong"], 1)
        self.assertEqual(out["errors"]["wait"]["wrong"], 1)
        self.assertEqual(out["forced"]["helpful_now"], 1)
        self.assertEqual(out["forced"]["missed_now"], 1)
        self.assertEqual(out["forced"]["harmed_now"], 1)

    def test_crossfit_holds_every_person_out(self):
        dev = []
        def toy(train, target):
            a, b = train[0][:, 0, 0], target[0][:, 0, 0]
            self.assertEqual((len(a), len(b)), (6, 2))
            self.assertFalse(set(a) & set(b))
            dev.extend(b)
            return r.Tree(np.zeros((2, 32, 3)), np.zeros((2, 32)), b)
        with patch.object(r, "build", side_effect=toy):
            out = r.heldout(self.grid)
        np.testing.assert_array_equal(out.public, self.grid[0][:, 0, 0])
        self.assertEqual(len(dev), 8)

    def test_future_test_features_do_not_train_current_policy(self):
        data = r.Tree(self.rng.normal(size=(8, 32, 4)), self.rng.normal(size=(8, 32)), None)
        z = data.info.copy()
        z[:, 4:] *= 7
        result = r.learn(data, np.vstack([data.info, z]))
        np.testing.assert_allclose(result[:8, :4], result[8:, :4])
        self.assertTrue(np.isfinite(result).all() and (result >= 0).all())

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            r.observed(self.grid, 32)
        with self.assertRaises(ValueError):
            r.schedules(np.full((1, 32), np.nan))
        with self.assertRaises(ValueError):
            r.heldout(self.target)
        with self.assertRaises(ValueError):
            r.value_net(np.ones((6, 3)), np.zeros((6, 2)), np.ones((3, 3)))

    def test_coordinates_precede_current_state_and_reward(self):
        rows = self.rng.choice([-1., 1.], (150, 3))
        other = rows.copy()
        other[49:] *= -1
        first, second = [r.coordinate_features(z) for z in (rows, other)]
        for name in r.BASES:
            x = first["dual_"+name]
            self.assertEqual(x.shape, first[name].shape)
            np.testing.assert_array_equal(x[:, :7], first[name][:, :7])
            np.testing.assert_array_equal(x[:50], second["dual_"+name][:50])
        with self.assertRaises(ValueError):
            r.coordinate_features(rows[:-1])

    def test_origins_recover_the_identical_action_grid(self):
        h, z = self.rng.choice([-1., 1.], (2, 150, 3))
        data = [(h, z, r.coordinate_features(h), r.coordinate_features(z))]
        for name in ("linked", "state_window"):
            prior = np.zeros(data[0][2][name].shape[1])
            previous, _ = r.g.widened([(h, z)], prior, name)
            current = r.action_grid(data, prior, name)
            for a, b in zip(previous, current):
                np.testing.assert_allclose(a, b, atol=1.e-13)

    def test_equal_spend_and_terminal_recovery(self):
        for j, plan in enumerate(r.GAPS):
            self.assertEqual(r.payoff(plan), (5, 1))
            self.assertEqual(format(32+plan, "b").index("0"), j+1)
        mask = np.zeros((1, 4, 2), bool)
        with self.assertRaises(ValueError):
            r.gap_paths(mask)
        mask[0, -1, 1] = True
        plans, fees = r.gap_paths(mask)
        np.testing.assert_array_equal(plans[0], [31, 29])
        np.testing.assert_allclose(fees[0], np.array([4, 3])*r.CHECK/6)
        mask[:, 0, :] = True
        plans, fees = r.gap_paths(mask)
        np.testing.assert_array_equal(plans[0], [15, 15])
        np.testing.assert_allclose(fees, r.CHECK/6)

    def test_one_gap_labels_and_fees_never_use_future_test_payoffs(self):
        x = self.rng.normal(size=(8, 32, 3))
        dev = r.Tree(x, self.rng.normal(size=(8, 32)), np.ones(8))
        test = r.Tree(x, np.zeros((8, 32)), np.ones(8))
        scores, notes = r.one_gap(dev, test)
        self.assertEqual(sum(notes["mandatory"]["counts"]), 8)
        self.assertEqual(notes["mandatory"]["counts"][-1], 0)
        self.assertEqual(notes["mandatory"]["harmed"], 0)
        for key in ("mandatory", "optional"):
            self.assertAlmostEqual(scores[key].mean()-1., notes[key]["check"])
        self.assertAlmostEqual(scores["uniform"].mean(), 1.)
        self.assertAlmostEqual(scores["fixed"].mean(), 1.)

    def test_restore_cost_once_on_every_return(self):
        p = np.full((1, 150, 7), .7)
        z = (p, np.ones((1, 150)), np.zeros((1, 150), int))
        with patch.object(r.g, "STEPS", 2):
            m = r.schedules(r.build(self.grid, z).gain)
        for plan in r.GAPS:
            expected = -(5*(r.READ+r.CHECK)+r.RESUME)/6
            self.assertAlmostEqual(m[0, plan], expected)
        self.assertAlmostEqual(m[0, 10], -(3*(r.READ+r.CHECK)+2*r.RESUME)/6)

    def test_one_step_vs_always_rejoins_at_next_block(self):
        tree = r.Tree(None, self.rng.normal(size=(8, 32)), None)
        menu = r.schedules(tree.gain)
        delta = r.local_values(tree)
        for node in range(1, 32):
            extra = 5-node.bit_length()
            skip = ((node*2+1) << extra)-33
            buy = ((node*2+2) << extra)-33
            np.testing.assert_allclose(delta[:, node]/6, menu[:, buy]-menu[:, skip],
                                       rtol=0., atol=1.e-14)

    def test_common_history_denominators_and_both_errors(self):
        local = np.zeros((3, 32))
        local[0, :] = -.6
        local[1, :] = .6
        read = np.zeros((3, 32), bool)
        read[0, :] = True
        stats = r.common_errors(local, read)
        for v in stats.values():
            self.assertEqual((v["total"], v["reads"], v["wrong_read"], v["wrong_skip"]),
                             (12, 4, 4, 4))
            self.assertAlmostEqual(v["read_cost"], .1/3)
            self.assertAlmostEqual(v["skip_cost"], .1/3)

    def test_disagreement_means_read_and_does_not_use_test_labels(self):
        x = self.rng.normal(size=(8, 32, 2))
        dev = r.Tree(x, np.zeros((8, 32)), None)
        def mockfit(train, y, z):
            out = np.zeros(z.shape[:-1]+(1, 2))
            out[..., int(len(train) == 8*z.shape[1])] = 1.
            return out
        with patch.object(r, "value_net", side_effect=mockfit):
            rules = r.replan(dev, x)
        self.assertFalse(rules[:, 1:, 0].any())
        self.assertTrue(rules[:, 1:, 1].all())

    def test_freezing_preserves_paid_archive_odds_for_arbitrary_gap(self):
        alt = tuple(x.copy() for x in self.target)
        alt[0][:, 25:125, 1:] = .98
        with patch.object(r.g, "STEPS", 1):
            before, after = [r.build(self.grid, z) for z in (self.target, alt)]
        np.testing.assert_allclose(before.info[:, 16], after.info[:, 16])
        np.testing.assert_allclose(before.gain[:, 16], after.gain[:, 16])

    def test_assignment_preserves_all_visits_and_matches_exhaustive_swaps(self):
        b = self.rng.normal(size=(8, 4))
        r0 = self.rng.integers(2, size=b.shape).astype(bool)
        a = r.assignment(b, r0, 2)
        seq = r0.reshape(4, 2, 4)
        v = [np.mean(b*seq[list(p)].reshape(8, 4)) for p in permutations(range(4))]
        self.assertAlmostEqual(a["random_value"], np.mean(v))
        self.assertAlmostEqual(a["random_sd"], np.std(v))
        self.assertAlmostEqual(a["targeting"], v[0]-np.mean(v))
        self.assertAlmostEqual(a["versus_all"], v[0]-np.mean(b))

    def test_assignment_separates_coverage_from_targeting(self):
        b = np.array([[1., -1.], [-1., 1.]])
        hit, miss = [r.assignment(b, x, 1) for x in (b > 0, b < 0)]
        self.assertEqual([hit["targeting"], miss["targeting"]], [.5, -.5])
        for choice in (True, False):
            flat = r.assignment(b, np.full_like(b, choice, dtype=bool), 1)
            self.assertEqual((flat["random_sd"], flat["targeting"]), (0., 0.))

    def test_assignment_rejects_missing_or_invalid_visits(self):
        b = np.ones((4, 2))
        for bad in (0, 3, 4):
            with self.assertRaises(ValueError):
                r.assignment(b, b > 0, bad)
        with self.assertRaises(ValueError):
            r.assignment(b, b, 2)
        with self.assertRaises(ValueError):
            r.assignment(b*np.nan, b > 0, 2)

    def test_common_assignment_sign_and_scale(self):
        b = self.rng.normal(size=(6, 32))
        stats = r.common_errors(b, b > 0, visits=2)
        for v in stats.values():
            self.assertEqual(v["assignment"]["per_person"], 8)
            self.assertAlmostEqual(v["assignment"]["versus_all"], v["always_regret"])

    def test_shrinkage_is_bounded(self):
        x = np.array([2., -1.])
        for size in (-2., 0., .75, 1., 2.):
            self.assertAlmostEqual(r.reliability(x, size*x), np.clip(size, 0., 1.))
        self.assertEqual(r.reliability(x*0., x), 0.)
        with self.assertRaises(ValueError):
            r.reliability(x, x[:1])

    def test_equal_capacity_under_ties_and_reordering(self):
        x = np.array([[4., 1.], [3., 1.], [3., 1.], [2., 1.]])
        expected = np.array([[1., .5], [.5, .5], [.5, .5], [0., .5]])
        np.testing.assert_allclose(r.half_weights(x), expected)
        np.testing.assert_allclose(r.half_weights(x[::-1]), expected[::-1])
        np.testing.assert_allclose(r.half_weights(x[:3]).sum(0), 1.5)
        with self.assertRaises(ValueError):
            r.half_weights(x[:1])

    def test_rank_segmented_by_visit_and_time(self):
        local = np.repeat(np.array([[1.], [-1.], [-1.], [1.]]), 32, axis=1)
        score = local+np.array([[1.], [9.], [1.], [9.]])
        for rule, result in ((score, .5/6), (-score, -.5/6), (score*0., 0.)):
            for v in r.ranked_half(local, rule, 2).values():
                self.assertAlmostEqual(v["targeting"], result)
                self.assertEqual(v["count"], 16)
        with self.assertRaises(ValueError):
            r.ranked_half(local, score, 3)

    def test_matched_weights_all_small_subsets_and_ties(self):
        for n in range(1, 7):
            masks = np.array(list(product([False, True], repeat=n))).T
            for k in range(n+1):
                target = np.broadcast_to((np.arange(n) < k)[:, None], masks.shape)
                with np.errstate(divide="raise", invalid="raise"):
                    p = r.matched_weights(masks, target)
                self.assertTrue(((p >= 0.) & (p <= 1.)).all())
                np.testing.assert_allclose(p.sum(0), k)
                np.testing.assert_array_equal(r.matched_weights(masks[::-1], target[::-1]), p[::-1])
                expected = []
                for original in masks.T:
                    m = int(original.sum())
                    pool = np.flatnonzero(~original if k >= m else original)
                    choices = []
                    for subset in combinations(pool, abs(k-m)):
                        chosen = original.copy()
                        chosen[list(subset)] = k >= m
                        self.assertEqual(chosen.sum(), k)
                        choices.append(chosen)
                    expected.append(np.mean(choices, axis=0))
                np.testing.assert_allclose(p, np.array(expected).T)

    def test_matched_restore_same_history_and_visit(self):
        # Three people, two visits. Fill at node 2 in visit 1 (4 or -2),
        # trim at node 6 in visit 2 (keep 2 or -4). Each matched regret is 3.
        b = np.zeros((6, r.N))
        a, s = np.full_like(b, -1.), np.full_like(b, -1.)
        b[:, 2] = np.array([3, -100, 4, -100, -2, -100])*r.B
        b[:, 6] = np.array([100, 2, 100, -4, 100, -2])*r.B
        a[::2, 2], s[::2, 2] = [0, -1, -2], [.5, 0, -.5]
        a[::2, 6] = s[::2, 6] = 1.
        a[1::2, 6], s[1::2, 6] = [1, 0, -1], [0, -.5, -1]
        d = r.matched_restore(b, a, s, 2)
        q = d["paused"]
        self.assertEqual((q["people"], q["per_person"], q["total"]), (3, 8, 24))
        self.assertEqual((q["raw_reads"], q["shrink_reads"], q["added"], q["trimmed"]),
                         (6, 6, 1, 1))
        self.assertEqual((q["added_strata"], q["trimmed_strata"], q["unchanged_strata"],
                          q["forced_strata"], q["randomized_strata"]), (1, 1, 6, 0, 2))
        for key, expected in dict(raw_regret=8, matched_regret=6, shrink_regret=0,
                                  coverage=2, targeting=6, total_gain=8, added_targeting=3,
                                  trimmed_targeting=3, unchanged_targeting=0).items():
            self.assertAlmostEqual(q[key], expected/24)
        self.assertEqual(d["active"]["targeting"], 0.)
        self.assertAlmostEqual(r.matched_restore(-b, a, s, 2)["paused"]["targeting"], -6/24)
        order = [4, 5, 0, 1, 2, 3]
        self.assertEqual(r.matched_restore(b[order], a[order], s[order], 2), d)

    def test_matched_restore_zero_scores_and_forced_changes(self):
        b = np.full((4, r.N), r.B)
        a, s = np.full_like(b, -1), np.zeros_like(b)
        for raw, shrink, sign in ((a, s, 1), (s, a, -1)):
            for q in r.matched_restore(b, raw, shrink, 2).values():
                self.assertEqual((q["forced_strata"], q["randomized_strata"]), (8, 0))
                self.assertEqual((q["total_gain"], q["coverage"], q["targeting"]),
                                 (sign, sign, 0.))
                self.assertEqual(q["leave_one_out"]["no_choice"], 2)

    def test_matched_deletions_recompute_quotas_across_all_visits(self):
        # Two visits each. Keep D, add A and B from A/B/C. Benefits summed
        # over visits are 14, -10, 0, 0. Dropping A/B/C/D gives targeting
        # numerators -5, 7, 0, 4/3 on 24 opportunities instead of 32.
        b = np.zeros((8, r.N))
        a, s = np.full_like(b, -1.), np.full_like(b, -1.)
        b[:, 2] = np.array([10, 4, -4, -6, 0, 0, 0, 0])*r.B
        a[:, 2] = np.repeat([-1, -1, -2, 1], 2)
        s[:, 2] = np.repeat([.5, .5, -.5, 1.], 2)
        for sign in (1, -1):  # complementing both rules converts fill to trim
            q = r.matched_restore(sign*b, sign*a, sign*s, 2)["paused"]
            self.assertAlmostEqual(q["targeting"], 1/24)
            d = q["leave_one_out"]
            self.assertAlmostEqual(d["min_targeting"], -5/24)
            self.assertAlmostEqual(d["max_targeting"], 7/24)
            self.assertEqual((d["sign_flips"], d["zero"], d["no_choice"]), (1, 1, 1))

    def test_matched_restore_invalid_inputs(self):
        a = np.zeros((6, r.N))
        flags = a >= 0
        for x in (flags[:0], flags[:, :0], flags[:, 0], a):
            with self.assertRaises(ValueError):
                r.matched_weights(x, x)
        for v in (0, -1, 4, 6, True, 1.5):
            with self.assertRaises(ValueError):
                r.matched_restore(a, a, a, v)
        for x in (a*np.nan, np.full_like(a, np.inf), a[:, :-1], flags):
            with self.assertRaises(ValueError):
                r.matched_restore(a, x, a, 2)
        with self.assertRaises(ValueError):
            r.matched_restore(a[:0], a[:0], a[:0], 2)

    def test_shrinkage_center_is_fit_without_held_out_people(self):
        dev = r.Tree(self.rng.normal(size=(8, 32, 1)), self.rng.normal(size=(8, 32)), None)
        def estimate(x, y, z):
            np.testing.assert_allclose(y.mean(), 0., atol=1.e-13)
            return np.zeros(z.shape[:-1]+(1, 2))
        with patch.object(r, "value_net", side_effect=estimate) as fit:
            val, slopes = r.residual_scores(dev, dev.info[:2])
        self.assertEqual(fit.call_count, 25)
        self.assertEqual(slopes, [0.]*5)
        np.testing.assert_allclose(val[:, :, 0], val[:, :, 2])
        np.testing.assert_allclose(val[0, 1:, 0], r.local_values(dev)[:, 1:].mean(0))

    def test_no_signal_has_no_rank_gain_and_group_pays_no_checks(self):
        dev = r.Tree(self.rng.normal(size=(8, 32, 1)), np.ones((8, 32)), None)
        test = r.Tree(self.rng.normal(size=(4, 32, 1)), np.ones((4, 32)), np.ones(4))
        def estimate(x, y, z):
            return np.zeros(z.shape[:-1]+(1, 2))
        with patch.object(r, "value_net", side_effect=estimate):
            losses, info = r.residual_case(dev, test, 2)
        np.testing.assert_allclose(losses["group"], losses["always"])
        np.testing.assert_allclose(losses["shrink"]-losses["group"], 5*r.CHECK/6)
        self.assertEqual(info["shrink"]["half"]["paused"]["targeting"], 0.)
        self.assertEqual(info["shrink"]["changed"], 0)
        self.assertEqual(info["shrink"]["only_final_skipped"], 0)
        self.assertEqual(info["shrink"]["common"]["paused"]["reads"], 16)
        self.assertEqual(info["matched"]["paused"]["shrink_reads"], 16)
        self.assertEqual(info["matched"]["paused"]["targeting"], 0.)

    def test_last_block_pause_is_not_a_recovery_opportunity(self):
        for i in range(32):
            text = format(32+i, "b")
            self.assertEqual(i == r.N-2, text.endswith("0") and text.count("0") == 1)
