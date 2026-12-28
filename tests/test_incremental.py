import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import ensemble as e, horizon as h, incremental as v


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class AccessCosts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1337)
        self.old = self.rng.choice([-1., 1.], size=(150, 3))
        self.stream = self.rng.choice([-1., 1.], size=(300, 3))

    def test_each_head_measures_a_different_mistake(self):
        g = np.array([[.002, -.001, .0011, .003]])
        y = v.targets(g)
        np.testing.assert_allclose(y[0, 2, 0], [0., .00015])
        np.testing.assert_allclose(y[0, 2, 1], [.0001, 0.])
        self.assertFalse((y.prod(-1) > 0.).any())
        np.testing.assert_allclose(y[..., 0]-y[..., 1], g[..., None]-[.00125, .001])

    def test_suspension_restore_and_staying_off(self):
        a = np.array([[1, 0, 1, 1, 0, 0]], bool)
        g = np.array([[.004, .002, .001, -.001, -.001, .004]])
        scores = v.targets(g[:, 1:])
        stat = v.mistakes(g, a, scores)
        self.assertEqual(sum(s["count"] for s in stat.values()), 5)
        for k, amount in zip(("suspend", "restore", "continue", "remain_off"),
                             (.001, .00025, .002, .00275)):
            self.assertEqual(stat[k]["errors"], 1)
            self.assertAlmostEqual(stat[k]["cost"], amount/6)
            self.assertAlmostEqual(stat[k]["predicted"], amount/6)
        np.testing.assert_allclose(v.payoff(g, a),
                                   [[.003, -.0001, -.00035, -.0021, -.0001, -.0001]])
        self.assertAlmostEqual(v.payoff(g, a, False).sum(), .00075)

    def test_tie_goes_off_and_recovery_threshold_depends_on_previous_action(self):
        pred = v.signed(np.array([[0., .00015, .00035, .00015, -.001]]))
        np.testing.assert_array_equal(v.decide(pred), [[1, 0, 0, 1, 1, 0]])
        np.testing.assert_array_equal(v.decide(pred, forbid_restart=True), [[1, 0, 0, 0, 0, 0]])
        with self.assertRaises(ValueError):
            v.decide(-np.ones((1, 5, 2, 2)))

    def test_no_future_or_unbought_profile_score_in_decision(self):
        x = v.signals(self.old, self.stream)
        c = self.stream.copy()
        c[150:] *= -1.
        z = v.signals(self.old, c)
        np.testing.assert_array_equal(x[:6], z[:6])
        dev = self.rng.normal(size=(12, 11, x.shape[1]))
        g = self.rng.normal(0., .002, (12, 12))
        f = v.fit(dev, g)
        pair = np.stack([x, z])
        p, _ = v.estimate(pair, np.array([.001, .001]), f)
        np.testing.assert_allclose(p[0, :6], p[1, :6], rtol=0., atol=1e-12)
        self.assertTrue((p >= 0.).all())
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_array_equal(v.decide(p)[0, :7], v.decide(p)[1, :7])
        with self.assertRaises(ValueError):
            v.estimate(pair, np.ones((2, 12)), f)

    def test_first_half_equal_to_legacy_replay_and_no_reset(self):
        design = v.l.designs(self.old, ("linked",))["linked"]
        p = {"linked": np.zeros(design.shape[-1])}
        x, z = v.replay(p, [(self.old, self.stream)], ("linked",))
        self.assertEqual(x.shape[:2], (1, 11))
        _, early = v.l.panel(p, self.old[None], self.stream[None, :150], ("linked",))
        loss, g = z["linked"]
        self.assertAlmostEqual(loss[0, :6].mean(), early["linked"][0][0])
        np.testing.assert_allclose(g[0, :6], early["linked"][1][0, :, 3])
        full = v.l.designs(self.stream, ("linked",))["linked"]
        prob = v.ts.forecast(full, self.stream[:, 0], np.zeros((1, 13)))
        step_loss = v.ts.score(prob[0], self.stream[:, 0])
        np.testing.assert_allclose(loss[0], step_loss.reshape(-1, 25).mean(1), atol=1e-9)

    def test_cutoff_only_uses_training_outcomes(self):
        self.assertEqual(v.choose_cut(np.full((4, 6), .0009)), 0)
        self.assertEqual(v.choose_cut(np.tile([.003, .004, -.001, .001], (3, 1))), 2)
        self.assertEqual(v.choose_cut(np.full((4, 6), .002)), 6)

    def test_summed_regret_reconciles_with_chosen_payoffs(self):
        g = self.rng.normal(.001, .003, (7, 12))
        a = self.rng.random(g.shape) < .5
        a[:, 0] = True
        observed = v.mistakes(g, a, v.targets(g[:, 1:]))
        best = np.maximum(0., g[:, 1:]-v.READ-v.RESUME*~a[:, :-1])
        actual = v.payoff(g, a, False)[:, 1:]
        self.assertAlmostEqual(sum(q["cost"] for q in observed.values()),
                               (best-actual).sum()/g.size)

    def test_bad_shapes_and_missingness(self):
        with self.assertRaises(ValueError):
            v.signals(self.old, self.stream[:-1])
        with self.assertRaises(ValueError):
            v.payoff(np.zeros((1, 6)), np.zeros((1, 6)))
        with self.assertRaises(ValueError):
            v.payoff(np.full((1, 6), np.nan), np.ones((1, 6), bool))

    def test_fixed_plan_is_joint_strength_time_search(self):
        g = np.zeros((4, 3, 3))
        g[..., 1] = [.004, -.006, -.004]
        g[..., 2] = [.003, .004, -.006]
        self.assertEqual(v.fixed_plan(g), (2, 2))
        self.assertEqual(v.fixed_plan(np.zeros_like(g)), (0, 0))

    def test_price_is_per_choice_and_per_event(self):
        g = np.zeros((1, 6, 3))
        a = np.array([[1, 2, 0, 0, 2, 1]])
        actual = v.dose_gain(g, a)
        self.assertAlmostEqual(actual.sum()*50, -4*50*v.READ-25*v.RESUME-5*25*v.CHECK)
        with self.assertRaises(ValueError):
            v.dose_gain(g, a.astype(float))

    def test_recovery_and_strength_do_not_peek_at_next_block(self):
        q = np.zeros((1, 4, 2, 2))
        q[0, 0, 1, 1] = .1
        q[0, 2, 0, 0] = .2
        np.testing.assert_array_equal(v.follow(q, 1), [[1, 2, 0, 1, 0]])
        np.testing.assert_array_equal(v.follow(q, 1, reopen=False), [[1, 2, 0, 0, 0]])
        q[0, 3] = 6.
        np.testing.assert_array_equal(v.follow(q, 1), [[1, 2, 0, 1, 1]])

    def test_dose_has_identical_reference_and_no_duplicate_usable_outcomes(self):
        p = {"linked": np.zeros(13)}
        ex = [(self.old, self.stream)]
        x, g = v.replay(p, ex, ("linked",))
        z, ys = v.dose_frame(p, ex, ("linked",))
        loss, gross = ys["linked"]
        np.testing.assert_array_equal(z, x[:, 1::2])
        np.testing.assert_allclose(loss, g["linked"][0].reshape(1, 6, 2).mean(2), atol=1e-9)
        np.testing.assert_allclose(gross[:, :, 1], g["linked"][1].reshape(1, 6, 2).mean(2), atol=1e-9)
        np.testing.assert_array_equal(gross[:, :, 0], 0.)

    def test_next_visit_plans_are_independent_of_future_outcomes(self):
        x = self.rng.normal(size=(10, 5, 4))
        g = self.rng.normal(0., .002, (10, 6, 3))
        g[..., 0] = 0.
        z = x[:3, :2]
        r = v.dose_plans(x, g, z, np.zeros(3), 2)
        for a, _ in r.values():
            self.assertEqual(a.shape, (3, 3))
        np.testing.assert_array_equal(r["dynamic"][0][:, 0], 2)
        np.testing.assert_array_equal(r["same50"][0][:, 0], 2)
        np.testing.assert_array_equal(r["original50"][0][:, 0], 1)
        np.testing.assert_allclose(v.targets(np.array([.001]), .000125)[0, 0], [0., .000125])

    def test_swapping_plans_keeps_cost_but_breaks_pairing(self):
        g = np.zeros((4, 3, 3))
        a = np.array([[1, 1, 0], [1, 0, 2], [1, 1, 0], [1, 0, 2]])
        g[[0, 2], 1, 1] = .04
        g[[1, 3], 2, 2] = .04
        stat = v.exchange(g, a, np.array([0, 0, 1, 1]), draws=39)
        self.assertEqual(stat["pairs"], 8)
        self.assertAlmostEqual(stat["placement"], .02/3)
        self.assertAlmostEqual(stat["total"], stat["extension"]+stat["placement"])
        self.assertAlmostEqual(stat["cost"], (2*v.READ+v.RESUME/4+v.CHECK)/3)
        same_plan = np.tile(a[0], (4, 1))
        self.assertAlmostEqual(v.exchange(g, same_plan, np.zeros(4), draws=39)["placement"], 0.)

    def test_accuracy_changes_cue_not_history(self):
        samples, latent, noise = v.histories(5, 949)
        x = np.stack([v.signals(a, c)[1::2] for a, c in samples])
        yes, cue = v.add_cue((x, {}), latent, noise, 1.)
        no, other = v.add_cue((x, {}), latent, noise, 0.)
        np.testing.assert_array_equal(cue, latent)
        np.testing.assert_array_equal(cue, -other)
        np.testing.assert_array_equal(yes[0][..., :-1], no[0][..., :-1])
        self.assertEqual(x.shape[:2], (5, 5))

    def test_unavailable_controls(self):
        with self.assertRaises(ValueError):
            v.add_cue((np.ones((2, 5, 4)), {}), np.ones((2, 1)), np.ones((2, 5)), .2)
        with self.assertRaises(ValueError):
            v.exchange(np.zeros((3, 3, 3)), np.zeros((3, 3), int), np.zeros(3))

    def test_blend_is_prefix_only_and_uses_no_private_forecast_scores(self):
        p = self.rng.uniform(.01, .99, size=(6, 3, 150))
        y = self.old[:, 0].copy()
        combo = e.blend(p, y)
        np.testing.assert_allclose(combo["adaptive"][:, 0], combo["equal"][:, 0])
        y[100:] *= -1
        changed = e.blend(p, y)
        np.testing.assert_array_equal(combo["adaptive"][:, :101], changed["adaptive"][:, :101])
        p[:, 1:] = 1.-p[:, 1:]
        np.testing.assert_array_equal(e.blend(p, y)["adaptive"][0], changed["adaptive"][0])
        np.testing.assert_allclose(e.blend(p[::-1], y)["adaptive"], e.blend(p, y)["adaptive"])

    def test_predictive_weights_by_hand(self):
        p = np.broadcast_to(np.array([.1, .9])[:, None, None], (2, 3, 2))
        q = e.blend(p, np.ones(2))
        np.testing.assert_allclose(q["adaptive"][:, 1], .1*.25+.9*.75)
        np.testing.assert_allclose(q["equal"], .5)

    def test_three_votes_and_strict_margin(self):
        v1 = np.zeros((4, 1, 4, 2, 2))
        v1[:2, 0, 0, :, 1] = .1
        v1[:3, 0, 1, :, 1] = .00025
        v1[:3, 0, 2, :, 1] = .00026
        v1[..., 3, 1, 0] = .1
        a = e.confirmation(v1, 1, np.zeros(5, int))
        np.testing.assert_array_equal(a, [[1, 0, 0, 2, 1]])
        v1[:, :, 3] = 0.
        np.testing.assert_array_equal(e.confirmation(v1, 1, np.zeros(5, int))[:, :4], a[:, :4])

    def test_paid_probe_not_a_vector_of_free_strengths(self):
        with self.assertRaises(ValueError):
            e.policy(np.zeros((8, 2, 4)), np.zeros((8, 3, 3)), np.zeros((3, 2, 4)), 1, np.zeros((3, 3)))

    def test_single_model_blend_does_not_manufacture_gain(self):
        p = {"linked": np.zeros(13)}
        samples = [(self.old, self.stream)]
        _, outcomes = v.dose_frame(p, samples, ("linked",), pool=e.blend)
        for k in ("equal", "adaptive"):
            for a, c in zip(outcomes["linked"], outcomes[k]):
                np.testing.assert_allclose(a, c)

    def test_calibration_excludes_each_recipient_and_shrinks_empty_cells(self):
        g = np.full((3, 4), .002)
        pred = np.ones((3, 3, 2, 2))*.001
        a = np.ones((3, 4), bool)
        scale = v.recalibration(pred, g, a)
        self.assertAlmostEqual(scale[0, 1, 1], .025/.031)
        np.testing.assert_allclose(scale[:, 0], 1.)
        g[0] = -.2
        pred[0] = 0.
        changed = v.recalibration(pred, g, a)
        np.testing.assert_allclose(changed[0], scale[0], atol=1e-12)
        self.assertEqual(changed[1, 1, 1], 3.)

    def test_calibration_cannot_help_by_scaling_both_heads_equally(self):
        p = self.rng.uniform(.0001, .005, (6, 5, 2, 2))
        factor = self.rng.uniform(.3, 3., (6, 1, 2, 1))
        np.testing.assert_array_equal(v.decide(p), v.decide(p*factor))
        with self.assertRaises(ValueError):
            v.recalibration(p[:1], np.zeros((1, 6)), np.ones((1, 6), bool))

    def test_offline_calibration_does_not_depend_on_old_policy_selection(self):
        g = np.tile([.005, .002, .002, .002], (3, 1))
        p = np.full((3, 3, 2, 2), .001)
        a = np.ones((3, 4), bool)
        factors = v.recalibration(p, g, a, all_actions=True)
        a[:, 1:] = False
        np.testing.assert_array_equal(factors, v.recalibration(p, g, a, all_actions=True))
        self.assertAlmostEqual(factors[1, 0, 0], (.025+6*.00075)/.031)
        self.assertAlmostEqual(factors[1, 1, 0], 1.)
        self.assertAlmostEqual(factors[1, 1, 1], .025/.031)

    def test_window_labels_count_one_restart_and_handle_short_tail(self):
        g = np.array([[.018, .004, -.001, .003, 0., .003]])
        y = h.labels(g, True)
        np.testing.assert_allclose(y, [[.018, .004, .002]])
        np.testing.assert_allclose(h.labels(g, False), [[.018, .004, 0.]])
        costs = v.targets(y[:, 1:])
        np.testing.assert_allclose(costs[0, :, 0, 0], [.003-v.RESUME, .001-v.RESUME])
        np.testing.assert_allclose(costs[0, :, 1, 0], [.003, .001])

    def test_block_extensions_are_held_and_the_last_partial_block_is_billed(self):
        a = h.expand(np.array([[True, False, True]]), 6)
        np.testing.assert_array_equal(a, [[1, 0, 0, 0, 1, 1]])
        g = np.full(a.shape, .003)
        net = h.ledger(g, a, h.starts(6))
        self.assertAlmostEqual(float(net[0]*6), .006-2*v.CHECK-v.RESUME)
        self.assertAlmostEqual(h.ledger(g, a, [])[0]*6, .006-v.RESUME)
        with self.assertRaises(ValueError):
            h.expand(np.array([[True, False]]), 6)

    def test_window_inputs_only_see_the_prefix(self):
        x = v.signals(self.old, self.stream)
        alt = self.stream.copy()
        alt[100:] *= -1
        y = v.signals(self.old, alt)
        np.testing.assert_array_equal(h.spans(x[None])[:, :2], h.spans(y[None])[:, :2])
        np.testing.assert_array_equal(h.spans(x[None])[0, :, -1], [3, 3, 3, 2])

    def test_plan_covariance_matches_all_person_permutations(self):
        from itertools import permutations
        g = self.rng.normal(size=(3, 6))
        a = h.expand(np.array([[1, 0, 0], [1, 0, 1], [1, 1, 0]], bool), 6)
        own = h.ledger(g, a, h.starts(6))
        swaps = [h.ledger(g, a[list(p)], h.starts(6)) for p in permutations(range(3))]
        self.assertAlmostEqual(h.matching(g, a), own.mean()-np.mean(swaps))
        self.assertAlmostEqual(h.matching(g, np.ones_like(a)), 0.)

    def test_same_cost_retiming_only_swaps_legal_three_block_runs(self):
        # A single return can occur in either full window after the first.
        g = np.zeros((1, 12))
        g[:, 4:7] = .02
        a = h.expand(np.array([[True, False, True, False, False]]), 12)
        s = h.timing(g, a)
        self.assertEqual((s["eligible"], s["flexible"]), (2, 1))
        self.assertAlmostEqual(s["gain"], .03/12)
        self.assertEqual(h.timing(g, np.ones_like(a))["flexible"], 0)

    def test_missed_read_costs_agree_with_earlier_one_step_decomposition(self):
        g = self.rng.normal(size=(6, 6))
        a = self.rng.random((6, 6)) < .5
        a[:, 0] = True
        r = v.mistakes(g, a, v.targets(g[:, 1:]))
        b = h.regret(g, a)
        for k in b:
            self.assertAlmostEqual(b[k], r["continue" if k == "continued_use" else k]["cost"])

    def test_zero_signal_control_pays_for_probes_and_prefers_stopping(self):
        x = self.rng.normal(size=(4, 5, 3))
        g = np.zeros((4, 6))
        result = h.compare(x, g, x, g)
        self.assertEqual(set(result["deltas"]), {"stop50", "always", "dev_cut", "instant", "frequent"})
        self.assertEqual(result["cut"], 0)
        self.assertEqual(result["policies"]["span"]["reads"], 4)
        self.assertLess(result["deltas"]["dev_cut"][0], 0.)
        with self.assertRaises(ValueError):
            h.compare(x, g, x, g[:, :-1])
