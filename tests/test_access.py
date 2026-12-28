import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import access as a, access_benchmark as bench


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class Access(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(314159)
        self.z = self.rng.normal(size=(20, 3, 12))
        self.g = self.rng.normal(scale=.002, size=(20, 6))

    def test_reject_other_releases_and_short_or_unordered_rows(self):
        with self.assertRaises(ValueError):
            a.table(b"other version")
        rows = np.zeros((19778, 5))
        with self.assertRaises(ValueError):
            a.external(rows)
        with self.assertRaises(ValueError):
            a.external(rows[:-1])

    def test_fixed_pair_alignment(self):
        data = np.array([[1, -1, 1], [1, 1, -1], [-1, 1, -1], [-1, 1, 1]])
        np.testing.assert_array_equal(a.recode(data, -1),
                                      [[1, 1, 1], [-1, -1, 0], [-1, 1, 1]])

    def test_empty_cells_revert_to_common(self):
        d = np.ones((150, 3))
        other = d.copy()
        other[:, 0] = -1
        _, g, loss = a.frame(d, other, np.full(4, .5), 25)
        np.testing.assert_allclose(g, 0., atol=1e-14)
        self.assertGreater(loss, 0.)

    def test_read_before_write_and_no_future_probe(self):
        rows = self.rng.choice([-1., 1.], (150, 3))
        rows[:, 2] = rows[:, 2] > 0
        old = rows[::-1].copy()
        for window in (25, 150):
            x, g, _ = a.frame(old, rows, np.full(4, .5), window)
            for block in (1, 2, 3):
                changed = rows.copy()
                changed[block*25:, 2] = 1-rows[block*25:, 2]
                ext, score, _ = a.frame(old, changed, np.full(4, .5), window)
                np.testing.assert_array_equal(x[:block], ext[:block])
                np.testing.assert_array_equal(g[:block], score[:block])

    def test_features_do_not_include_target_trial(self):
        rows = np.ones((150, 3))
        old = rows.copy()
        prior = np.full(4, .5)
        _, _, loss = a.frame(old, rows, prior, 25)
        n = np.minimum(np.arange(150), 25)
        self.assertAlmostEqual(loss, -np.log((6+n)/(12+n)).mean())

    def test_delay_only_observes_third_feature_if_waiting(self):
        dev = self.rng.normal(size=(40, 3, 12))
        train = self.rng.normal(scale=.003, size=(40, 6))
        x = self.z.copy()
        x[:, 2] *= -100
        d, t, k = a.plans(dev, train, self.z)
        e, u, m = a.plans(dev, train, x)
        np.testing.assert_array_equal(d, e)
        np.testing.assert_array_equal(k, m)
        np.testing.assert_array_equal(t == 0, u == 0)

    def test_timing_prices_and_no_switch_while_on(self):
        for i in range(3):
            value = (self.g[:, i+2:i+4]-a.READ).sum(1)-a.RESUME
            np.testing.assert_allclose(value, a.timing(self.g)[:, i])
        np.testing.assert_allclose(a.timing(np.full_like(self.g, a.READ)), -a.RESUME)

    def test_early_gain_can_be_reversed_and_recovery_can_rescue(self):
        d = np.array([[0, 0, .004, 0, -.002, 0], [0, 0, 0, 0, .006, 0]])
        u = a.restore(d)
        np.testing.assert_allclose(u[:, 0], 0.)
        self.assertTrue(u[0, 1] > 0 > u[0, 2])
        self.assertTrue(u[1, 1] < 0 < u[1, 2])
        np.testing.assert_allclose(u[:, 2]-u[:, 1], d[:, 4:].sum(1)-a.WRITE)

    def test_whole_person_exchange_preserves_target_archive(self):
        from itertools import permutations
        x = np.arange(24).reshape(6, 4)**2
        choices = np.array([0, 0, 1, 3, 2, 0])
        schedules = choices.reshape(3, 2)
        target = [x[np.arange(6), schedules[list(p)].ravel()]
                  for p in permutations(range(3))]
        np.testing.assert_allclose(a.matched_average(x, choices, 2), np.mean(target, axis=0))
        with self.assertRaises(ValueError):
            a.matched_average(x, choices, 4)

    def test_pairing_is_by_person(self):
        x = np.tile([1., -1., 1., -1.], 20)
        self.assertEqual(a.contrast(x, 4)["paired"], [0., 0., 0.])

    def test_null_reward_policy_does_not_gain_from_more_tests(self):
        train = (self.z, self.g*0, np.ones(20))
        result = a.evaluate(train, train)
        self.assertEqual(result["restore"]["counts"], [20, 0, 0])
        self.assertEqual(result["budget"]["assigned"], 20)
        self.assertAlmostEqual(result["contrasts"]["restore_off"]["paired"][0], -a.CHECK/6)
        self.assertAlmostEqual(result["timing"]["matched"], 0.)
        # With no timing advantage, spending a second check is dominated.
        self.assertEqual(result["timing"]["counts"], [20, 0, 0])
        self.assertAlmostEqual(result["contrasts"]["time_uniform"]["paired"][0], -a.CHECK/6)
        self.assertEqual(len(result["contrasts"]), 6)

    def test_amount_changes_if_paid_first_probe_changes(self):
        x = self.z.copy()
        d = np.zeros((20, 6))
        d[10:, 1:] = .004
        x[:, 0, :] = 0.
        x[10:, 0, 0] = 1.
        p, _, _ = a.plans(x, d, x)
        np.testing.assert_array_equal(p, [0]*10+[5]*10)

    def test_allocate_matches_full_search_with_nonconcave_rewards(self):
        from itertools import product
        for n in (2, 3, 4):
            values = self.rng.normal(size=(n, 4))
            for budget in range(n, n*4+1):
                actual = a.allocate(values, budget)
                self.assertEqual(int(actual.sum())+n, budget)
                best = max(sum(values[i, b] for i, b in enumerate(plan))
                           for plan in product(range(4), repeat=n) if sum(plan)+n == budget)
                self.assertAlmostEqual(best, values[np.arange(n), actual].sum())
        with self.assertRaises(ValueError):
            a.allocate(np.ones((3, 4)), 2)

    def test_capacity_charges_every_probe_and_never_uses_oracle_to_assign(self):
        train = (self.z, self.g, np.ones(20))
        changed = (self.z, -self.g, np.ones(20))
        results = a.capacity_curve(train, train)
        alt = a.capacity_curve(train, changed)
        for key, row in results.items():
            self.assertEqual(row["counts"], alt[key]["counts"])
            self.assertEqual(sum((j+1)*v for j, v in enumerate(row["counts"])), 20*int(key))
            self.assertAlmostEqual(row["net"]+alt[key]["net"], -2*(int(key)*a.READ+a.CHECK)/6)
            self.assertGreaterEqual(row["oracle"]+1e-14, max(row["equal"], row["net"], row["population"]))

    def test_donor_control_has_no_gain_if_profiles_are_identical(self):
        old = np.ones((150, 3))
        left = old.copy()
        left[:, 2] = 0.
        pairs = [(old, left), (old, old), (old, old), (old, left)]
        report = a.donor_audit(pairs, np.full(4, .5), 25, visits=2)
        for r in report.values():
            self.assertAlmostEqual(r["mean"], 0.)
        with self.assertRaises(ValueError):
            a.donor_audit(pairs[:2], np.full(4, .5), 25, visits=2)

    def test_reallocation_caps_and_exact_totals(self):
        sample = (self.z, self.g, np.ones(20))
        alt = (self.z, -self.g, np.ones(20))
        for blocks in (2, 3, 4):
            results = a.bounded(sample, sample, 4, blocks)
            flipped = a.bounded(sample, alt, 4, blocks)
            for k, row in results.items():
                self.assertEqual(sum(row["counts"]), 20)
                self.assertEqual(sum((i+1)*v for i, v in enumerate(row["counts"])), 20*blocks)
                if k != "free":
                    self.assertEqual(sum(row["counts"][blocks-2:blocks+1]), 20)
                self.assertEqual(flipped[k]["counts"], row["counts"])
                self.assertAlmostEqual(flipped[k]["mean"]+row["mean"], -2*a.CHECK/6)
            self.assertEqual(results["free"]["counts"],
                             a.capacity_curve(sample, sample)[str(blocks)]["counts"])

    def test_bound_does_not_get_free_checks_when_everyone_is_equal(self):
        # Zero NET value per extra read isolates the judgment fee per person.
        data = (self.z, np.full_like(self.g, a.READ), np.ones(20))
        for row in a.bounded(data, data, 4).values():
            self.assertAlmostEqual(row["mean"], -a.CHECK/6)
            self.assertEqual(row["wins"], 0)
        with self.assertRaises(ValueError):
            a.bounded(data, data, 4, 1)

    def test_zero_gross_transfers_fees_between_people(self):
        data = (self.z, self.g*0, np.ones(20))
        results = a.bounded(data, data, 4)
        self.assertGreater(results["probe"]["wins"], 0)
        for row in results.values():
            self.assertAlmostEqual(row["mean"], -a.CHECK/6)

    def test_benchmark_keeps_all_predictors_identical_on_a_null(self):
        x = self.rng.normal(size=(8, 5, 4))
        v = {k: (np.full((8, 6), .7), np.zeros((8, 6))) for k in bench.v.MODELS}
        res = bench.compare((x, v), (x, v))
        self.assertEqual(len(res["tests"]), 25)
        for key in bench.PRIMARY:
            np.testing.assert_array_equal(res["tests"][key+"_Q"]["paired"], [0., 0., 0.])
        self.assertLess(res["tests"]["heads_champion"]["paired"][0], 0.)
        self.assertAlmostEqual(res["models"]["linked"]["references"]["simple"], .7)

    def test_original_heads_cannot_see_unpurchased_future_scores(self):
        x = self.rng.normal(size=(20, 5, 3))
        sample = (x, self.g, np.full(20, .6))
        changed = self.g.copy()
        changed[:, 1:] = self.rng.normal(size=(20, 5))
        before = bench.policy(sample, sample)
        after = bench.policy(sample, (x, changed, np.full(20, .6)))
        self.assertEqual(before["recovery_choices"], after["recovery_choices"])
        self.assertEqual(before["heads_active"], after["heads_active"])
        self.assertEqual(before["development"], after["development"])
        for k in bench.PRIMARY:
            self.assertEqual(before["fixed"][k][0], after["fixed"][k][0])

    def test_six_model_contracts_match_external_read_accounting(self):
        x = self.rng.normal(size=(20, 5, 3))
        samples = x, self.g, np.full(20, .6)
        old = bench.policy(samples, samples)
        reduced = bench.v.inputs(x[:, :3], self.g[:, 0]), self.g, np.full(20, .6)
        ext = a.evaluate(reduced, reduced)
        for key in ["budget", "timing", "restore"]:
            self.assertAlmostEqual(old["net"][key].mean(), ext["gains"][key])
            self.assertAlmostEqual((old["net"][key]-old["fixed"][key][1]).mean(),
                                   ext["contrasts"][("time" if key == "timing" else key)+"_fixed"]["paired"][0])

    def test_action_replay_hands_six_real_blocks_to_summary(self):
        pairs = [(self.rng.choice([-1., 1.], (150, 3)),
                  self.rng.choice([-1., 1.], (150, 3))) for j in range(4)]
        prior = bench.v.l.common_coefficients(self.rng.choice([-1., 1.], (3, 150, 3)))
        x, frames = bench.v.replay(prior, pairs)
        summary = bench.compare((x, frames), (x, frames))
        for name in bench.v.MODELS:
            losses = frames[name][0]
            self.assertEqual(losses.shape, (4, 6))
            self.assertAlmostEqual(summary["models"][name]["references"]["no_access"],
                                   losses.mean())
        malformed = dict(frames)
        malformed["linked"] = (np.ones(4), frames["linked"][1])
        with self.assertRaises(ValueError):
            bench.compare((x, frames), (x, malformed))

    def test_conflict_gate_needs_an_opposing_direction_and_support(self):
        old, new = np.ones((150, 3)), np.ones((100, 3))
        new[:, 2] = 0.
        common = np.full(4, .5)
        np.testing.assert_array_equal(a.conflict_mask(old, new, common), [1, 1, 1, 0])
        new[4:, 0] = -1
        self.assertTrue(a.conflict_mask(old, new, common).all())
        with self.assertRaises(ValueError):
            a.conflict_mask(old, new[1:], common)

    def test_partial_cache_reproduces_both_extremes_without_changing_history(self):
        old, new = np.ones((150, 3)), np.ones((150, 3))
        new[100:, 2] = 0.
        common = np.full(4, .5)
        full = a.frame(old, new, common, 25)[1]
        keep = a.frame(old, new, common, 25, retain=np.ones(4, bool))[1]
        stop = a.frame(old, new, common, 25, retain=np.zeros(4, bool))[1]
        np.testing.assert_array_equal(full, keep)
        np.testing.assert_array_equal(full[:4], stop[:4])
        np.testing.assert_allclose(stop[4:], 0., atol=1e-14)

    def test_matched_cache_randomization_charges_for_the_gate(self):
        p = np.ones((150, 3))
        panel = a.cache_panel([(p, p)]*4, np.full(4, .5), 150)
        result = a.cache_report(panel)
        self.assertEqual(result["counts"], [0, 0, 0, 0, 4])
        self.assertAlmostEqual(result["matched_gain"], 0.)
        self.assertAlmostEqual(result["uniform"]["paired"][0], -a.CHECK/6)
        self.assertAlmostEqual(result["full"]["paired"][0], -a.CHECK/6)
