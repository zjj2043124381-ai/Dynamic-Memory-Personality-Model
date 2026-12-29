"""Algebra and information boundaries for the matched-visit check."""
from itertools import combinations
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import paired_time as p


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class PairedTime(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(915)
        self.b = rng.normal(size=(7, 4, 2))
        self.x = rng.integers(-2, 3, size=self.b.shape)
        self.group = np.array([0]*3+[1]*4)

    def test_components_add_and_have_expected_sign(self):
        early = np.array([2, -3, 0, 4, -2])
        late = np.array([-5, 1, 2, 2, -6])
        v = p.components(early, late)
        np.testing.assert_array_equal(v[:, 0], v[:, 1]+v[:, 2])
        np.testing.assert_array_equal(v[:, 1], [2, -1, -2, 2, 0])
        np.testing.assert_array_equal(v[:, 2], [5, -3, 0, 0, 4])

    def test_joint_head_uses_early_features(self):
        y = np.arange(6*p.r.N).reshape(6, -1)*.002-.14
        info = y[:, :, None]
        dev = p.r.Tree(info, y, np.zeros(len(y)))
        held = info[:3]+5
        def fake(x, labels, test):
            np.testing.assert_array_equal(labels, p.components(x[:, 0], -x[:, 0]))
            return np.stack((np.broadcast_to(test, (3, 3)), np.zeros((3, 3))), -1)

        with patch.object(p.r, "local_values", return_value=y), \
                patch.object(p.r, "value_net", side_effect=fake):
            v = p.joint_scores(dev, held, -y)
        self.assertEqual(v.shape, (3, 4, 3))
        np.testing.assert_allclose(v[..., 0], held[:, p.r.HISTORIES["paused"], 0])

    def test_calibrated_heads_can_disagree_with_value(self):
        # Five histories. All columns calibrated by their own predicted values.
        b = np.array([[2, -6], [7, -1], [9, -1], [9, -7], [5, -5]])*.001
        x = np.array([[12, 6, 6], [9, 6, 3], [9, 6, 3], [12, 9, 3], [10, 5, 5]])
        truth = p.components(b[:, 0], b[:, 1])*1000
        for t, score in zip(truth.T, x.T):
            for level in np.unique(score):
                self.assertAlmostEqual(t[score == level].mean(), level)
        score = np.stack([x, -x], axis=1)[:, :, None, :]
        r = p.agreement(score, b[:, :, None], np.zeros(5))
        self.assertEqual((r["accepted"], r["available"], r["comparisons"]), (1, 8, 10))
        for key, gross in (("first", 225.), ("thin", 28.125), ("agree", -25.)):
            self.assertAlmostEqual((r[key]["mean"]+r["fee"])*1e6, gross)
        self.assertAlmostEqual(r["over_thin"]["mean"]*1e6, -53.125)
        self.assertFalse(r["passed"])

    def test_stratum_matching_and_deletion(self):
        x = np.stack((self.x, -self.x, self.x), axis=-1)
        x[:3, :, :, 1] *= -1
        v, counts = p.votes(x, self.group)
        self.assertGreater(counts["accepted"], 0)
        self.assertLess(counts["accepted"], counts["available"])
        np.testing.assert_array_equal(v["thin"][:3, :3], v["first"][:3, :3])
        np.testing.assert_array_equal(v["thin"][3:, 3:], 0)
        self.assertAlmostEqual(p.agreement(x, self.b, self.group)["over_thin"]["mean"], 0.)
        rng = np.random.default_rng(76)
        x = rng.integers(0, 5, size=x.shape)
        x[4:] += np.arange(3)[:, None, None, None]
        result = p.agreement(x, self.b, self.group)
        hold = []
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            y, b, g = x[keep], self.b[keep], self.group[keep]
            margin = []
            for group in np.unique(g):
                idx = np.flatnonzero(g == group)
                avg = []
                for a, z in combinations(range(4), 2):
                    for k in range(2):
                        raw = []
                        hits = []
                        for one, two in combinations(idx, 2):
                            d = np.sign(y[one, a, k]-y[two, a, k])
                            if d[0]:
                                delta = b[:, a, k]-b[:, z, k]
                                raw.append(d[0]*(delta[one]-delta[two])/8)
                                hits.append(np.all(d == d[0]))
                        avg.append((sum(raw)*sum(hits)/max(len(raw), 1)) /
                                   (len(idx)*(len(idx)-1)/2))
                margin.extend([np.mean(avg)]*len(idx))
            hold.append(np.mean(margin)-result["fee"])
        self.assertAlmostEqual(result["thin"]["loo_min"], min(hold))
        self.assertAlmostEqual(result["thin"]["loo_max"], max(hold))

    def test_empty_acceptance_still_pays(self):
        x = np.zeros(self.b.shape+(3,))
        r = p.agreement(x, self.b, self.group)
        self.assertEqual((r["available"], r["accepted"]), (0, 0))
        self.assertAlmostEqual(r["thin"]["mean"], -r["fee"])
        with self.assertRaises(ValueError):
            p.agreement(x[:, :1], self.b[:, :1], self.group)
        with self.assertRaises(ValueError):
            p.agreement(x, self.b, np.array([0, 0, 1, 1, 1, 1, 1]))
        x[0, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            p.agreement(x, self.b, self.group)

    def test_counterfactual_check_preserves_query_counts(self):
        rng = np.random.default_rng(97)
        x = rng.normal(size=self.b.shape+(3,))
        result = p.agreement(x, self.b, self.group)
        audit = result["hypothetical"]
        q = audit["disagreement"]
        self.assertAlmostEqual(q["rate"], audit["uniform"]["rate"])
        coin = p.hypothetical_check(x, self.b, self.group, .5)["disagreement"]
        self.assertAlmostEqual(coin["mean"], result["agree"]["mean"] -
                               q["rate"]*p.r.CHECK/24)
        self.assertAlmostEqual(q["mean"], (coin["mean"] + q["perfect"])/2)
        root = p.hypothetical_check(x, self.b, self.group, q["break_even"])
        self.assertAlmostEqual(root["disagreement"]["mean"], 0.)

    def test_signal_bound_and_ties(self):
        disagree = np.zeros(self.b.shape+(3,))
        got = p.hypothetical_check(disagree, self.b, self.group, 1.)
        self.assertEqual(got["disagreement"], got["uniform"])
        hindsight = p.paired(self.b, self.b, hindsight=True)
        mask = p.eligible(self.group, "within")
        target = p.people(hindsight["gross"], mask).mean()-p.r.CHECK/8
        self.assertAlmostEqual(got["uniform"]["mean"], target)
        tie = p.hypothetical_check(disagree, self.b*0, self.group)
        self.assertIsNone(tie["uniform"]["break_even"])
        for a in (1.01, -.01, np.nan):
            with self.assertRaises(ValueError):
                p.hypothetical_check(disagree, self.b, self.group, a)

    def test_unanimity_leaves_no_queries(self):
        x = np.broadcast_to(np.arange(7.)[:, None, None, None], self.b.shape+(3,))
        got = p.agreement(x, self.b, self.group)
        arm = got["hypothetical"]["disagreement"]
        self.assertEqual(arm["rate"], 0)
        self.assertIsNone(arm["break_even"])
        self.assertAlmostEqual(arm["mean"], got["agree"]["mean"])

    def test_enumerate_diagonals(self):
        for offline in (False, True):
            block = p.paired(self.x, self.b, hindsight=offline)
            self.assertEqual(block["blocks"], 12)
            for i, j in combinations(range(7), 2):
                diff = []
                for a, z in combinations(range(4), 2):
                    for k in range(2):
                        score = self.x[i, a, k]-self.x[j, a, k]
                        if offline:
                            score += self.x[j, z, k]-self.x[i, z, k]
                        left = self.b[i, a, k]+self.b[j, z, k]
                        right = self.b[j, a, k]+self.b[i, z, k]
                        random = (left+right)/2
                        got = left if score > 0 else right if score < 0 else random
                        diff.append((got-random)/4)
                mat = block["gross"]
                self.assertAlmostEqual((mat[i, j]+mat[j, i])/2, np.mean(diff))

    def test_no_late_signal(self):
        b = np.array([[[1.], [0.]], [[-1.], [0.]]])
        score = np.array([[[0.], [-1.]], [[0.], [1.]]])
        self.assertEqual(p.paired(score, b)["gross"][0, 1], 0.)
        self.assertEqual(p.paired(score, b, hindsight=True)["gross"][0, 1], .25)

    def test_midranks_reproduce_personal_effects(self):
        from scipy.stats import rankdata
        data = p.paired(self.x, self.b)
        by_person = p.people(data["gross"], p.eligible(self.group, "within"))
        for group in np.unique(self.group):
            keep = self.group == group
            m = keep.sum()
            estimates = []
            for first, last in combinations(range(self.b.shape[1]), 2):
                ranks = rankdata(self.x[keep, first], axis=0, method="average")
                margin = (2*ranks-m-1)/(m-1)
                delta = self.b[keep, first]-self.b[keep, last]
                estimates.append((margin*delta).mean(axis=1)/4)
            np.testing.assert_allclose(by_person[keep], np.mean(estimates, axis=0),
                                       rtol=0, atol=1e-14)

    def test_same_marginals_opposite_decisions(self):
        risk = np.array([[.05], [.20]])
        old = np.array([[2., 11.], [2., 11.]])
        new = np.array([[2., 47.], [2., 2.]])
        np.testing.assert_allclose((old*risk).sum(axis=0), (new*risk).sum(axis=0))
        estimate = 1-risk*(1+old)
        actual = 1-risk*(1+new)
        np.testing.assert_allclose(actual[:, 1], estimate[::-1, 1])
        loss = np.maximum(actual, 0)-np.where(estimate > 0, actual, 0)
        self.assertAlmostEqual(loss.mean(), .45)

    def test_intercept_and_individual_harm(self):
        x = np.array([[[9], [8]], [[2], [0]]])
        y = x.copy()
        y[1] += 8
        post = p.paired(x, x, hindsight=True)["gross"]
        np.testing.assert_allclose(post, p.paired(y, x, hindsight=True)["gross"])
        self.assertEqual((post[0, 1], post[1, 0]), (-.25, .5))
        np.testing.assert_allclose(p.paired(x, x)["gross"], -post)
        np.testing.assert_allclose(p.paired(y, x)["gross"], post)

    def test_group_difference_can_fake_timing(self):
        labels = np.repeat([0, 1], [16, 26])
        score = np.column_stack((1-labels, labels))[:, :, None]
        m = p.paired(score, score)["gross"]
        pooled = p.people(m, p.eligible(labels, "all"))
        self.assertAlmostEqual(pooled.mean(), 104/861)
        np.testing.assert_array_equal(p.people(m, p.eligible(labels, "within")), 0)
        np.testing.assert_allclose(p.people(m, p.eligible(labels, "between")), .25)

    def test_person_not_pair_weighting(self):
        mask = p.eligible(self.group, "within")
        matrix = np.broadcast_to(self.group[:, None], mask.shape)
        summary = p.summary(matrix, mask)
        self.assertAlmostEqual(summary["mean"], 4/7)
        self.assertAlmostEqual(summary["loo_min"], .5)
        self.assertAlmostEqual(summary["loo_max"], 4/6)
        self.assertNotAlmostEqual(summary["mean"], matrix[mask].mean())

    def test_ties_still_pay_when_scored(self):
        x = np.zeros_like(self.b)
        scores = dict(amount=x, direction=x, centered=x, opportunity=x)
        data = p.evaluate(scores, self.b, self.group, "within")
        self.assertEqual(data["pairs"], 9)
        self.assertEqual(data["comparisons"], 108)
        self.assertFalse(data["passed"])
        for name, result in data["arms"].items():
            self.assertEqual(result["tied"], 108)
            self.assertAlmostEqual(result["mean"], -p.r.CHECK/(6 if name == "later_scores" else 12))
            self.assertAlmostEqual(result["versus_all"], result["mean"]-self.b.mean()/2)

    def test_all_timing_strategies_obey_bound(self):
        scores = dict(amount=self.x, direction=-self.x, centered=2*self.x,
                      opportunity=self.x)
        for kind in ("within", "between", "all"):
            data = p.evaluate(scores, self.b, self.group, kind)
            for result in data["arms"].values():
                gross = result["mean"]+result["fee"]
                self.assertAlmostEqual(gross, result["less_wrong"]+result["less_missed"])
                self.assertAlmostEqual(gross, result["early"]+result["late"])
                self.assertLessEqual(gross, data["upper"]+1e-12)
            self.assertAlmostEqual(data["amount_minus_direction"]["mean"],
                                   data["arms"]["amount"]["mean"]-data["arms"]["direction"]["mean"])

    def test_different_numbers_of_partners(self):
        # Across 2 vs 4 people, the smaller group has twice as many partners.
        # Reading early for group two is optimal, despite the lower raw gain.
        a = np.array([3., 3., 2., 2., 2., 2.])
        b = np.column_stack([a, np.zeros_like(a)])[:, :, None]
        scores = dict(amount=b, direction=b, centered=b, opportunity=b)
        stats = p.evaluate(scores, b, [0, 0, 1, 1, 1, 1], "between")
        self.assertAlmostEqual(stats["upper"], (4*2-2*3)/(4*6))
        self.assertLess(stats["arms"]["amount"]["mean"], 0.)

    def test_bad_inputs(self):
        for b in (self.b[:, 0:1], self.b[:, :, :0], np.full_like(self.b, np.nan)):
            with self.assertRaises(ValueError):
                p.paired(b, b)
        with self.assertRaises(ValueError):
            p.people(np.eye(4), p.eligible([1, 1, 1, 2], "within"))
        with self.assertRaises(ValueError):
            p.eligible(self.group, "unknown")

    def test_late_grid_never_used_to_fit_a_mixer(self):
        first = np.arange(12)[:, None]
        later = first + 100
        def build(train, test):
            self.assertTrue((train[0] < 100).all())
            outside, held = train[0].ravel(), test[0].ravel()-100
            self.assertFalse(set(outside) & set(held))
            self.assertEqual(len(outside)+len(held), 12)
            return np.broadcast_to(test[0], (len(held), p.r.N))

        with patch.object(p.r, "build", side_effect=build), \
                patch.object(p.r, "local_values", side_effect=lambda t: t):
            y = p.future_labels((first,), (later,))
        np.testing.assert_equal(y[:, 0], later.ravel())
        with self.assertRaises(ValueError):
            p.future_labels((first,), (later[:-1],))

    def test_opportunity_target_and_no_feature_change(self):
        n = 12
        x = np.random.default_rng(8).normal(size=(n, p.r.N, 3))
        y = np.arange(n*p.r.N).reshape(n, p.r.N)*.001-.2
        allowed = x[:2].copy()
        tree = p.r.Tree(x, np.zeros_like(y), np.zeros(n))
        seen = []
        def fake(train, labels, test):
            seen.append((train.copy(), labels.copy(), test.copy()))
            return np.zeros((2, 1, 2))

        dummy = np.zeros((2, p.r.N, 3))
        with patch.object(p.r, "local_values", return_value=y), \
                patch.object(p.r, "residual_scores", return_value=(dummy, [])), \
                patch.object(p.r, "value_net", side_effect=fake):
            p.heads(tree, allowed, y.copy())
        self.assertEqual(len(seen), 12)
        for i, node in enumerate(p.r.HISTORIES["paused"]):
            amount, direction, opportunity = seen[3*i:3*i+3]
            np.testing.assert_array_equal(direction[1], np.sign(amount[1]))
            np.testing.assert_array_equal(opportunity[1], 0.)
            np.testing.assert_array_equal(opportunity[0], amount[0])
            np.testing.assert_array_equal(opportunity[2], allowed[:, node])
