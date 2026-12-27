import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from dmpm import hybrid as h


@unittest.skipIf(np is None, "requires numpy")
class HybridTests(unittest.TestCase):
    @staticmethod
    def make(actions, rewards):
        a = np.array([actions], dtype=int)
        r = np.array([rewards], dtype=float)
        return h.rep.Sequences(a, r, np.arange(1, a.shape[1]+1)[None, :], np.array([0]))

    def test_all_arms_are_causal_and_symmetric(self):
        s = self.make([1, 2, 1, 2, 2], [1, -1, -1, 1, 1])
        other = self.make([1, 2, 2, 1, 1], [1, -1, 1, -1, -1])
        x, y = h.design(s)
        alt, _ = h.design(other)
        mirror, inv = h.design(s._replace(action=3-s.action))
        np.testing.assert_allclose(x[:, :3], alt[:, :3])
        np.testing.assert_allclose(mirror, -x)
        np.testing.assert_array_equal(inv, 1-y)
        self.assertEqual(set(h.CUBE), {"F", "D", "L", "FD", "FL", "DL", "FDL", "window"})
        self.assertEqual(x.shape[-1], 8 + (len(h.MODELS)-1)*5)
        self.assertFalse(x[:, 0].any())

    def test_reinstatement_and_loss_of_oldest(self):
        out = h.signals(self.make([2]*5, [1, -1, 1, 1, 1]))
        self.assertAlmostEqual(out["F"][0, 2, 1], -.75/2.25)
        self.assertAlmostEqual(out["F"][0, 3, 1], 1.75/3.25)
        self.assertAlmostEqual(out["window"][0, 3, 0], 0.)
        self.assertGreater(out["FDL"][0, 3, 1], out["erase"][0, 3, 1])
        self.assertAlmostEqual(out["L"][0, 3, 0], 1/16)
        self.assertAlmostEqual(out["counts"][0, 3, 2], 1/8)
        self.assertAlmostEqual(out["Q"][0, 2, 0], -.05**2)

    def test_conflict_then_reinforcement_depends_on_pre_event_strength(self):
        w = np.array([[1., .4]])
        a, z = np.array([[1., -1.]]), np.ones_like(w)
        bad = h.rewrite(w, a, z, np.ones(1), -np.ones(1))
        np.testing.assert_allclose(bad, [[.45, .4*(1-.55*.5*.7)]])
        good = h.rewrite(bad, a, z, np.ones(1), np.ones(1))
        self.assertTrue(np.all(good > bad))
        self.assertTrue(np.all(w == [[1., .4]]))
        fixed = h.rewrite(bad, a, z, np.ones(1), np.ones(1), fixed=True)
        self.assertFalse(np.allclose(fixed, good))

    def test_people_and_contexts_do_not_leak(self):
        a = self.make(([1, 2, 2]*6), ([1, -1, 1]*6))
        b = self.make(([2, 1, 2]*6), ([-1, -1, 1]*6))
        combined = h.rep.Sequences(*(np.concatenate([x, y]) for x, y in zip(a,b)))
        together = h.signals(combined)
        for row, single in enumerate((a,b)):
            for k, v in h.signals(single).items():
                np.testing.assert_allclose(together[k][row], v[0])
        # Width three uses only the last 3 valid events, even after a full buffer.
        np.testing.assert_allclose(together["D"][:, 16, 1], together["D"][:, 4, 1])

    def test_equal_sample_weight_and_person_bootstrap(self):
        def losses(v, n):
            out = {k: np.full(n, v) for k in h.MODELS}
            out["FDL"] = np.zeros(n)
            return out
        report = h.contrasts([losses(1., 2), losses(3., 8)], 150)
        self.assertEqual(report["Q"]["gain"], 2.)
        self.assertEqual(report["Q"]["simultaneous95"], [2., 2.])
        self.assertEqual(report["window"]["improved"], 10)
        with self.assertRaises(ValueError):
            h.contrasts([], 100)

    def test_second_agreement_is_required_to_suppress(self):
        a = self.make([2]*5, [1., -.5, -.9, .3, 0.])
        plain = h.signals(a)
        doubled = h.signals(a, confirm=True)
        self.assertAlmostEqual(doubled["FDL"][0, 2, 1], plain["L"][0, 2, 1])
        self.assertNotAlmostEqual(doubled["FDL"][0, 3, 1], plain["L"][0, 3, 1])
        self.assertNotAlmostEqual(doubled["FDL"][0, 2, 1], plain["FDL"][0, 2, 1])
        w = np.array([[.3, 1.]])
        np.testing.assert_array_equal(h.rewrite(w, w, w, np.ones(1), np.zeros(1)), w)

    def test_resampled_copies_keep_one_fold_and_separate_scores(self):
        seq = self.make([2]*16, [1]*16)
        stack = h.rep.Sequences(*(np.concatenate([x]*6) for x in seq))
        stack = stack._replace(owner=np.arange(6))
        sampled, _, folds = h._resample_development(stack, h.design(stack), [4, 1, 4])
        self.assertEqual(folds.tolist(), [4, 1, 4])
        self.assertEqual(sampled.owner.tolist(), [0, 1, 2])
        fit = {"flat": ((0,), np.zeros(1))}
        res = h.evaluate(sampled, fit, all_steps=True)
        np.testing.assert_allclose(res["flat"], np.log(2.))

    def test_two_slots_collapse_and_three_can_express_confirmation(self):
        one = self.make([1, 2, 2, 1, 2], [1, 1, 1, -1, 1])
        result = h.signals(one, confirm=True)
        np.testing.assert_allclose(result["FDL"][:, :, 0], result["L"][:, :, 0])
        self.assertNotEqual(result["FDL"][0, 3, 1], result["L"][0, 3, 1])

    def test_personal_readout_is_prefix_only(self):
        rng = np.random.default_rng(505)
        train = rng.normal(size=(6, 9, 4))
        y = (train[:, :, 0] > .2).astype(float)
        future = rng.normal(size=(6, 5, 4))
        fit = h._pool(train, y)
        pred = h._personal_logits(fit, train, y, future, [0., 1.])
        future[:, 2:] *= -1
        alt = h._personal_logits(fit, train, y, future, [0., 1.])
        np.testing.assert_allclose(pred[:, :, :2], alt[:, :, :2])
        self.assertGreater(np.max(np.abs(pred[:, :, 2:]-alt[:, :, 2:])), .1)

    def test_on_demand_uses_past_visits_only(self):
        seq = self.make([1, 2, 2, 2, 1, 1], [-1, 1, -1, -1, 1, 1])
        x, _ = h.design(seq)
        xx, active = h._on_demand(seq, x, h.WIDTHS)
        self.assertEqual(active[0, :, 1].tolist(), [False]*4+[True, False])
        cols = dict(h.choices())
        k, short = cols["FDL"][1][-1], cols["FD"][1][-1]
        np.testing.assert_allclose(xx[0, :4, k], x[0, :4, short])
        self.assertEqual(xx[0, 4, k], x[0, 4, k])
        self.assertEqual(xx[0, 5, k], x[0, 5, short])

    def test_c4_signed_conversion_and_interleaved_contexts(self):
        labels = np.tile(np.arange(6), (20, 100))
        a = np.ones_like(labels, dtype=np.uint8)
        a[:, 6:12] = 2
        r = np.ones_like(labels)
        seq = h._c4_sequences(labels, a, r)
        self.assertEqual(seq.action.shape, (120,100))
        self.assertEqual((seq.position > 50).sum(), 6000)
        np.testing.assert_array_equal(2*seq.action[0,:3]-3, [-1,1,-1])
        with self.assertRaises(ValueError):
            h.c4_transfer(None, b"not the release")
        a[0,1] = 0
        with self.assertRaises(ValueError):
            h._c4_sequences(labels, a, r)

    def test_three_history_gates_are_not_identical(self):
        seq = self.make([1, 2, 1, 2, 1], [1, 1, -1, 1, -1])
        x = h.signals(seq)
        self.assertFalse(np.allclose(x["DL"], x["FDL"]))
        self.assertFalse(np.allclose(x["FL"], x["FDL"]))
        self.assertFalse(np.allclose(x["FD"], x["FDL"]))
