"""Synthetic-only checks for R95. Never open any transfer file."""
from copy import deepcopy
import unittest

import numpy as np

from dmpm.activation_cost import encode
from research.round95 import engine as e, replay


def example():
    families = {}
    for family in [1, 2, 3]:
        entry = dict(own=[0.]*6, logit=[0.]*8, full=[0.]*8+[2., 0.],
                     numeric=[1], semantic=[2], a=[True]*8, b=[True]*8)
        families[str(family)] = dict(remove=[family], folds=[deepcopy(entry) for _ in range(5)])
    models = {arm: dict(arm=arm, schema=e.SCHEMA, by_family=deepcopy(families)) for arm in e.ARMS}
    target = [[[j, 0, 1, 2], int(j == 1)] for j in (1, 2, 3)]
    h = [[[0, 1, 1, 1], 1]]
    neg = [[[0, 1, 1, 1], 0]]
    rows = [[101, "a", "test", h, deepcopy(target)], [102, "b", "test", h, deepcopy(target)]]
    unscored = [[101, "x", neg], [102, "y", h]]
    return dict(schema=e.SCHEMA, country="ZZZ", stage="test", rows=rows, unscored=unscored), models


class R95Model(unittest.TestCase):
    def test_replay(self):
        data, models = example()
        out = replay.check(data, models)
        self.assertEqual(out["comparisons"], 6*9)
        self.assertEqual(out["across_arm_actions"], 20)
        self.assertLess(out["max_error"], 1.e-12)

    def test_prefix_masks(self):
        data, m = example()
        for arm in e.ARMS:
            f = e.forecast(data, m, arm)
            v = e.actions(data, m, arm)
            for length in (1, 2, 3):
                for mask in (False, True):
                    altered = deepcopy(data)
                    for r in altered["rows"]:
                        r[4] = [[k] if mask else [k, 1-y] for k, y in r[4][:length]]
                    self.assertEqual(e.forecast(altered, m, arm), [row[:length] for row in f])
                    self.assertEqual(e.actions(altered, m, arm), [row[:length] for row in v])

    def test_no_donor_without_support(self):
        data, m = example()
        data["unscored"].clear()
        self.assertEqual(e.actions(data, m), [[0]*3]*2)
        self.assertEqual(e.actions(data, m, "always"), [[1, 1, 0]]*2)
        self.assertEqual(e.forecast(data, m), e.forecast(data, m, "logit"))

    def test_coverage_and_fee(self):
        data, m = example()
        own = e.actions(data, m, "double")
        peer = e.actions(data, m, "matched")
        self.assertEqual(own, [[1, 1, 0], [1, 1, 0]])
        self.assertEqual(peer, [[-1, -1, 0], [1, 1, 0]])
        self.assertEqual(np.abs(own).tolist(), np.abs(peer).tolist())
        self.assertLess(e.LIMIT*(2*e.SIZE+e.SIZE**2+e.FEE), .008)
        for arm in ("own", "logit", "full", "half"):
            self.assertFalse(np.any(e.actions(data, m, arm)))

    def test_slot_eligibility(self):
        data, m = example()
        data["rows"][0][4][0][0][3] = 3
        self.assertEqual(e.actions(data, m)[0], [0, 1, 1])
        self.assertEqual(e.actions(data, m, "matched")[0], [0, -1, -1])
        self.assertEqual(e.actions(data, m, "always")[0], [1, 1, 0])

    def test_other_targets_cannot_select_donor(self):
        d, m = example()
        peer = e.actions(d, m, "matched")[0]
        school, name, history = d["unscored"].pop(0)
        d["rows"].insert(0, [school, name, "test", history, [[[3, 0, 3, 4], 0]]])
        self.assertEqual(e.actions(d, m, "matched")[1], peer)
        d["rows"].reverse()
        self.assertEqual(e.actions(d, m, "matched")[1], peer)

    def test_raw_score_is_not_charged(self):
        data, models = example()
        expected = ((.5-e.SIZE)**2+(.5+e.SIZE)**2+.25)/3
        self.assertAlmostEqual(e.losses(data, models)[0], expected)
        self.assertEqual(encode(e.subset(models, "own")), encode(models["own"]))

    def test_single_screen(self):
        d, models = example()
        for arm in ("double", "matched", "donor_pass"):
            for f in models[arm]["by_family"].values():
                for block in f["folds"]:
                    block["b"] = [False]*8
        for arm in ("double", "matched", "donor_pass"):
            self.assertFalse(np.any(e.actions(d, models, arm)))
        self.assertTrue(np.any(e.actions(d, models, "own_pass")))
        replay.check(d, models)

    def test_empty_history(self):
        d, models = example()
        d["unscored"].clear()
        for r in d["rows"]:
            r[3] = []
        self.assertEqual(e.forecast(d, models), [[.5]*3]*2)
        self.assertFalse(np.any(e.actions(d, models, "always")))

    def test_invalid_input(self):
        d, models = example()
        with self.assertRaises(ValueError):
            e.fit(d)
        d["unscored"][0][1] = "a"
        with self.assertRaises(ValueError):
            e.forecast(d, models)
        d, models = example()
        d["rows"][0][3][0][0][0] = 1
        with self.assertRaises(ValueError):
            e.forecast(d, models)
        d, models = example()
        d["rows"][0][4][0][1] = 4
        with self.assertRaises(ValueError):
            e.losses(d, models)

    def test_repeated_subparts(self):
        data, models = example()
        data["rows"][0][3] = [[[0, 1, 1, 1], int(i != 0)] for i in range(6)]
        self.assertEqual(e.actions(data, models, "double")[0], [1, 1, 0])
        self.assertEqual(e.actions(data, models, "matched")[0], [-1, -1, 0])
        expected = 1/(1+np.exp(-2*(5/6-.5)/5))
        self.assertAlmostEqual(e.forecast(data, models, "full")[0][0], expected)
        replay.check(data, models)

    def test_four_family_boundary(self):
        data, models = example()
        for family in range(4, 8):
            data["rows"][0][3].extend([[[family, 0, 1, 1], 1]]*9)
            data["unscored"][0][2].append([[family, 0, 1, 1], 1])
        self.assertEqual(e.actions(data, models, "matched")[0], [-1, -1, 0])
        replay.check(data, models)
        data["rows"][0][3].append([[8, 0, 1, 1], 1])
        self.assertEqual(e.actions(data, models, "matched")[0], [0, 0, 0])
        replay.check(data, models)

    def test_precision_training_rotation(self):
        schools = np.array([1, 1])
        h = np.array([[[4.+1.e-14, 1.], [4., 1.-1.e-14]], [[2., .75], [2., .25]]])
        peers = e._peers(h, schools, np.array([0, 0]), np.arange(2), [0.]*8+[1., 0.])
        np.testing.assert_equal(peers, [-1., 1.])

    def test_distinct_solvers(self):
        rng = np.random.default_rng(95001)
        x = np.column_stack((np.ones(200), rng.normal(size=(200, 7))))
        y = rng.integers(0, 2, size=200)
        w = rng.uniform(size=200)
        for lr in (True, False):
            a = e.core.fit(x, y, w, logistic=lr)
            b = replay._solve(x, y, w, lr)
            np.testing.assert_allclose(a, b, atol=1.e-11)


if __name__ == "__main__":
    unittest.main()
