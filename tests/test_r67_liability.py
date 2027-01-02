"""Small exact references for frozen, no-feedback liability diagnostics."""
from copy import deepcopy
import json
from unittest import TestCase

from research.round67 import liability as r, selective as s


def fixtures():
    # Synthetic topics 0 and 1 fall in different halves of the frozen split.
    items = [[0, 0, 0, 0]]*5 + [[0, 0, 1, 0], [0, 0, 1, 1]]
    history = [[i, 1] for i in range(5)]
    data = dict(items=items, rows=[[1, "p1", "first", history, [[5, 0], [6, 0]]],
                                   [2, "p2", "recover", history, [[5, 1], [6, 0]]],
                                   [3, "p3", "recover", [], [[5, 1]]]])
    # Fine head with zero slopes. Selective lowers .7 and raises .1 by .004.
    fine = dict(arm="memory", keys=[[0, 0, -1, 0], [0, 0, -1, 1]], frozen=True,
                offset=[.7, .1], prior=[.5, .5], beta=[0.]*5)
    model = {a: dict(arm=a, fine=fine) for a in ("memory", "selective", "sparse")}
    return data, model


class LiabilityTests(TestCase):

    def test_last_only_and_first_without_future(self):
        path, outcome, after = r._path("ABC", [.01, .002, -.012])
        self.assertEqual((path["only_repaid_on_last"], outcome), (1, 4))
        self.assertAlmostEqual(after, .002)
        path, outcome, _ = r._path("A", [.001])
        self.assertEqual((path["no_later_forecast"], path["no_later_move"], outcome), (1, 1, 1))

    def test_positive_step_after_credit_is_not_a_bad_repair(self):
        path, outcome, amount = r._path("ABCD", [.001, -.02, .025, 0.])
        self.assertEqual((path["ever_repaid"], path["repaid_then_lost"], outcome), (1, 1, 1))
        self.assertEqual(amount, 0.)

    def test_key_restriction_prevents_hindsight_cherry_picking(self):
        for keys in ("AAA", "ABB"):
            path, _, _ = r._path(keys, [.01, .01, -.015])
            self.assertEqual((path["oracle_event_repaid"], path["oracle_same_key_repaid"]), (1, 0))
        path, _, _ = r._path("ABC", [.01, .01, -.015])
        self.assertEqual(path["oracle_same_key_repaid"], 1)

    def test_bad_first_and_late_first_debt_distinct(self):
        path, outcome, _ = r._path("ABB", [-.01, .02, -.002])
        self.assertEqual((path["first_harmed"], path["ever_in_debt"], outcome), (0, 1, 0))
        self.assertEqual(path["prefix_over_008"], 1)

    def test_score_not_conditioned_on_last_question(self):
        data, model = fixtures()
        row = s.prepare(data, "validation")["rows"][0]
        heads = {a: s.compile_model(model, a) for a in model}
        first = next(r._features(row, heads))
        # Both labels and all subsequent queries are unavailable.
        row[4] = [[row[4][0][0]]]
        self.assertEqual(first, next(r._features(row, heads)))

    def test_unseen_cell_and_sparse_shrinkage(self):
        train = [(None, 1, 0, 0.), (None, 2, 2, .1)]
        oov = r._scores(train, [(None, 3, 0, 0.)])
        self.assertEqual(oov["scores"]["constant"], oov["scores"]["sparse"])
        self.assertAlmostEqual(oov["scores"]["sparse"]["joint_brier"], .5)
        known = r._scores(train, [(None, 2, 0, 0.)])
        self.assertAlmostEqual(known["scores"]["sparse"]["predicted_extra"], 1.3/25)
        self.assertFalse(r._scores([], train)["estimable"])

    def test_recompute_capped_intercept_contrast_and_folds(self):
        data, model = fixtures()
        old = deepcopy(data)
        result = r.report(data, model)
        self.assertEqual(old, data)
        self.assertEqual(result["cross_school"]["recover"]["scored"], 1)
        self.assertEqual(result["cross_school"]["first"]["scored"], 1)
        self.assertEqual(result["paths"]["workbook"]["first_harmed"], 1)
        terms = result["contributions"]["all"]
        self.assertEqual((terms["moves"], terms["events"]), (4, 5))
        self.assertAlmostEqual(terms["sparse_shapley"], 0.)
        q, p = [s.losses(data, model, arm) for arm in ("selective", "memory")]
        self.assertAlmostEqual(terms["intercept_shapley"], (sum(q)-sum(p))/3)
        self.assertAlmostEqual(terms["positive"]+terms["negative"], terms["intercept_shapley"])
        self.assertNotIn("p1", json.dumps(result, allow_nan=False))

    def test_frozen_transfer_preserves_training_and_order_totals(self):
        data, model = fixtures()
        target = deepcopy(data)
        for row in target["rows"]:
            row[2] = "test"
        result = r.report(data, model, target)
        self.assertEqual(result["cross_school"]["transfer"]["training"], 2)
        orders = result["paths"]
        self.assertEqual(len({v["terminal_harmed"] for v in orders.values()}), 1)
        self.assertLessEqual(orders["best_first"]["ever_in_debt"], orders["worst_first"]["ever_in_debt"])
        with self.assertRaises(ValueError):
            r.report(target, model)

    def test_reject_invalid_path(self):
        for labels, costs in (("", []), ("A", []), ("A", [float("nan")]), ("A", [float("inf")])):
            with self.assertRaises(ValueError):
                r._path(labels, costs)
