"""Synthetic checks of both directions, read permissions and audit clocks."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from research.round75.source import role
from research.round95 import source, study, engine as e
from tests.test_r95_model import example


class Projection(TestCase):
    @staticmethod
    def fields():
        import pandas as pd
        a, b = (next(f"X{n}" for n in range(100, 220) if role(f"X{n}") == x) for x in (0, 1))
        table = pd.DataFrame({"IDSTUD": [5., 4., 10.], "IDSCHOOL": [11., 11., 22.],
                              a: [1., 2., 9.], b: [2., float("nan"), 0.]})
        return table, [(a, 0, [1], 1), (b, 1, [0], 2)], {a: [0, 1, 0, 2], b: [1, 0, 2, 3]}

    def test_entire_roster(self):
        df, fields, lookup = self.fields()
        data = source.project(df, "ZZZ", fields, lookup, fields, lookup)
        self.assertEqual(len(data["rows"]), 1)
        self.assertEqual(data["rows"][0][3][0][1], 1)
        self.assertEqual(data["rows"][0][4][0][1], 1)
        self.assertEqual([r[2] for r in data["unscored"]], [[[[0, 1, 0, 2], 0]], []])
        roster = [r[:2] for r in data["rows"]+data["unscored"]]
        with patch.dict(source.PINS, ZZZ=(0, 3)):
            source.require_full(data, roster, "ZZZ")
            with self.assertRaises(ValueError):
                source.require_full(data, roster[:-1], "ZZZ")

    def test_wrong_lookup(self):
        df, fields, look = self.fields()
        wrong = deepcopy(look)
        wrong[fields[1][0]][0] += 1
        with self.assertRaises(ValueError):
            source.project(df, "ZZZ", fields, look, fields, wrong)
        with self.assertRaises(ValueError):
            source.project(df, "ZZZ", fields, look, fields[::-1], look)

    def test_duplicate_person(self):
        df, fields, lookup = self.fields()
        df["IDSTUD"] = [1., 1., 2.]
        with self.assertRaises(ValueError):
            source.project(df, "ZZZ", fields, lookup, fields, lookup)


class Permission(TestCase):
    def setUp(self):
        self.d, self.models = example()
        self.est = {k: e._predict(self.d, self.models[k], k) for k in e.ARMS}
        self.raw = {k: e.losses(self.d, self.models[k], k) for k in e.ARMS}
        self.hidden = study._unsupported(self.d, self.models)

    def test_mask_and_roster(self):
        checks = study._blind(self.d, self.models, self.est)
        self.assertEqual(checks, dict(flip=54, mask=54, shorten=36))
        self.assertEqual(study._donors(self.d, self.models, self.est)["double"],
                         dict(people=2, moves=4))

    def test_same_person_dose(self):
        per, failure, use = study._events(self.d, self.est, self.raw, self.hidden)
        self.assertEqual(failure["logit"], 0)
        self.assertEqual(use["opposite"], 2)
        self.assertFalse(use["coverage"])  # no downward direction
        self.assertEqual(use["counts"]["double"]["actions"], 4)
        self.assertAlmostEqual(use["counts"]["matched"]["fee"], .00012)
        self.assertAlmostEqual(per[0]["double"][0], (.5+.0019-1)**2+.00003)
        self.est["matched"][1][1][0] = 0
        with self.assertRaises(ValueError):
            study._events(self.d, self.est, self.raw, self.hidden)

    def test_last_only_donor(self):
        self.d["rows"][0][4] = self.d["rows"][0][4][:1]
        copy = study._masked(self.d, "shorten")
        self.assertEqual(len(copy["rows"]), 1)
        self.assertIn([101, "a", self.d["rows"][0][3]], copy["unscored"])
        self.assertEqual(e.actions(copy, self.models), [[1, 1]])

    def test_unsupported_alias(self):
        self.d["rows"][0][4][0][0][2] = 0
        missing = study._unsupported(self.d, self.models)
        self.assertEqual(missing[0], [True, False, False])
        self.assertEqual(e.actions(self.d, self.models)[0], [0, 1, 1])
        with self.assertRaises(ValueError):
            study._events(self.d, self.est, self.raw, missing)

    def test_fee_cannot_be_ignored(self):
        self.raw["double"][0] += .00001
        with self.assertRaises(ValueError):
            study._events(self.d, self.est, self.raw, self.hidden)

    def test_zero_movement_still_scored(self):
        q = [[[1, 0, 2, 1], 1]]
        self.assertEqual(study.loss_path([.5], [.5], [0], q, "logit"), [.25])
        for s, a in ((.5, 1), (.6, 0), (.5, True)):
            with self.assertRaises(ValueError):
                study.loss_path([s], [.5], [a], q, "double")

    def test_no_global_pass_with_missing_panel(self):
        with self.assertRaises(ValueError):
            study.aggregate({"SGP": {"joint": True}})
        panels = {"MAR": {"joint": True}, "SGP": {"joint": False}}
        self.assertFalse(study.aggregate(panels)["joint"])

    def test_suppression_for_paired_cells(self):
        per, _, _ = study._events(self.d, self.est, self.raw, self.hidden)
        self.hidden[0][0] = True
        groups = study._summarize(per, self.hidden)
        for x in groups.values():
            self.assertTrue(x["suppressed"])
            self.assertNotIn("means", x)
