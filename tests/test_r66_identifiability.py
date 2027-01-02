"""Exact cases for the R66 empirical information bound."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from research.round66 import anonymous as m, identifiability as audit


def packets():
    # Two visible keys. Items 0 and 1 alias. Only item 2 is a held singleton.
    items = [[0, 3, 1, 0], [0, 3, 4, 0], [0, 3, 1, 1], [0, 3, 0, 0], [0, 4, 0, 1]]
    dev = dict(items=items, rows=[[11, "train", "fit", [[3, 1]], [[3, 0]]]])
    test = dict(items=items, rows=[
        [25, "private_a", "test", [], [[0, 1], [1, 0], [2, 1]]],
        [27, "private_b", "test", [], [[1, 0]]],
        [27, "private_c", "test", [[3, 1]], [[0, 1]]],
    ])
    heads = {arm: dict(arm=arm, keys=[[0, 3, -1, 0]], prior=[.5],
                       offset=[0. if arm == "logit" else .5], beta=[0.]*
                       (1 if arm == "equal" else m.READS[arm]), frozen=True)
             for arm in m.ARMS}
    return dev, test, heads


class IdentifiabilityTests(TestCase):

    def test_mass_and_weight_are_not_interchangeable(self):
        result = audit.report(*packets())["panels"]["all"]
        self.assertEqual((result["people"], result["events"]), (3, 5))
        self.assertAlmostEqual(result["pupil_key"]["brier_floor"], 1/18)
        # Cold history has masses 1/3 vs 4/3. Warm pupil contributes no conflict.
        self.assertAlmostEqual(result["observed_input"]["brier_floor"], 4/45)
        self.assertAlmostEqual(result["observed_input"]["classification_floor"], 1/9)
        self.assertAlmostEqual(result["key_only"]["brier_floor"], 2/9)
        self.assertEqual(result["observed_input"]["conflicting_across_schools"], 1)
        self.assertEqual(result["observed_input"]["min_misclassified_events"], 1)
        self.assertEqual(result["brier"]["memory"], .25)

    def test_exclude_only_catalog_singletons(self):
        result = audit.report(*packets())["panels"]["catalog_multiple"]
        self.assertEqual((result["people"], result["events"]), (3, 4))
        self.assertAlmostEqual(result["observed_input"]["brier_floor"], .125)
        self.assertEqual(result["discrimination"]["within_person_auc_ceiling"], .5)
        self.assertEqual(result["discrimination"]["forced_tie_pairs"], 1)

    def test_bound_is_attainable_on_cold_cell(self):
        dev, test, heads = packets()
        # The singleton key defaults to .5, remove it so the exact optimum is .25.
        test["rows"][0][4].pop()
        heads["memory"]["offset"][0] = .25
        cold = audit.report(dev, test, heads)["panels"]["cold"]
        self.assertAlmostEqual(cold["observed_input"]["brier_floor"], cold["brier"]["memory"])

    def test_auc_ties_and_support(self):
        rank = audit.report(*packets())["panels"]["all"]["discrimination"]
        self.assertEqual((rank["rankable_people"], rank["opposite_pairs"]), (1, 2))
        self.assertEqual(rank["within_person_auc_ceiling"], .75)
        self.assertEqual(rank["within_person_auc"]["memory"], .5)

    def test_input_histogram_not_sequence_or_school(self):
        dev, test, heads = packets()
        test["rows"][0][3] = [[4, 1], [3, 0]]
        test["rows"][1][3] = [[3, 0], [4, 1]]
        before = audit.report(dev, test, heads)
        self.assertEqual(before["panels"]["cold"], dict(people=0, events=0))
        test["rows"][0][3].reverse()
        test["rows"][1][1] = "another"
        self.assertEqual(before, audit.report(dev, test, heads))
        self.assertEqual(before["panels"]["all"]["observed_input"]["conflicting_across_schools"], 1)

    def test_model_receives_no_target_feedback_or_identity(self):
        original = m.forecasts

        def checked(row, compiled):
            self.assertEqual(row[:3], (None, None, None))
            self.assertTrue(all(len(q) == 1 for q in row[4]))
            yield from original(row, compiled)
        with patch.object(m, "forecasts", checked):
            before = audit.report(*packets())
        self.assertNotIn("private_", json.dumps(before, allow_nan=False))

    def test_inconsistent_equal_key_output_raises(self):
        def changed(row, compiled):
            for j, _ in enumerate(row[4]):
                yield .2+j*.1
        with patch.object(m, "forecasts", changed), self.assertRaisesRegex(ValueError, "different"):
            audit.report(*packets())

    def test_empty_support_no_fabricated_auc(self):
        dev, test, heads = packets()
        test["rows"] = [[7, "p", "test", [], [[2, 1]]]]
        panels = audit.report(dev, test, heads)["panels"]
        self.assertEqual(panels["catalog_multiple"], dict(people=0, events=0))
        self.assertIsNone(panels["all"]["discrimination"]["within_person_auc"]["memory"])
        self.assertIsNone(panels["all"]["discrimination"]["within_person_auc_ceiling"])

    def test_validation_compatible_and_no_input_mutation(self):
        dev, test, heads = packets()
        for row in test["rows"]:
            row[2] = "recover"
        dev["rows"] += test["rows"]
        original = deepcopy(dev)
        report = audit.report(dev, dev, heads)
        self.assertEqual(report["stage"], "validation")
        self.assertEqual(original, dev)
        with self.assertRaises(ValueError):
            audit.report(packets()[1], test, heads)
