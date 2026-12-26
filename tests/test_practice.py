import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm.practice import SOURCES, analyze, contrasts, scores, welch


def example():
    rows = []
    flags = ["110", "101", "000", "000"]
    for arm in ("RPm", "RPp", "NRP"):
        for person in (0, 1):
            hits = [int(arm == "RPm"), int(arm == "RPp"), person, 0]
            for i, (flag, hit) in enumerate(zip(flags, hits)):
                a, m, p = flag
                rows.append(dict(p_id=arm + str(person), subjectGroup=arm,
                                 idea_units=str(i), correct=str(hit),
                                 RP_any=a + ".0", RP_imp=m, RP_per=p))
    return rows


class PracticeTest(unittest.TestCase):
    def test_permutation_and_complete_units(self):
        rows = example()
        sizes, arms = scores(rows)
        self.assertEqual((sizes, arms), scores(reversed(rows)))
        self.assertEqual(sizes, {"main": 1, "detail": 1, "other": 2})
        self.assertEqual(arms["NRP"][1]["other"], .5)

    def test_counterfactual_subset_and_within_person_gap(self):
        cases = {(a, k): (x, y) for a, k, x, y in contrasts(*scores(example()))}
        self.assertEqual(len(cases), 10)
        for arm in ("RPm", "RPp"):
            x, y = cases[arm, "all_unpracticed"]
            self.assertEqual(x, [0, 1 / 3])
            self.assertEqual(x, y)
            x, y = cases[arm, "specificity"]
            self.assertAlmostEqual(x[1], 2 / 3)
            self.assertEqual(y[1], -1 / 3)
            self.assertAlmostEqual(x[1] - y[1], 1)

    def test_missing_or_duplicate_row(self):
        rows = example()
        for data in ([], rows[1:], rows + rows[:1], rows[4:], rows[8:],
                     [r for r in rows if r["RP_imp"] == "0"]):
            with self.assertRaises(ValueError):
                scores(data)

    def test_invalid_flag_score_or_assignment(self):
        for change in (dict(RP_imp="0", RP_per="1"), dict(RP_any="0"),
                       dict(correct="2"), dict(correct="NaN"), dict(RP_imp="1.5"),
                       dict(p_id=" "), dict(idea_units=None), dict(subjectGroup="RPp"),
                       dict(subjectGroup="new")):
            rows = example()
            rows[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                scores(rows)

    def test_pin_precedes_scoring(self):
        with TemporaryDirectory() as d:
            (Path(d) / next(iter(SOURCES))).write_text("altered", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "original file"):
                analyze(d)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires scipy")
    def test_welch_units_and_multiplicity(self):
        report = welch([.5, 1], [0, .5], 20)
        self.assertEqual(report["difference_pp"], 50)
        self.assertEqual(report["df"], 2)
        self.assertAlmostEqual(report["nominal95"][1], 50 + 4.30265273 * 1250**.5, 5)
        self.assertLess(report["simultaneous95"][0], report["nominal95"][0])
        with self.assertRaises(ValueError):
            welch([1, 1], [0, 0], 20)
        with self.assertRaises(ValueError):
            welch([1, 0], [0, 0], 0)
