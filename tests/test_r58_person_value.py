"""Development weighting, support and leakage checks with synthetic histories."""
import copy
import json
import unittest

from dmpm import recoverable as m
from research.round58 import person_value as v


PRIOR = dict(weights=[float(p == .5) for p in m.GRID], home=0.)


def cohort(*strings):
    return [(101, [[0,int(bit)] for bit in s]) for s in strings]


def model(rows):
    return dict(prior=PRIOR, table=m.calibration(rows,PRIOR))


class PersonValueTests(unittest.TestCase):
    def test_different_lengths_have_equal_directional_weight(self):
        cal = cohort("1111111","1110","0000","11")
        table, stats = v.calibration(cal, PRIOR)
        self.assertEqual(stats["eligible_people"], 3)
        self.assertEqual(stats["eligible_blocks"], 4)
        for c in ("pool",m.cell(3,.5,.5,0)):
            triple = table[f"1/0/{c}"]["exit"]
            self.assertAlmostEqual(triple[1], .5)
            self.assertAlmostEqual(triple[2]*1e6, 3039.)
            self.assertAlmostEqual(m.value(triple)*1e6, -39.)
        self.assertAlmostEqual(m.value(model(cal)["table"]["1/0/pool"]["exit"])*1e6, 961.)

    def test_cell_rescaling_and_direction_pool_are_distinct(self):
        cal = cohort("1110001","1111")
        table, stats = v.calibration(cal, PRIOR)
        self.assertEqual(stats["both_directions"], 1)
        self.assertEqual((stats["up_people"],stats["down_people"]), (2,1))
        self.assertAlmostEqual(m.value(table["1/0/pool"]["exit"])*1e6,-39.)
        local = table["1/0/"+m.cell(3,.5,.5,0)]["exit"]
        self.assertAlmostEqual(m.value(local)*1e6, (2*961.-60*39.)/62)

    def test_single_block_matches_all_frozen_targets(self):
        cal = cohort("111000","00011","1101","0010")
        actual, _ = v.calibration(cal, PRIOR)
        expected = model(cal)["table"]
        self.assertEqual(actual.keys(), expected.keys())
        for key in actual:
            for branch in m.BRANCHES:
                for new,old in zip(actual[key][branch], expected[key][branch], strict=True):
                    self.assertAlmostEqual(new,old)

    def test_report_scope_and_fixed_inputs(self):
        cal = cohort("1111111","1110","0000")
        original = model(cal)
        before = copy.deepcopy(original)
        dev = dict(cal=cal)
        a = v.report(cohort("1110","1111","0000000001"),original,dev)
        b = v.report(cohort("1110","1111"),original,dev)
        self.assertEqual(original, before)
        self.assertEqual(a["support"],b["support"])
        self.assertEqual(a["short"],b["all"])
        self.assertEqual(a["short"]["adaptive"]["recipients"],2)
        self.assertEqual(a["short"]["reweighted"]["recipients"],0)
        self.assertEqual(a["short"]["vs_adaptive"]["lost_recipients"],2)
        self.assertEqual(a["release"],"BLOCKED")
        self.assertIsNone(b["long"])
        json.dumps(a, allow_nan=False)

    def test_wrong_calibration_or_missing_pool_rejected(self):
        cal = cohort("1110","0000")
        with self.assertRaises(ValueError):
            v.report(cohort("11"), model(cal), dict(cal=cohort("1111","0000")))
        with self.assertRaises(ValueError):
            v.calibration(cohort("1111"), PRIOR)
        with self.assertRaises(ValueError):
            v.report([], model(cal), dict(cal=cal))
