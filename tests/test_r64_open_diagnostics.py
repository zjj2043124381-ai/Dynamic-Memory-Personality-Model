"""Independent finite checks on unsealed development examples only."""
import json
from statistics import fmean
import unittest

from research.round64 import diagnostics_open as d, open_set as m


class OpenDiagnosticsTests(unittest.TestCase):
    def test_eight_way_reference(self):
        values = [10, 8, 6, 4, 2, 0, -2, -4]
        for k in range(8):
            a, b = d._line(values, k)
            for p in d.RELIABILITIES:
                target = sum(x*(p if i == k else (1-p)/7) for i, x in enumerate(values))
                self.assertAlmostEqual(a+b*p, target)
            self.assertAlmostEqual(a+b/8, fmean(values))
        self.assertEqual(d._line(values, None), (3., 0.))

    def test_strict_threshold_including_impossible_cases(self):
        self.assertEqual(d._threshold(1., 2., 3.), {"condition": "none"})
        self.assertEqual(d._threshold(3., -2., .9), {"condition": "all"})
        self.assertEqual(d._threshold(1., 2., 1.), {"condition": "above", "boundary": 0.})
        self.assertEqual(d._threshold(3., -2., 1.), {"condition": "below", "boundary": 1.})

    def test_uniform_and_targeted_counterfactuals(self):
        plan = m.fixture(m.DEV[0], False)
        profiles = list(d._profiles(plan))
        out = d._compare(profiles)
        self.assertEqual(out["allocations_per_profile"], 220)
        self.assertAlmostEqual(out["uniform_fee_ceiling"],
                               fmean(x["gross"] for row in profiles for x in row)/2000)
        self.assertAlmostEqual(sum(out[k] for k in ("fraction_uniform_better",
                               "fraction_uniform_worse", "fraction_uniform_tied")), 1.)
        self.assertGreaterEqual(out["oracle_remaining_per_question"], 0)
        locked = m._panel([plan])
        details = d._panel([plan])
        self.assertEqual(json.loads(json.dumps(details)), details)
        self.assertEqual(out["targeted_loses_to_silent"],
                         locked["comparisons"]["silent"]["harmed"])
        self.assertEqual(out["realized_uniform_wins"],
                         locked["comparisons"]["uniform"]["harmed"])
        for arm in ("silent", "targeted", "uniform"):
            for metric in ("net", "uses", "misuse", "paid", "correct"):
                total = sum(cell[arm][metric] for cell in details["cells"].values())
                self.assertEqual(total, locked["arms"][arm][metric])

    def test_identical_targets_can_abstain_without_purchasing(self):
        plan = m.fixture(m.DEV[1], True)
        alt = d._abstain(list(d._profiles(plan)))
        frozen = m._panel([plan])["arms"]["targeted"]
        self.assertAlmostEqual(alt["charged"]-frozen["charged"], alt["targeted_gain"])
        self.assertAlmostEqual(alt["realized_switch_fee"],
                               4*alt["targeted_gain"]+.01)
        self.assertLessEqual(alt["correct"], frozen["correct"])
        self.assertLessEqual(alt["misuse"], frozen["misuse"])
