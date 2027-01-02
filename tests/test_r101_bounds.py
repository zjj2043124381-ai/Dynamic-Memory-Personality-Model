"""Explanatory post-lock math and result verification. No formal data generation."""
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import unittest

from research.round101 import bounds as b


class ValueAfterSelection(unittest.TestCase):
    def test_accuracy_not_value(self):
        chart = b.report()
        late = chart["slow"]["1/10"]["aware"]
        self.assertGreater(late["accuracy"], chart["fast"]["accuracy"])
        self.assertLess(late["gain"], chart["fast"]["gain"])
        self.assertEqual(late["accuracy"], Q(443, 500))
        self.assertEqual(late["gain"], Q(837, 3125))
        self.assertEqual(chart["slow"]["4/9"]["naive"]["gain"], 0)
        self.assertEqual(chart["slow"]["1"]["naive"]["gain"], -Q(54, 125))

    def test_no_information_from_known_duplicate(self):
        for i in range(21):
            for c in (False, True):
                law = b.exact(Q(i, 20), c, Q(47, 50), 1, aware=True, remaining=2)
                self.assertEqual(law["gain"], 0)
                self.assertEqual(law["accuracy"], Q(i if c else 20-i, 20))

    def test_correct_model_weakly_dominates(self):
        for j in range(11):
            kw = dict(prior=Q(2, 5), cue_against=True, correct=Q(47, 50),
                      duplication=Q(j, 10), remaining=2)
            informed = b.exact(**kw, aware=True)
            naive = b.exact(**kw, aware=False)
            self.assertGreaterEqual(informed["gain"], 0)
            self.assertGreaterEqual(informed["gain"], naive["gain"])
        with self.assertRaises(ValueError):
            b.exact(Q(2, 5), True, Q(6, 5), Q(1, 4), aware=False, remaining=2)
        with self.assertRaises(ValueError):
            b.exact(Q(2, 5), True, Q(1, 2), Q(1, 4), aware=False, remaining=-1)

    def test_locked_result(self):
        blob = Path(b.__file__).with_name("results.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(sha256(blob).hexdigest(), "fe5d661447e25a9aceef68b8ebd5fe4a5e8ebb0444e5f994731d26623cb6efab")
        data = json.loads(blob)
        self.assertEqual((data["status"], data["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(data["checks"], 120*48*12*8)
        for panel in data["panels"].values():
            for name, view in panel["arms"].items():
                bill = view["bill"]
                if name not in ("fast_only", "late_only"):
                    self.assertEqual(bill["total"], 120*24480)
                self.assertEqual(bill["bytes"], 120*146)
                self.assertEqual(bill["empty"]+bill["present"]+bill["missing"], 240)
