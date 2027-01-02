import json
import unittest
from itertools import product

from dmpm import recoverable as m
from research.round58 import blend as b


def sample(bits):
    return [[0, int(y)] for y in bits]


MODEL = dict(prior=dict(home=0., weights=[int(p == .5) for p in m.GRID]),
             mu=.30, beta=[0.]*10)


class BlendTests(unittest.TestCase):
    def test_probability_not_loss_blend(self):
        rows = [(0, sample("101011"))]
        _, _, mom = b._features(rows, MODEL)[0]
        for a, z, w in b.GRID:
            self.assertEqual(a+z+w, 10)
            self.assertGreaterEqual(min(a, z, w), 0)
            losses = []
            for j, (_, y) in enumerate(rows[0][1][1:], 1):
                last = rows[0][1][max(j-5, 0):j]
                window = (.9+sum(v for _, v in last))/(len(last)+3)
                losses.append(((a*.5+z*.5+w*window)/10-y)**2)
            self.assertAlmostEqual(b._loss(mom, (a, z, w)), sum(losses)/len(losses))
        self.assertEqual(len(set(b.GRID)), 66)

    def test_fractional_tail_and_incompatibility(self):
        self.assertAlmostEqual(b._cvar([.8, .2]+[0.]*28), .6)
        # Opposed predictors 0 and 1, one example for each outcome.
        cal = [(0, 1, (0, 0, 1, 0, 0, 0)), (1, 1, (1, 1, 0, 2, 0, 0))]
        feasibility, choices, _ = b._choose(cal)
        self.assertEqual(feasibility["all"]["minimum"], .25)
        self.assertEqual(feasibility["both_passing"], 0)
        for option in choices.values():
            self.assertEqual(option["weights"], {"base": 0., "logit": .5, "window": .5})

    def test_person_weighting_and_short_panel(self):
        rows = [(0, 8, (.1,)*6), (0, 9, (.4,)*6), (1, 1, (.1,)*6)]
        out = b._panels(rows, (0, 10, 0))
        self.assertAlmostEqual(out["all"]["mean"], .2)
        self.assertEqual(out["short"]["people"], 2)
        self.assertEqual(out["short"]["forecasts"], 9)
        self.assertEqual(out["short"]["references"]["logit"]["tied"], 2)
        self.assertIsNone(b._panels([rows[1]], (0, 10, 0))["short"])

    def test_selector_never_uses_evaluation_labels(self):
        dev = {"cal": [(i, sample(bits)) for i, bits in enumerate(product((0, 1), repeat=3))]}
        a = b.report([(1, sample("000000"))], MODEL, dev)
        c = b.report([(2, sample("11111111111"))], MODEL, dev)
        for key in ("mean", "minimax"):
            x, y = a["selected"][key], c["selected"][key]
            self.assertEqual(x["weights"], y["weights"])
            self.assertEqual(x["calibration"], y["calibration"])
        self.assertEqual(a["calibration_feasibility"], c["calibration_feasibility"])
        self.assertEqual((a["status"], a["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(json.loads(json.dumps(a, allow_nan=False)), a)
        with self.assertRaises(ValueError):
            b.report([], MODEL, dev)
        with self.assertRaises(ValueError):
            b.report([(0, sample("10"))], MODEL, {"cal": []})
