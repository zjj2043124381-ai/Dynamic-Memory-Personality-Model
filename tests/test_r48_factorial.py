"""Synthetic checks of the matched-anchor 2x2. No local packet required."""
from collections import Counter
from copy import deepcopy
from math import sqrt
from random import Random
import unittest

from research.round48 import factorial as f


def _context(n, hits):
    return [[j, 0, int(j < hits)] for j in range(n)]


class FactorialTests(unittest.TestCase):
    def test_changing_w_can_flip_the_recent_gate(self):
        # First day 1110 -> original .72 vs averaged .8175. Day two has
        # L=1/14 and the anchor moves 1.5/17, hence L/gap=.80952...
        h = [[[], _context(4, 3)], [[], _context(7, 4)], [[[0, 1]], []]]
        trace, counts = [], Counter()
        losses = f.cross(h, [.5], trace=trace, counts=counts)
        a = .5+1.5/17
        for key, w in (("00", .72), ("10", .8175), ("01", .72), ("11", .8175)):
            upper = sqrt((1-w)*.25+w*a*a)
            lower = 1-sqrt((1-w)*.25+w*(1-a)**2)
            p = lower if key == "11" else upper
            self.assertAlmostEqual(trace[0][key][0], p)
            self.assertAlmostEqual(losses[key], (1-p)**2)
        self.assertEqual(counts["recent_decision_flips_with_w"], 1)
        self.assertLess(losses["10"], losses["11"])
        self.assertAlmostEqual(losses["00"], losses["01"])

    def test_only_original_coefficient_cells_depend_on_source_order(self):
        h = [[[], _context(4, 3)], [[[0, 1]], []]]
        reverse = deepcopy(h)
        reverse[0][1].reverse()
        base, alt = f.cross(h, [.5]), f.cross(reverse, [.5])
        for key in f.CELLS:
            self.assertEqual(base[key] == alt[key], key.startswith("1"))

    def test_all_cells_predict_before_feedback_and_average_target_days(self):
        h = [[[], _context(4, 3)], [[[0, 1], [0, 0]], []],
             [[[0, 0]], _context(5, 0)], [[[0, 0]], []]]
        old = deepcopy(h)
        tr = []
        losses = f.cross(h, [.5], trace=tr)
        self.assertEqual(h, old)
        for k in f.CELLS:
            p, q = tr[1][k][0], tr[2][k][0]
            self.assertEqual(tr[0][k], [p, p])
            self.assertLess(q, p)
            self.assertAlmostEqual(losses[k], (((1-p)**2+p*p)/2+p*p+q*q)/3)
        for ts, _ in h:
            for v in ts:
                v[1] ^= 1
        tr2 = []
        f.cross(h, [.5], trace=tr2)
        self.assertEqual(tr, tr2)
        h[2][1] = _context(5, 5)
        tr3 = []
        f.cross(h, [.5], trace=tr3)
        self.assertEqual(tr[:2], tr3[:2])
        self.assertNotEqual(tr[2], tr3[2])

    def test_account_attribution_and_signed_transitions(self):
        c = {"item": [.2]*4, "00": [.1, .3, .1, .4], "10": [.3, .3, .1, .3],
             "01": [.1, .1, .3, .4], "11": [.5, .1, .1, .4]}
        c.update(switch=c["00"], unordered=c["11"])
        cells, effects = f.summarize(c, 1)
        self.assertEqual(cells["11"]["vs_00"], {"spared": 1, "new": 1, "net": 0})
        self.assertEqual(cells["11"]["above_prior"], 2)
        self.assertEqual(cells["11"]["A"], .5)
        self.assertAlmostEqual(cells["11"]["B"], .2)
        self.assertEqual(effects["crossing"]["interaction"]["sum"], -1)
        self.assertAlmostEqual(effects["loss"]["interaction"]["mean"], .025)
        self.assertEqual(effects["loss"]["total"]["negative"], 1)
        self.assertEqual(effects["loss"]["total"]["positive"], 1)
        for terms in effects.values():
            for metric in ("mean", "A", "B"):
                for path in (("weight_at_old", "endpoint_at_new"),
                             ("endpoint_at_old", "weight_at_recent"),
                             ("weight_average", "endpoint_average"),
                             ("weight_at_old", "endpoint_at_old", "interaction")):
                    self.assertAlmostEqual(sum(terms[k][metric] for k in path),
                                           terms["total"][metric])

    def test_roundoff_can_change_mute_and_is_reported(self):
        # Binary64 fixture at the inclusive threshold plus its tolerance.
        h = [[[], _context(3, 1)], [[[0, 1]], []]]
        r = f.analyze([h, h], [.18333333333330332], 1)
        self.assertEqual(r["counts"]["mute_flips"], 2)
        self.assertEqual(r["counts"]["anchor_above_tolerance"], 2)
        self.assertGreater(r["compare_direct"]["switch"]["max_probability_gap"], .04)
        self.assertEqual(r["compare_direct"]["switch"]["targets_above_tolerance"], 2)
        self.assertEqual(r["compare_direct"]["unordered"]["max_loss_gap"], 0.)

    def test_multitopic_diagonals_match_direct_forecasts(self):
        rng = Random(4822)
        histories = []
        for _ in range(17):
            h = [[[], _context(4, 3)]]
            for j in range(12):
                ts = [[rng.randrange(4), rng.randrange(2)] for _ in range(j%5)]
                cs = [[rng.randrange(8), rng.randrange(4), rng.randrange(2)]
                      for _ in range(rng.randrange(14))]
                h.append([ts, cs])
            histories.append(h)
        r = f.analyze(iter(histories), [.123, .409, .8, .991], 6)
        self.assertEqual(r["accounts"], 17)
        self.assertEqual((r["status"], r["release"]), ("PARTIAL", "BLOCKED"))
        self.assertFalse(r["metered"])
        for check in r["compare_direct"].values():
            self.assertLessEqual(check["max_probability_gap"], 1e-12)
            self.assertEqual(check["accounts_above_tolerance"], 0)
        self.assertEqual(r["scores"]["11"], r["scores"]["unordered"])

    def test_published_panel_decomposition_and_precision(self):
        import json
        from pathlib import Path

        root = Path(f.__file__).parent
        r, u, t = [json.loads((root/(k+".json")).read_bytes())
                   for k in ("factorial", "unordered", "ties")]
        n, cut = t["original_rows_matched"], t["counts"]["A"]
        self.assertEqual((r["accounts"], r["split"]), (n, cut))
        self.assertEqual((r["manifest"], r["counts"]["targets"]), (t["manifest"], u["targets"]))
        self.assertEqual((r["status"], r["release"], r["metered"]), ("PARTIAL", "BLOCKED", False))
        cells = r["cells"]
        original = t["results"]["original"]["switch"]
        self.assertEqual(original["harmed"], cells["00"]["above_prior"])
        for k, source in (("00", "switch"), ("11", "unordered")):
            self.assertEqual(r["scores"][source], u["scores"][source])
            for field in ("A", "B", "mean", "above_prior"):
                self.assertAlmostEqual(cells[k][field], u["risk"][source][field], delta=1e-14)
                if k == "00" and field != "above_prior":
                    self.assertAlmostEqual(cells[k][field], original[field], delta=1e-14)
        # Diagonal 00 changes summation order. It matches to tolerance only.
        self.assertNotEqual(r["scores"]["00"], r["scores"]["switch"])
        self.assertEqual(r["scores"]["11"], r["scores"]["unordered"])
        self.assertEqual(r["compare_direct"]["switch"]["different_targets"], 252493)
        self.assertEqual(r["compare_direct"]["unordered"]["different_targets"], 0)
        self.assertEqual(r["counts"]["mute_flips"], 0)
        for diff in r["compare_direct"].values():
            self.assertLessEqual(diff["max_probability_gap"], r["tolerance"])
            self.assertEqual(diff["targets_above_tolerance"], 0)
        for k, a, b, count in (("00", .181764231240, .184538884688, 3655),
                               ("10", .181753431474, .184477182960, 3637),
                               ("01", .181736501137, .184450055378, 3671),
                               ("11", .181725509052, .184392560005, 3660)):
            cell = cells[k]
            self.assertAlmostEqual(cell["A"], a, delta=5e-13)
            self.assertAlmostEqual(cell["B"], b, delta=5e-13)
            self.assertAlmostEqual(cell["mean"], (cut*a+(n-cut)*b)/n, delta=5e-13)
            self.assertEqual(cell["above_prior"], count)
            shift = cell["vs_00"]
            self.assertEqual(shift["new"]-shift["spared"], count-original["harmed"])
        # Derive two-player Shapley values and interaction from public cells.
        for metric in ("A", "B", "mean", "above_prior"):
            a, b, c, d = [cells[k][metric] for k in ("00", "10", "01", "11")]
            cross = metric == "above_prior"
            terms = r["effects"]["crossing" if cross else "loss"]
            for key, expected in (("weight_average", (b-c+d-a)/2),
                                  ("endpoint_average", (c-b+d-a)/2),
                                  ("interaction", a+d-b-c), ("total", d-a)):
                self.assertAlmostEqual(terms[key]["sum" if cross else metric], expected, delta=1e-14)
        for key in ("spared", "new"):
            self.assertEqual(cells["11"]["vs_switch"][key], u["risk"]["switch"][key])
        self.assertEqual(r["effects"]["crossing"]["weight_average"]["sum"], -14.5)
        self.assertEqual(r["effects"]["crossing"]["endpoint_average"]["sum"], 19.5)

    def test_missing_support_or_bank(self):
        with self.assertRaises(ValueError):
            f.cross([[[[0, 0]], _context(3, 1)]], [.5])
        with self.assertRaises(ValueError):
            f.cross([[[], _context(3, 1)]], [.5])
        with self.assertRaises(ValueError):
            f.analyze([], [.5], 0)
        with self.assertRaises(ValueError):
            f.summarize({"item": [.5, .5], "00": [.2]}, 1)


if __name__ == "__main__":
    unittest.main()
