"""Synthetic checks for post-hoc direction and quota diagnostics."""
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from math import sqrt
from statistics import fmean, median, stdev
from importlib.util import find_spec
import unittest

if find_spec("numpy") is None:
    raise unittest.SkipTest("R48 direction checks require NumPy")
if find_spec("psutil") is None:
    raise unittest.SkipTest("R48 direction checks require psutil")

import numpy as np

from research.round48.direction import (audit, changed_forecast, describe_draws, effects,
                                        fixed_summary, rerank)


def row(i, gain, truth=True, score=0., day=1):
    return dict(ticket=i, bank="A", support=3, day=day, score=score, genuine=truth,
                fee=.01, losses=[[.5, 0., 0., .5-g] for g in gain])


class DirectionTests(unittest.TestCase):
    def test_first_and_suffix_share_original_denominator(self):
        x = effects(row(0, [.10, -.12, -.1]))
        self.assertAlmostEqual(x["first"], .09)
        self.assertAlmostEqual(x["prefix"], .10/3-.01)
        self.assertAlmostEqual(x["suffix"], -.22/3)
        self.assertEqual(x["new_hurt"], 1)
        self.assertEqual(effects(row(0, [-.1, .2]))["avoided_hurt"], 1)
        one = effects(row(1, [.005]))
        self.assertEqual((one["hurt"], one["gross_hurt"], one["first_only"]), (1, 0, 1))
        self.assertEqual(one["gain"], one["prefix"])

    def test_selection_does_not_see_outcomes_and_maximizing_truth_can_hurt(self):
        data = [row(1, [.2], False, 3), row(2, [-.2], True, 2),
                row(3, [.2], True, 1), row(4, [.2], False)]
        x = audit(data)
        self.assertEqual(x["fixed_false"]["accepted"], 1)
        self.assertEqual(x["fixed_true"]["accepted"], 0)
        self.assertEqual(x["truth_first"]["hurt"], 1)
        self.assertEqual(x["hindsight_min_hurt"]["truth_first"], 0)
        self.assertGreater(x["ranked"]["gain"], x["truth_first"]["gain"])

    def test_exact_quota_when_truth_is_scarce(self):
        rows = [row(0, [-.1])]+[row(i, [.1], False) for i in range(1, 8)]
        out = audit(rows)
        self.assertEqual(out["forced_false"], 1)
        self.assertEqual(out["truth_first"]["accepted"], 2)
        self.assertEqual(out["hindsight_min_hurt"], dict(unrestricted=0, truth_first=1))
        for observed in (out["ranked"], out["truth_first"]):
            self.assertEqual(observed["hurt"], 1)

    def test_fee_only_and_direction_limit(self):
        rows = [row(i, [.005], i == 1) for i in range(4)]
        out = audit(rows)
        self.assertEqual(out["hindsight_min_hurt"]["truth_first"], 1)
        self.assertEqual(out["hindsight_min_gross_hurt"]["truth_first"], 0)
        self.assertEqual(out["uniform_resimulated"]["p100"]["coin_sd"], 0.)

    def test_direction_randomization_by_exhaustion(self):
        signed = [.1, -.3, .005, .04]
        rows = [row(i, [(-1)**i*g], i % 2 == 0) for i, g in enumerate(signed)]
        check = audit(rows)["uniform_resimulated"]
        for p, name in ((.75, "p75"), (1., "p100")):
            gain = hurt = burden = second = 0.
            for flags in product((False, True), repeat=4):
                prob = p**sum(flags)*(1-p)**(4-sum(flags))
                coin_mean = fmean(g if bit else -g for g, bit in zip(signed, flags))-.01
                second += prob*(coin_mean/4)**2
                for (index,) in combinations(range(4), 1):
                    y = (1 if flags[index] else -1)*signed[index]-.01
                    gain += prob*y/16
                    hurt += prob*(y < 0)/4
                    burden += prob*max(0, -y)/16
            self.assertAlmostEqual(check[name]["coin_sd"]**2, second-gain**2)
            for metric, expected in zip(("gain", "hurt", "burden"), (gain, hurt, burden)):
                self.assertAlmostEqual(check[name][metric], expected)

    def test_full_reranking_by_exhaustion(self):
        scores = [.2, .2, .15, -.3, .04]
        data = [row(i, [v/2, v], True, v-.01, day=1 if i < 4 else 2)
                for i, v in enumerate(scores)]
        flips = [dict(r, genuine=False, score=-r["score"]-2*r["fee"],
                      losses=[v[::-1] for v in r["losses"]]) for r in data]
        bits = np.asarray(list(product([False, True], repeat=5)))
        first, draws, error = rerank(data, flips, bits)
        self.assertLess(error, 1e-13)
        self.assertEqual(first, draws[-1])
        self.assertEqual(first["changed_slots"], 0)
        self.assertEqual(draws[0]["changed_slots"], 1)
        for b, result in zip(bits, draws):
            d = [v if flag else f for v, f, flag in zip(data, flips, b)]
            check = audit(d)
            effect = check["decomposition"]["gain"]
            for k in ("within_direction", "direction_mix"):
                self.assertAlmostEqual(result[k], effect[k])
            # Exhaust the four possible uniform rosters, including tied scores.
            avg = fmean(effects(r)["gain"] for r in d[:4])/5
            self.assertAlmostEqual(result["uniform"], avg)
            self.assertAlmostEqual(result["ranked"], check["ranked"]["gain"])
            self.assertAlmostEqual(result["gap"], result["ranked"]-avg)
        stats = describe_draws(first, draws)
        x = [r["gap"] for r in draws]
        self.assertEqual(stats["wins"], sum(v > 0 for v in x))
        self.assertEqual(stats["fewer_hurt_higher_burden"],
                         sum(v["hurt_gap"] < 0 < v["burden_gap"] for v in draws))
        self.assertAlmostEqual(stats["metrics"]["gap"]["mcse"], stdev(x)/sqrt(len(x)))
        self.assertAlmostEqual(stats["metrics"]["gap"]["q05_50_95"][1], median(x))
        self.assertEqual(stats["metrics"]["gap"]["below_original"], sum(v < x[-1] for v in x))

    def test_reversing_net_sign_would_double_credit_fees(self):
        r = row(0, [.3], score=.2)
        flipped = dict(r, genuine=False, losses=[r["losses"][0][::-1]], score=-r["score"])
        with self.assertRaises(ArithmeticError):
            rerank([r], [flipped], [])
        flipped["score"] -= 2*r["fee"]
        flipped["losses"] = r["losses"]
        with self.assertRaises(ArithmeticError):
            rerank([r], [flipped], [])

    def test_fixed_roster_boundary_ties_and_verifier_price(self):
        # Top mass = 1.5. Both directions share the half seat at the boundary.
        gains = [-.25, -.125, -.125, .375]+[0.]*26
        rows = [row(i, [g], truth=i != 2) for i, g in enumerate(gains)]
        changed = {i: g != 0 for i, g in enumerate(gains)}
        out = fixed_summary(rows, changed)
        self.assertEqual(out, fixed_summary(rows[::-1], changed))
        self.assertEqual((out["changed"], out["fee_only"]), (4, 3))
        self.assertAlmostEqual(out["panel_tail"]["genuine"], (.26+.25*.135)/1.5)
        self.assertAlmostEqual(out["panel_tail"]["corrupt"], .25*.135/1.5)
        self.assertAlmostEqual(out["veto"]["vs_decline"], -.06/7)
        self.assertAlmostEqual(out["veto"]["vs_original"], .135/7)
        self.assertFalse(out["fixed_means"]["feasible_root"])
        self.assertGreater(out["fixed_means"]["algebraic_root"], 1)
        self.assertIsNone(fixed_summary(rows[:3], {})["veto"]["vs_decline"])

    def test_activity_does_not_use_answer_or_fifth_day(self):
        prior = [.5]
        active = [[], [(0, 0, 1), (1, 0, 1), (2, 0, 1)]]
        for y in (0, 1):
            self.assertTrue(changed_forecast([active, [[(0, y)], []]], prior))
        quiet = [[], [(i, 0, i % 2) for i in range(24)]]
        fifth = [[(0, 1)], [(i+24, 0, 1) for i in range(10)]]
        h = [quiet]+[[[(0, 1)], []]]*3+[fifth, [[(0, 0)], []]]
        self.assertFalse(changed_forecast(h, prior))
        self.assertTrue(changed_forecast([quiet, fifth, [[(0, 0)], []]], prior))

    def test_original_receipt_and_fixed_summary(self):
        path = Path(__file__).resolve().parents[1]/"research"/"round48"/"direction.json"
        report = json.loads(path.read_bytes())
        extra = report.pop("fixed_roster")
        original = json.dumps(report, sort_keys=True, separators=(",", ":"))+"\n"
        self.assertEqual(sha256(original.encode()).hexdigest(),
                         "fef362d38e97ac4b0e7303564ce95fb243927c9937b93f7cea70377215196601")
        for bank, x in extra["panels"].items():
            r = report["panels"][bank]
            self.assertEqual(x["changed"]+x["fee_only"], r["slots"])
            self.assertAlmostEqual(x["veto"]["vs_decline"]*r["slots"]/r["n"], r["fixed_true"]["gain"])
            self.assertEqual(x["fixed_means"]["feasible_root"], bank != "B")

    def test_quota_mix_reconstructs_ranked_and_accounts_for_empty_cells(self):
        rows = [row(i, [(-1)**i*.1], i < 2, -i) for i in range(4)]
        rows.append(row(4, [.3], day=2))
        x = audit(rows)
        self.assertEqual(x, audit(list(reversed(rows))))
        self.assertEqual(x["slots"], 1)
        for name, values in x["decomposition"].items():
            self.assertAlmostEqual(sum(values[k] for k in values if k != "realized"),
                                   values["realized"])
            self.assertAlmostEqual(x["fixed_true"][name]+x["fixed_false"][name],
                                   x["ranked"][name])
        self.assertAlmostEqual(x["decomposition"]["gain"]["volume"],
                               fmean(effects(r)["gain"] for r in rows)/5)
        self.assertAlmostEqual(x["decomposition"]["gain"]["direction_mix"], 0.)
        self.assertAlmostEqual(x["decomposition"]["gain"]["within_direction"], .1/5)
        with self.assertRaises(ValueError):
            audit([])
