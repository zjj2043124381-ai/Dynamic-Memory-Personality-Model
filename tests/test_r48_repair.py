"""Offline synthetic tests for R48. No account, text or raw data required."""
from copy import deepcopy
from itertools import combinations
import json
from statistics import fmean, pstdev
import unittest

from research.round48.repair import _allocate, report


def row(i, score=0., day=7, bank="A", support=3):
    return dict(ticket=i, day=day, bank=bank, support=support, genuine=i % 2 == 0,
                score=score, fee=.000025, losses=[[.25, .115, .335, .11]])


class RepairTests(unittest.TestCase):
    def test_two_orders_and_one_fee(self):
        r = row(1)
        r["losses"] *= 4
        p = report([r])["policies"]["always"]
        for name in ("first", "horizon", "complete"):
            x = p[name]
            for k, v in dict(content=.135, intensity=-.085, joint=.14, interaction=.09,
                             shapley_content=.18, shapley_intensity=-.04, fee=.000025,
                             gain=.139975, content_net=.134975, intensity_net=-.085025).items():
                self.assertAlmostEqual(x[k], v)
            self.assertAlmostEqual(x["shapley_content"]+x["shapley_intensity"], x["joint"])

    def test_daily_segments_and_negative_scores(self):
        rows = [row(i, -5., support=m) for i, m in enumerate((3, 4, 5, 3, 6, 14, 6, 15, 16))]
        rows += [row(9, day=8), row(10, bank="B")]
        r = report(rows)
        self.assertEqual((r["cells"], r["slots"], r["no_opportunity"]), (5, 1, 7))
        for name in ("ranked", "ticket", "uniform"):
            self.assertEqual(r["policies"][name]["accepted"], 1)
        self.assertEqual(r["policies"]["ranked"]["genuine"], 1)
        self.assertIsNone(r["policies"]["always"]["complete"])

    def test_no_future_or_truth_in_ranking(self):
        rows = [row(i, i) for i in range(4)]
        keys = ("bank", "support", "ticket", "day", "score")
        masks = _allocate([{k: r[k] for k in keys} for r in rows])[0]
        self.assertEqual(masks["ranked"], {3: 1})
        self.assertEqual(masks["ticket"], {0: 1})
        for r in rows[:3]:
            r["losses"] *= 4
            r["genuine"] = not r["genuine"]
        r = report(rows)
        self.assertEqual(r["at_risk"], [4, 3, 3, 3])
        self.assertEqual(r["policies"]["ranked"]["complete"]["accepted"], 0)
        self.assertEqual(r["policies"]["ticket"]["complete"]["accepted"], 1)
        self.assertEqual(r["policies"]["uniform"]["complete"]["accepted"], .75)

    def test_enumerated_quota_and_account_harm(self):
        rows = [row(i, -i) for i in range(9)]
        for i, r in enumerate(rows):
            r["losses"] = [[.25, .4, .25, i/10]]*(1+i % 4)
        original = deepcopy(rows)
        r = report(rows)
        self.assertEqual(rows, original)
        self.assertEqual(r, report(reversed(rows)))
        json.dumps(r, allow_nan=False)
        draws = list(combinations(range(9), 2))
        x = r["policies"]["uniform"]["horizon"]
        self.assertAlmostEqual(x["gain"], fmean(sum(.25-i/10-.000025 for i in d)/9
                                                for d in draws))
        self.assertAlmostEqual(x["hurt"], fmean(sum(i >= 3 for i in d) for d in draws))

    def test_high_score_can_lose_and_horizon_can_flip(self):
        rows = [row(i, i) for i in range(4)]
        rows[3]["losses"] = [[.25, 0., 0., 0.]]+[[.25, .5, .5, .5]]*3
        r = report(rows)["policies"]
        self.assertGreater(r["ranked"]["first"]["gain"], 0)
        self.assertLess(r["ranked"]["horizon"]["gain"], 0)
        self.assertGreater(r["ticket"]["horizon"]["gain"], 0)
        self.assertEqual(r["ranked"]["horizon"]["hurt"], 1)
        self.assertAlmostEqual(r["always"]["horizon"]["gain"], (3*.14-.125)/4-.000025)
        self.assertEqual(r["never"]["horizon"]["fee"], 0)

    def test_boundaries_and_truth_blind_tie(self):
        rows = [row(i, score=10., support=3 if i < 3 else 6 if i < 6 else 15)
                for i in range(9)]
        self.assertEqual(report(rows)["no_opportunity"], 9)
        for i, m in enumerate((5, 14, 15)):
            rows.append(row(i+9, score=10., support=m))
        old = _allocate(rows)[0]
        self.assertEqual(set(old["ranked"]), {0, 3, 6})
        for r in rows:
            r["genuine"] = not r["genuine"]
            r["losses"] = [[.8, .7, .6, .1]]
        self.assertEqual(_allocate(reversed(rows))[0], old)

    def test_exact_conditional_moments_shared_roster(self):
        # Different-sized cells, zero slots on another day, one common assignment.
        rows = [row(i, score=float(i % 3), day=1 if i < 5 else 2 if i < 14 else 3)
                for i in range(16)]
        for i, r in enumerate(rows):
            r["losses"] = [[.25, .2, .15, i/20], [.25, .18, .32, .08]]
        output = report(rows)
        self.assertEqual((output["slots"], output["no_opportunity"]), (3, 2))
        # Independently enumerate 5 * C(9, 2) rosters. Ticket breaks score ties.
        rosters = [(j, *pair) for j in range(5) for pair in combinations(range(5, 14), 2)]
        def metrics(taken):
            arrays = []
            for i in taken:
                both = (i/20+.08)/2
                arrays.append((.25-both-.000025, int(both+.000025 > .25),
                               .19-both, .235-both, int(i % 2 == 0), int(i % 2 != 0)))
            return [sum(col)/16 for col in zip(*arrays)]
        ranked = metrics((2, 5, 8))
        names = ["gain", "hurt_rate", "joint_vs_content", "joint_vs_intensity",
                 "genuine_rate", "corrupt_rate"]
        for name, win, col in zip(names, ranked, zip(*(metrics(r) for r in rosters)), strict=True):
            z = output["randomization"][name]
            self.assertAlmostEqual(z["expected"], fmean(col))
            self.assertAlmostEqual(z["sd"], pstdev(col))
            self.assertAlmostEqual(z["ranked_minus_expected"], win-fmean(col))
        self.assertEqual(output, report(reversed(rows)))
        self.assertAlmostEqual(output["randomization"]["gain"]["expected"],
                               output["policies"]["uniform"]["horizon"]["gain"])

    def test_roster_must_be_fixed_before_selection(self):
        # Closing a day with three candidates leaves no slots. The fourth
        # creates a slot for an earlier candidate, changing an apparent decision.
        early = [row(1, score=2), row(2, score=2), row(3)]
        before = report(early)
        for x in before["randomization"].values():
            self.assertEqual(set(x.values()), {0.})
        self.assertEqual(_allocate(early + [row(4, day=8)])[0]["ranked"], {})
        closed = early + [row(4)]
        self.assertEqual(_allocate(closed)[0]["ranked"], {1: 1})
        r = report(closed)["randomization"]
        self.assertAlmostEqual(r["corrupt_rate"]["ranked_minus_expected"], .125)
        self.assertAlmostEqual(r["genuine_rate"]["ranked_minus_expected"], -.125)
        self.assertEqual(r["joint_vs_content"]["sd"], 0.)

    def test_invalid_inputs(self):
        for rows in ([], [row(1), row(1, day=8)], [row(2, support=2)], [row(2, float("nan"))],
                     [dict(row(1), fee=-1)], [dict(row(1), losses=[])],
                     [dict(row(1), losses=[[.1, .2, .3]])], [dict(row(1), losses=[[.1]*4]*5)],
                     [dict(row(1), losses=[[0., 1., 0., float("inf")]])]):
            with self.assertRaises(ValueError):
                report(rows)
