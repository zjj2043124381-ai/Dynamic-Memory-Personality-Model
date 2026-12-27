from itertools import product
from math import fsum
from unittest import TestCase

from dmpm import tradeoffs as t
from dmpm.plasticity import Episode, State


class TradeoffTests(TestCase):
    def test_prefixes_are_complete_and_mass_conserving(self):
        self.assertEqual(len(t._tree(t.CUES)), 511)
        for world, wrong in product(t.WORLDS, (True, False)):
            w = t._weights(world, .75, wrong)
            self.assertEqual(set(w), set(t._tree(t.CUES)))
            for depth in range(9):
                self.assertEqual(fsum(v for k, v in w.items() if len(k) == depth), 1.)

    def test_no_change_before_corrupt_feedback_is_read(self):
        clean = t.study()
        dirty = t.study(wrong=True)
        for key, series in clean["by_time"].items():
            self.assertEqual(series[:3], dirty["by_time"][key][:3])
            self.assertEqual(series[0], .25)
        self.assertNotEqual(clean["by_time"]["append"][3], dirty["by_time"]["append"][3])

    def test_return_and_switch_are_identical_until_return(self):
        a, b = t.study("return"), t.study("switch")
        for k in a["by_time"]:
            self.assertEqual(a["by_time"][k][:6], b["by_time"][k][:6])
        self.assertLess(a["blocks"]["post"]["gain"]["forget_alone"], 0)
        self.assertGreater(b["blocks"]["post"]["gain"]["forget_alone"], 0)

    def test_full_sequences_reproduce_prefix_scores(self):
        # Independent enumeration of displayed signs and realized outcomes.
        totals = [0.] * 9
        refs = {"A": [1, 2], "B": [1, 2]}
        for path in product((-1, 1), repeat=9):
            matched = sum(x == y for x, y in zip(path, (1,)*3+(-1,)*6))
            mass = 3**matched / 4**9
            counts = {k: list(v) for k, v in refs.items()}
            for j, x in enumerate(path):
                rec = counts[t.CUES[j]]
                totals[j] += mass * (rec[0]/rec[1] - (x == 1))**2
                rec[0] += x == 1
                rec[1] += 1
        for x, y in zip(totals, t.study()["by_time"]["by_context"]):
            self.assertAlmostEqual(x, y, places=12)

    def test_fifo_keeps_old_effects_but_removes_records(self):
        a = b = State("u")
        for j, x in enumerate((1, 1, 1, -1, -1)):
            a, _ = t._step(a, j, x, t.ARMS["both"])
            b, _ = t._step(b, j, x, t.ARMS["mask"])
        self.assertEqual([x.event.key for x in a.traces], ["e02", "e03", "e04"])
        self.assertEqual(len(b.traces), 5)
        self.assertNotEqual(a, t._recent(b, 3))

    def test_signed_rule_three_directions(self):
        e = Episode("u", "old", 0, 0, ("a",), 1)
        s = State("u").observe([e])
        def after(cue, sign):
            new = Episode("u", "z", 1, 1, (cue,), sign)
            return t._signed(s, new, False).traces[0].strength
        self.assertGreater(after("a", 1), .6)
        self.assertLess(after("a", -1), .6)
        self.assertEqual(after("z", -1), .6)
        self.assertEqual(s.traces[0].strength, .6)

    def test_joint_gain_is_not_the_rewrite_contribution(self):
        g = t.study()["blocks"]["post"]["gain"]
        self.assertAlmostEqual(g["forget_alone"], .03905, places=5)
        self.assertLess(g["rewrite_given_forget"], 0)
        self.assertGreater(g["joint"], 0)
        self.assertAlmostEqual(g["joint"], g["forget_alone"] + g["rewrite_given_forget"])
        self.assertAlmostEqual(g["interaction"], g["joint"]-g["forget_alone"]-g["rewrite_alone"])

    def test_original_rewrite_has_both_signs(self):
        stable = t.study("stable", .9)["blocks"]["post"]["gain"]
        shift = t.study("switch", .9)["blocks"]["post"]["gain"]
        self.assertGreater(stable["rewrite_alone"], 0)
        self.assertLess(shift["rewrite_alone"], 0)

    def test_cost_and_break_even(self):
        r = t.study("switch", .9)
        c = r["resources"]["signed_fifo"]
        self.assertEqual((c["scans"], c["retained"], c["eligible"]), (21, 3, 18))
        self.assertAlmostEqual(c["rewritten"], 13)
        self.assertEqual(r["resources"]["mask"]["scans"], 21)
        self.assertEqual(r["resources"]["mask"]["retained"], 8)
        def gain(price):
            loss = t.net(r, touch=price, write=price)["loss"]
            return loss["fifo"] - loss["signed_fifo"]
        self.assertGreater(gain(0), 0)
        self.assertAlmostEqual(gain(.0003978201632035147), 0)
        self.assertLess(gain(.0005), 0)

    def test_exploratory_transfer_and_negative_cells(self):
        rows = t.challenges()
        self.assertEqual(len({(v["cues"], v["world"], v["accuracy"]) for v in rows}), 18)
        self.assertNotIn(t.CUES, {v["cues"] for v in rows})
        r = t.compare(rows, "fifo", "signed_fifo")
        self.assertEqual(r["wins"], 14)
        self.assertLess(r["worst"], 0)
        self.assertAlmostEqual(r["mean_gain"], .01138706637)
        b = t.compare(rows, "blend_fifo", "blend_signed_fifo", "all")
        self.assertEqual(b["wins"], 16)
        self.assertLess(b["worst"], 0)

    def test_invalid_settings(self):
        for bad in ({"reliability": True}, {"world": "?"}, {"cues": "A"},
                    {"wrong": 1}, {"reliability": .4}, {"reliability": float("nan")}):
            with self.assertRaises(ValueError):
                t.study(**bad)
        with self.assertRaises(ValueError):
            t.net(t.study(), write=-.01)
        with self.assertRaises(ValueError):
            t.compare([], "a", "b")
