from dataclasses import replace
from itertools import permutations
from math import nan
from unittest import TestCase

from dmpm.plasticity import (
    Episode, Rule, State, Trace, boundary_demo, demonstration, feedback_demo, order_demo, recovery_demo, replay,
)


class TestPlasticity(TestCase):
    def test_feedback_can_outlast_correction_without_requiring_weight_updates(self):
        out = feedback_demo()
        for mode, hits, actions, affected, remote in (
            ("full", 41, 104, 43, 13), ("append", 41, 106, 41, 0),
            ("direct", 38, 108, 40, 3), ("fixed", 40, 99, 41, 1)
        ):
            row = out[mode]
            self.assertEqual((row["pairs"], row["draws"]), (48, 3591))
            self.assertEqual((row["above_threshold"], row["changed_actions"]),
                             (hits, actions))
            self.assertEqual((row["affected_pairs"], row["remote_above_threshold"]),
                             (affected, remote))
            self.assertEqual((row["control_violations"], row["isolated_max"]), (0, 0.))
        full = out["full"]
        self.assertEqual(full["failures"], [12, 14, 18, 23, 30, 35, 36])
        self.assertAlmostEqual(full["mean_gap"], .1673580881441732)
        self.assertNotEqual(full["failures"], out["append"]["failures"])
        for mode, hits, remote in (("append", 43, 0), ("direct", 41, 3), ("fixed", 43, 3)):
            same = out[mode]["on_full_actions"]
            self.assertEqual((same["actor"], same["mode"]), ("full", mode))
            for key in ("pairs", "draws", "changed_actions", "affected_pairs", "issued_brier"):
                self.assertEqual(same[key], full[key])
            self.assertEqual((same["above_threshold"], same["remote_above_threshold"]),
                             (hits, remote))
            self.assertEqual((same["control_violations"], same["isolated_max"]), (0, 0.))
        self.assertEqual(out["append"]["on_full_actions"]["failures"], [12, 18, 30, 35, 36])
        # Equal clean states after correction do not erase past scoring losses.
        self.assertAlmostEqual(full["issued_brier"][0], .3097323720475623)
        self.assertAlmostEqual(full["issued_brier"][2], .32290036569897174)

    def test_order_changes_a_target_without_direct_cue_overlap(self):
        out = order_demo()
        for mode, expected in (("full", 1090), ("direct", 300), ("fixed", 1272),
                               ("append", 0)):
            result = out["counts"][mode]
            self.assertEqual(result["cells"], 2592)
            self.assertEqual(result["changed"], expected)
            self.assertEqual(result["indirect_cells"], 648)
            self.assertEqual(result["indirect_changed"], 118 if mode == "full" else 0)
        self.assertAlmostEqual(out["largest_indirect"]["gap"], .11262202150791789)

    def test_order_witness_by_replay_and_a_simultaneous_control(self):
        target = Episode("p", "t", 0, 0, ("A",), 1., .65)
        bridge = Episode("p", "h", 0, 0, ("A", "B"), 0., .95)
        x = Episode("p", "x", 0, 1, ("B",), -1.)
        y = Episode("p", "y", 0, 2, ("B", "C"), 1.)
        logs = ([target, bridge, x, y],
                [target, bridge, replace(x, available=2), replace(y, available=1)])
        for log, expected in zip(logs, (.4695604310764974, .35693840956857953)):
            result = replay("p", reversed(log), 2)
            self.assertAlmostEqual(next(t.strength for t in result.traces
                                        if t.event.key == "t"), expected)
            self.assertEqual(result, replay("p", log, 2))
        tied = [target, bridge, x, replace(y, available=1)]
        self.assertEqual(replay("p", tied, 2), replay("p", reversed(tied), 2))

    def setUp(self):
        self.anchor = Episode("p", "a", 0, 0, ("old",), 1, .9)
        self.link = Episode("p", "b", 0, 0, ("old", "new"), 0, .2)
        self.cue = Episode("p", "c", 1, 1, ("new",), -1)
        self.init = State("p").observe([self.anchor, self.link])

    def test_weak_trace_cannot_recover_even_when_the_common_cue_improves(self):
        result = boundary_demo()
        full = result["histories"]["full"]
        self.assertTrue(all(b["original"] < a["original"] for a, b in zip(full, full[1:])))
        self.assertGreater(full[-1]["common"], .94)
        self.assertAlmostEqual(full[-1]["original"], .034407, places=6)
        self.assertLess(full[-1]["unique"], result["histories"]["append"][-1]["unique"])
        self.assertGreater(result["histories"]["fixed"][-1]["original"], .25)
        self.assertGreater(result["histories"]["monotone"][-1]["original"], .25)

    def test_all_simultaneous_proposals_nonpositive_in_weak_region(self):
        for start in (0., .25, .3999999, .4):
            anchor = replace(self.anchor, initial=start)
            for mode in ("full", "direct"):
                rule = Rule(mode=mode)
                state = State("p").observe([anchor, self.link], rule)
                for day in range(1, 7):
                    events = [Episode("p", f"r{day}{k}", day, day, cue, sign)
                              for k, (cue, sign) in enumerate(((("old",), -1),
                                                                (("new",), 1),
                                                                (("Z",), 0)))]
                    before = state.traces[0].strength
                    for e in events:
                        self.assertLessEqual(state.changes(e, rule)[0].drive, 0.)
                    state = state.observe(events, rule)
                    self.assertLessEqual(state.traces[0].strength, before)

    def test_batch_pooling_is_continuous_at_zero_drive(self):
        low, high = boundary_demo()["simultaneous"]
        self.assertEqual(low["drives"][0], 0.)
        self.assertGreater(high["drives"][0], 0.)
        self.assertAlmostEqual(high["active"]-low["active"], .0462)
        self.assertAlmostEqual(low["magnitude"], .3076)
        self.assertLess(abs(high["magnitude"]-low["magnitude"]), 1e-15)
        combine = Rule()._pool
        self.assertEqual(combine([0., 0.]), 0.)
        self.assertEqual(combine([1e-290, 0.]), 1e-290)
        self.assertEqual(combine([.25, -.25, 0.]), 0.)
        for drives in permutations((.5, -.25, 0.)):
            self.assertEqual(combine(drives), .25)
        for d in (.1, 1e-4, 1e-9, 1e-12):
            self.assertLessEqual(abs(combine([.5, -d])-.5), d + 1e-15)
        with self.assertRaises(ValueError):
            Rule(batch_pool="unknown")

    def test_recovery_is_an_optional_and_order_dependent_route(self):
        out = recovery_demo()
        expected = (.25, 1769/8000, 43402619/116000000, 77261354856171/134038000000000)
        for value, ref in zip(out["sequential"], expected, strict=True):
            self.assertAlmostEqual(value, ref)
        self.assertLess(out["sequential"][1], .25)
        self.assertGreater(out["sequential"][3], .4)
        self.assertEqual(out["simultaneous"], out["sequential"][1])
        full, new, capped = [out["aligned"][k][-1] for k in ("full", "recovery", "no_rebound")]
        self.assertLess(full["original"], .06)
        self.assertLessEqual(capped["original"], .25)
        self.assertAlmostEqual(new["original"], .620444474, places=8)
        self.assertAlmostEqual(new["unique"], .658608424477, places=10)
        # The new path can amplify a contradicted source, a substantive failure.
        opposite = out["contrary"][-1]
        self.assertGreater(opposite["original"], new["original"])
        self.assertLess(opposite["common"], .1)

    def test_recovery_needs_direct_overlap_and_preexisting_links(self):
        rule = Rule(mode="recovery")
        old = replace(self.anchor, initial=.25)
        exact = replace(self.cue, cues=("old",), value=1)
        alone = State("p").observe([old])
        self.assertEqual(alone.changes(exact, rule), alone.changes(exact))
        for strength in (.29, .30):
            other = replace(old, key="other", initial=strength)
            state = State("p").observe([old, other])
            self.assertEqual(state.changes(exact, rule)[0].drive > 0, strength > 7/24)
        self.assertEqual(self.init.changes(self.cue, rule)[0], self.init.changes(self.cue)[0])
        noise = replace(self.cue, cues=("unrelated",))
        self.assertEqual(self.init.changes(noise, rule)[0].drive, 0.)
        # Withdraw one apparent corroboration. The result must match never seeing it.
        strong = replace(old, key="other", initial=.9)
        self.assertEqual(replay("p", [old, strong, exact], 1, rule, excluded={"other"}),
                         alone.observe([exact], rule))

    def test_matched_incoming_event(self):
        rows = demonstration()["cases"]
        self.assertEqual([c["before"] for c in rows], [.9] * 3)
        for actual, expected in zip(rows, (.90, .46, .9114583333333334)):
            self.assertAlmostEqual(actual["after"], expected)
        self.assertEqual(rows[0]["difference"], 0)
        self.assertLess(rows[1]["difference"], 0)
        self.assertGreater(rows[2]["difference"], 0)

    def test_not_an_attention_multiplier(self):
        before = self.init.read(("old",), 8)
        boosted = self.init.read(("old",), 8, cue="a", multiplier=5)
        self.assertGreater(boosted.probability, before.probability)
        self.assertEqual(before, self.init.read(("old",), 8))
        updated = self.init.observe([self.cue])
        self.assertLess(updated.read(("old",), 8).probability, before.probability)
        self.assertEqual(self.init.traces[0].strength, .9)
        self.assertEqual(updated.traces[0].event, self.anchor)

    def test_separate_target_and_history(self):
        self.assertEqual(self.init.changes(self.cue, Rule(mode="direct"))[0].after, .9)
        self.assertGreater(self.init.changes(self.cue, Rule(mode="monotone"))[0].after, .9)
        self.assertEqual(self.init.changes(self.cue, Rule(mode="append"))[0].after, .9)
        stronger = State("p").observe([self.anchor, replace(self.link, initial=.95)])
        self.assertEqual(self.init.changes(self.cue, Rule(mode="fixed"))[0],
                         stronger.changes(self.cue, Rule(mode="fixed"))[0])
        other = State("p").observe([replace(self.anchor, initial=.4), self.link])
        self.assertNotEqual(self.init.changes(self.cue)[0].activation,
                            other.changes(self.cue)[0].activation)

    def test_synchronous_and_unrelated(self):
        extra = replace(self.cue, key="d", cues=("else",))
        self.assertEqual(self.init.observe([extra]).traces[:2], self.init.traces)
        another = replace(self.cue, key="e", cues=("old",), value=1)
        snapshots = {self.init.observe(order) for order in permutations((self.cue, another, extra))}
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(next(iter(snapshots)).traces[:2],
                         self.init.observe([self.cue, another]).traces[:2])
        for trace in next(iter(snapshots)).traces:
            self.assertTrue(0 <= trace.strength <= 1)

    def test_person_and_availability_boundaries(self):
        delayed = replace(self.cue, available=9)
        foreign = replace(self.cue, owner="q")
        log = [delayed, foreign, self.link, self.anchor]
        self.assertEqual(replay("p", log, 8), self.init)
        self.assertEqual(replay("p", log, 9), self.init.observe([delayed]))
        self.assertEqual(replay("q", log, 9), State("q").observe([foreign]))
        with self.assertRaises(ValueError):
            self.init.observe([foreign])
        with self.assertRaises(ValueError):
            self.init.observe([delayed]).read(("old",), 8)

    def test_withdrawal_recomputes_other_traces(self):
        log = [self.anchor, self.link, self.cue]
        original = replay("p", log, 3)
        excluded = replay("p", log, 3, excluded=["b"])
        self.assertEqual(excluded, replay("p", [self.anchor, self.cue], 3))
        self.assertNotEqual(original.traces[0], excluded.traces[0])

    def test_input_contract(self):
        for changes in [dict(value=nan), dict(initial=True), dict(owner=" "),
                        dict(day=3, available=1), dict(cues=("x", "x")), dict(cues="raw")]:
            with self.assertRaises(ValueError):
                replace(self.cue, **changes)
        for kwargs in [dict(onset=.5),dict(bridge_scale=0),dict(mode="x"),dict(rate=1.1)]:
            with self.assertRaises(ValueError):
                Rule(**kwargs)
        for batch in [[], [self.cue] * 2, [self.cue, replace(self.cue, key="d", available=2)],
                      [self.anchor], [replace(self.anchor, available=5)]]:
            with self.assertRaises(ValueError):
                self.init.observe(batch)

    def test_knots_and_saturation(self):
        r = Rule()
        for x, y in [(0,0),(.2,0),(.45,-1),(.7,0),(.95,1),(1,1)]:
            self.assertAlmostEqual(r.response(x),y)
        for initial in (0, .5, 1):
            origin = State("p", (Trace(self.anchor, initial),))
            for mode in ("full", "append", "direct", "fixed", "monotone"):
                r = Rule(mode=mode, rate=1.0)
                after = origin.observe([replace(self.cue, cues=("old",))], r)
                self.assertEqual(after.traces[0].strength,
                                 origin.changes(replace(self.cue, cues=("old",)), r)[0].after)

    def test_only_selected_state_moves(self):
        full = self.init.observe([self.cue])
        frozen = self.init.observe([self.cue], Rule(mode="append"))
        restored = full.transplant(frozen, ["a"])
        self.assertEqual(restored.traces[0], frozen.traces[0])
        self.assertEqual(restored.traces[1:], full.traces[1:])
        self.assertEqual(full.transplant(frozen, ["a", "b"]), frozen)
        self.assertEqual(restored.transplant(full, ["a"]), full)
        other = self.init.observe([replace(self.cue, value=0)])
        for src, keys in [(other, ["a"]), (self.init, ["a"]), (frozen, ["x"]),
                          (frozen, []), (frozen, "a")]:
            with self.assertRaises(ValueError):
                full.transplant(src, keys)
        with self.assertRaises(ValueError):
            replay("p", [self.anchor], 9, excluded="a")

    def test_isolate_behavioral_contribution(self):
        a, b, c = demonstration()["cases"]
        self.assertEqual(a["target_effect"], 0)
        self.assertLess(b["target_effect"], 0)
        self.assertGreater(c["target_effect"], 0)
        self.assertNotEqual(b["target_effect"], b["difference"])

    def test_strength_weighted_marginals_and_pair_counts(self):
        from dmpm.plasticity import balanced_history
        from collections import Counter
        for w in (.4, .9):
            states = [balanced_history(w, k) for k in ("weak","strong","disconnected")]
            def summary(s):
                cues = [c for t in s.traces for c in t.event.cues]
                totals = [sum(t.strength for t in s.traces if c in t.event.cues)
                          for c in "ABCD"]
                return Counter(cues), sorted(t.strength for t in s.traces), totals
            for s in states[1:]:
                self.assertEqual(summary(states[0]), summary(s))
            self.assertEqual([t.event for t in states[0].traces if t.event.key=="target"],
                             [t.event for t in states[1].traces if t.event.key=="target"])
            self.assertEqual([t.event.cues for t in states[0].traces],
                             [t.event.cues for t in states[1].traces])

    def test_history_by_prior_and_matched_read_alternative(self):
        from dmpm.plasticity import factorial
        table = factorial()["studies"]
        cells = table["full"]["cells"]
        self.assertEqual([int(c["delta"]>0)-int(c["delta"]<0) for c in cells],
                         [0,-1,-1,0,-1,1])
        self.assertGreater(table["full"]["interaction"], 0)
        for mode in ("fixed","direct","append"):
            self.assertAlmostEqual(table[mode]["interaction"], 0)
        for result in table.values():
            self.assertEqual(result["matched_queries"], 72)
            self.assertLess(result["max_read_twin_error"], 1e-14)

    def test_second_event_separates_only_a_restricted_read_model(self):
        from dmpm.plasticity import factorial
        table = factorial()["studies"]
        for mode, result in table.items():
            for cell in result["cells"]:
                d = cell["second"]
                with self.subTest(mode=mode, w=cell["prior"], path=cell["condition"]):
                    self.assertAlmostEqual(d["written"] - d["restored"], d["gap"])
                    self.assertEqual(d["before_gap"], 0.)
                    self.assertEqual(d["bridge_reset_gap"], 0.)
                    self.assertLess(abs(d["extra_gain_gap"]), 1e-14)
                    self.assertEqual(d["controls"], dict(direct=0., fixed=0., append=0.))
                    if cell["condition"] == "disconnected" or mode in ("append", "direct", "fixed"):
                        self.assertEqual(d["gap"], 0.)
        gaps = [c["second"]["gap"] for c in table["full"]["cells"]]
        for got, want in zip(gaps, (0., -0.000046767, -0.000067016,
                                    0., -0.000114039, 0.000001470), strict=True):
            self.assertAlmostEqual(got, want, delta=6e-10)
        self.assertLess(max(map(abs, gaps)), 0.00012)

    def test_necessary_information_is_not_a_power_guarantee(self):
        from dmpm.plasticity import factorial
        results = factorial()["studies"]
        info = results["full"]["probe_budget"]
        self.assertEqual((info["power"], info["alpha"]), (.8, .05))
        self.assertAlmostEqual(info["max_kl_written"], 2.972545342e-8, delta=1e-16)
        self.assertAlmostEqual(info["max_kl_restored"], 2.972728003e-8, delta=1e-16)
        self.assertEqual(info["necessary_responses"], 64135004)
        for mode in ("direct", "fixed", "append"):
            self.assertIsNone(results[mode]["probe_budget"]["necessary_responses"])

    def test_novel_probe_transfers_a_threshold_crossing(self):
        from dmpm.plasticity import cue_transfer
        result = cue_transfer()
        w, r = result["written"], result["restored"]
        self.assertAlmostEqual(w["day1"], .336063011765)
        self.assertAlmostEqual(r["day1"], .58)
        self.assertLess(w["day7"], w["day1"])
        self.assertGreater(r["day7"], r["day1"])
        self.assertAlmostEqual(w["z"], .013402308626)
        self.assertAlmostEqual(r["z"], .992277670244)
        self.assertAlmostEqual(w["p"], .505225398250)
        self.assertAlmostEqual(r["p"], .747763069274)
        self.assertAlmostEqual(result["imitate_p"], w["p"])
        self.assertLess(result["imitate_gain"], .02)
        cut = cue_transfer(cut=True)
        self.assertEqual(cut["written"], cut["restored"])
        cold = cue_transfer(pulses=0)
        self.assertEqual(cold["written"]["p"], cold["restored"]["p"])

    def test_novel_probe_does_not_universally_identify_writeback(self):
        from dmpm.plasticity import cue_transfer
        for mode in ("direct", "append", "fixed"):
            case = cue_transfer(mode=mode)
            self.assertAlmostEqual(case["written"]["p"], case["restored"]["p"])
        for option in (dict(pulses=True), dict(pulses=11), dict(pulses=-1),
                       dict(bridge=.14), dict(bridge=.6)):
            with self.assertRaises(ValueError):
                cue_transfer(**option)

    def test_read_calibration_has_its_own_information_budget(self):
        from math import exp, log
        from dmpm.plasticity import transfer_demo

        bounds = transfer_demo()["read_calibration"]
        cap = bounds["per_response_kl_upper"]
        self.assertEqual(bounds["necessary_n"], 2065)
        self.assertLess(2064*cap, bounds["required_kl"])
        self.assertGreaterEqual(2065*cap, bounds["required_kl"])
        self.assertAlmostEqual(bounds["power_upper"], .2863075621)
        marker = State("p").observe([self.anchor])
        for day in (0, 7, 100):
            p = marker.read(("old",), day).probability
            for direction in (-1, 1):
                g = exp(direction*bounds["log_multiplier_gap"]/2)
                q = marker.read(("old",), day, cue="a", multiplier=g).probability
                kl = q*log(q/p) + (1-q)*log((1-q)/(1-p))
                self.assertGreater(kl, 0)
                self.assertLessEqual(kl, cap)

    def test_calibration_rules_and_pseudoreplication(self):
        from dmpm.plasticity import transfer_demo

        rows = transfer_demo()["calibration_examples"]
        # Independent binomial PMF/CDF sums evaluated at the integer cutoffs.
        checks = {"matched": (.0499776824588, .8000516464714),
                  "unequal_randomized": (.0499998429189, .8000056361448),
                  "triplicated": (.1720520309415, .6878039910006)}
        for name, (alpha, power) in checks.items():
            self.assertAlmostEqual(rows[name]["false_positive"], alpha, places=11)
            self.assertAlmostEqual(rows[name]["power"], power, places=11)
        for name in ("matched", "triplicated"):
            row = rows[name]
            self.assertEqual(row["independent_per_arm"]*row["copies"], 2919)

    def test_two_absolute_cutoffs_need_a_between_arm_check(self):
        from dmpm.plasticity import transfer_demo
        rows = transfer_demo()["fixed_parameter_decisions"]
        self.assertGreater(rows["direct"]["same_budget_single"], .99)
        self.assertAlmostEqual(rows["constant"]["paired"], .163549, places=5)
        self.assertAlmostEqual(rows["constant"]["paired_exact"], .017527, places=5)
        self.assertAlmostEqual(rows["full"]["paired_exact"], .980971, places=5)
        for row in rows.values():
            self.assertLessEqual(row["paired_exact"], row["paired"])
            if row["connected"] == row["cut"]:
                self.assertLessEqual(row["paired_exact"], .025)
