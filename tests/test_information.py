import itertools
import math
import random
import unittest
from dataclasses import replace

from dmpm.information import (
    Gates, Preview, Signal, anticipate, crossed_design, feedback, intervention,
    axis_fit, missing_binary, receive, selection_examples, single_axis,
)
from dmpm.plasticity import Rule, State, balanced_history


class InformationTests(unittest.TestCase):
    def setUp(self):
        self.state = balanced_history(0.9, "weak")
        self.preview = Preview("demo", 1, ("A",), 0.8, 0.2)
        self.evidence = Signal("new", -1, 0.9)

    def test_no_future_signal_in_preview(self):
        f = anticipate(self.state, self.preview)
        for body in (None, self.evidence, Signal("other", 1, 0.55)):
            self.assertEqual(receive(self.state, self.preview, body).forecast, f)
        self.assertGreater(f.ask_positive_if_open, 0.5)

    def test_skip_neutral_and_same_origin_do_not_write(self):
        for body in (None, Signal("noise", -1, 0.5), Signal("target", 1, 0.9)):
            out = receive(self.state, self.preview, body)
            self.assertIs(out.next_state, self.state)
            self.assertEqual(out.posterior, out.forecast.prior)
        out = receive(self.state, self.preview, self.evidence)
        again = receive(out.next_state, replace(self.preview, day=2), self.evidence)
        self.assertIs(again.next_state, out.next_state)
        self.assertEqual(again.log_odds_change, 0.0)

    def test_utility_cost_and_question_do_not_decide_truth(self):
        a = receive(self.state, self.preview, self.evidence)
        changed = replace(self.preview, cost=0.9, question_advantage=-1.0)
        b = receive(self.state, changed, self.evidence)
        self.assertGreater(a.forecast.open_probability, b.forecast.open_probability)
        self.assertGreater(a.forecast.ask_positive_if_open, b.forecast.ask_positive_if_open)
        self.assertEqual(a.posterior, b.posterior)
        self.assertEqual(a.next_state, b.next_state)
        self.assertLess(a.posterior, a.forecast.prior)

    def test_memory_modulation_at_equal_likelihood_ratios(self):
        dis = receive(self.state, self.preview, self.evidence)
        con = receive(self.state, self.preview, replace(self.evidence, direction=1))
        self.assertGreater(con.log_odds_change, abs(dis.log_odds_change))
        self.assertAlmostEqual(con.log_odds_change - dis.log_odds_change, 1.5 * math.log(9))
        neutral = receive(State("demo"), self.preview, self.evidence)
        self.assertAlmostEqual(neutral.log_odds_change, -0.75 * math.log(9))

    def test_write_and_read_are_distinct(self):
        observed = feedback()
        a, b = observed["plastic"], observed["append"]
        self.assertEqual(a["initial_posterior"], b["initial_posterior"])
        self.assertAlmostEqual(a["old_strength"], 0.636)
        self.assertEqual(b["old_strength"], 0.9)
        self.assertEqual(observed["uninformative"], observed["skip"])
        for k in ("open_probability", "ask_positive_if_open", "log_odds_change"):
            self.assertNotEqual(a["later"][k], b["later"][k])
        off = receive(self.state, self.preview, self.evidence, rule=Rule(rate=0))
        self.assertEqual(len(off.next_state.traces), len(self.state.traces) + 1)

    def test_gates_are_separable_and_baseline_can_move(self):
        contrasts = intervention()["written_minus_restored"]
        for key, output in (("no_opening", "open_probability"),
                            ("no_question", "ask_positive_if_open"),
                            ("no_assimilation", "log_odds_change")):
            self.assertEqual(contrasts[key][output], 0.0)
            self.assertNotEqual(contrasts["full"][output], 0.0)
        self.assertNotEqual(contrasts["no_assimilation"]["posterior_given_body"], 0.0)

    def test_bad_inputs(self):
        for changes in (dict(day=0), dict(owner="different"), dict(cues=()),
                        dict(cost=float("inf")), dict(usefulness=-1),
                        dict(question_advantage=True)):
            with self.assertRaises(ValueError):
                anticipate(self.state, replace(self.preview, **changes))
        for changes in (dict(direction=True), dict(direction=0), dict(reliability=0.4),
                        dict(reliability=1), dict(reliability=float("nan"))):
            with self.assertRaises(ValueError):
                replace(self.evidence, **changes)
        with self.assertRaises(ValueError):
            Gates(question=1)


class CommonOrderTests(unittest.TestCase):
    def test_observed_conflict_can_disappear_or_appear(self):
        s = selection_examples()
        self.assertEqual(s["openers"]["exact_radius"], "1/5")
        self.assertTrue(s["all_assigned"]["feasible"])
        self.assertTrue(all(x["feasible"] for x in s["individuals"]))
        self.assertEqual(s["pooled"]["exact_radius"], "1/8")
        self.assertEqual(missing_binary(0, 0, 10), (0, 1))
        self.assertEqual(missing_binary(1, 2, 4), (0.25, 0.75))
        for args in ((0, 0, 0), (2, 1, 4), (1, 2, 1), (True, 2, 3)):
            with self.assertRaises(ValueError):
                missing_binary(*args)
        for bad in ([], [[(0, 1)]], [[(0.6, 0.2)] * 3], [[(-1, 0)] * 3]):
            with self.assertRaises(ValueError):
                axis_fit(bad)

    def test_decimal_boundary_is_closed(self):
        rows = ((0, 0, 0), (0.4, 0.3, 0), (0.2, 0.5, 0))
        self.assertFalse(single_axis(rows, 0.099999)["feasible"])
        self.assertTrue(single_axis(rows, 0.1)["feasible"])
        r = axis_fit([[(x, x) for x in row] for row in rows])
        self.assertEqual(r["exact_radius"], "1/10")

    def test_asymmetric_boxes_against_explicit_orders(self):
        rng = random.Random(523031)
        for t in range(64):
            rows = []
            for _ in range(4):
                row = []
                for _ in range(3):
                    x, y = rng.randrange(9) / 8, rng.randrange(9) / 8
                    row.append((min(x, y), max(x, y)) if t % 2 else (x, x))
                rows.append(row)
            fit = axis_fit(rows)
            r = fit["min_radius"]
            # Independent oracle: for a fixed order, the greatest earlier
            # lower minus later upper is at most twice the extra tolerance.
            def gap(i, j, signs):
                return max(a - d if s == "+" else c - b
                           for (a, b), (c, d), s in zip(rows[i], rows[j], signs))

            best = min(max(0.0, max(gap(i, j, signs) for i, j in
                                    itertools.combinations(order, 2)) / 2)
                       for order in itertools.permutations(range(4))
                       for signs in itertools.product("+-", repeat=3))
            self.assertEqual(r, best)
            self.assertEqual(sorted(fit["order"]), list(range(4)))
            for i, row in enumerate(rows):
                for (lo, hi), f in zip(row, fit["fitted"][i]):
                    self.assertTrue(0 <= f <= 1 and lo - r <= f <= hi + r)
            for j, sign in enumerate(fit["directions"]):
                col = [fit["fitted"][i][j] for i in fit["order"]]
                self.assertEqual(col, sorted(col, reverse=sign == "-"))
            self.assertEqual(len(fit["cycles_below"]), 4 if r else 0)
            for direction, cycle in fit["cycles_below"].items():
                self.assertEqual(cycle[0], cycle[-1])
                for i, j in zip(cycle, cycle[1:]):
                    self.assertGreaterEqual(gap(j, i, direction), 2 * r)

    def test_directions_and_tolerance(self):
        d = crossed_design()
        self.assertEqual(len(d["tolerance_005"]["cycles"]), 4)
        self.assertTrue(d["tolerance_020"]["feasible"])
        x = [(0, 1, 0.5), (1, 0, 0.5)]
        self.assertTrue(single_axis(x)["feasible"])
        self.assertTrue(single_axis([x[0], x[0]])["feasible"])
        for bad in ([], [(0, 1)], [(0, 1, -1)]):
            with self.assertRaises(ValueError):
                single_axis(bad)

    def test_graph_against_permutations_and_interval_fits(self):
        def valid(values, eps):
            for order in itertools.permutations(values):
                for signs in itertools.product((1, -1), repeat=3):
                    lo = [-1.0] * 3
                    for row in order:
                        for j, v in enumerate(row):
                            lo[j] = max(lo[j], v * signs[j] - eps)
                        if any(x > s * v + eps for x, s, v in zip(lo, signs, row)):
                            break
                    else:
                        return True
            return False

        rng = random.Random(506)
        for eps in (0, 0.125, 0.25):
            for _ in range(45):
                points = [[rng.randrange(9) / 8 for _ in range(3)] for _ in range(4)]
                self.assertEqual(single_axis(points, eps)["feasible"], valid(points, eps))
