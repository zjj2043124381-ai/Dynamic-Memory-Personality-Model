"""Independent exact checks for the synthetic R63 reachability study."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import unittest

from research.round63 import reach as r


def enumerate_best(initial, events, delay):
    """Try every bit mask independently of the recursive hindsight solver."""
    best = initial
    for choices in product((0, 1), repeat=len(events)):
        gap, spent = initial, max(initial, 0)
        last = 0
        for i, (chosen, ok) in enumerate(zip(choices, events, strict=True), 1):
            if not chosen:
                continue
            if ok is None or i*2 <= last*2+delay or gap <= 0:
                break
            if gap+480202500 > 1500000000 or spent+480202500 > 3500000000:
                break
            gap += -419797500 if ok else 480202500
            spent += 0 if ok else 480202500
            last = i
        else:
            best = min(best, gap)
    return best


class ReachTest(unittest.TestCase):
    def test_loss_is_exact_and_fee_included(self):
        for p, d, y in product((250000, 500000), (450, -450, 600, 1200), (0, 1)):
            before = Fraction(p, 10**6)
            after = Fraction(p+d, 10**6)
            loss = ((after-y)**2-(before-y)**2)*10**12
            self.assertEqual(r.delta(p, d, y), loss+30000000)
        for invalid in ((0, -1, 1), (5, 0, 1), (0, 1, 2)):
            with self.assertRaises(ValueError):
                r.delta(*invalid)

    def test_two_steps_repair_and_first_dose(self):
        # Initial mistake at p=.5. The first dose alone may close the gate.
        events = (True, True)
        full, early = (r.delta(500000, d, 0) for d in (1200, 600))
        self.assertEqual(full+480202500, 1711642500)
        self.assertEqual(r.play(full, events, 1, "multi").actions, ())
        self.assertEqual(r.play(early, events, 1, "one").actions, ())
        self.assertEqual(r.play(early, events, 1, "multi").gap, -209235000)
        self.assertEqual(r.play(early, (True, None), 1, "multi").gap, 210562500)

    def test_no_refund_and_permissible_boundary(self):
        self.assertFalse(r.feasible(500*r.U, 3050*r.U))
        self.assertTrue(r.feasible(500*r.U, 2900*r.U))
        s, p = r.settle(500*r.U, 2900*r.U, True)
        self.assertEqual(p, 2900*r.U)
        self.assertTrue(r.feasible(s, p))
        self.assertFalse(r.feasible(*r.settle(500*r.U, p, False)))
        self.assertTrue(r.feasible(1019797500, 3019797500))
        self.assertFalse(r.feasible(1019797501, 3019797500))
        self.assertFalse(r.feasible(1019797500, 3019797501))

    def test_strict_feedback_and_missed_opportunities(self):
        x = 500*r.U
        self.assertEqual(r.play(x, (True, True), 1, "static").actions, (1, 2))
        # Feedback at the query date is unavailable. No current hit = no move.
        self.assertEqual(r.play(x, (True, True), 2, "static").actions, (2,))
        self.assertEqual(r.play(x, (None, True, True), 2, "static").actions, (2,))
        self.assertEqual(r.play(x, (True, None, None), 2, "static").actions, ())
        self.assertEqual(r.cell(1, 2, "noise")["no_ready"], 1)
        self.assertEqual(r.cell(3, 2, "stable")["no_ready_if_harmed"], 1/16)
        self.assertEqual(r.cell(3, 1, "stable")["no_hit"], 1/64)

    def test_current_correctness_and_future_events_do_not_affect_gate(self):
        # Known length, not realized future hits. Same quote with delayed
        # or prompt feedback once the same prefix has matured at slot 2.
        for y, z, delay in product((False, True), (None, True, False), (1, 2)):
            x = r.play(500*r.U, (None, y, z), delay, "multi")
            self.assertEqual(x.actions[0], 2)
            self.assertEqual(x.first_quote, Fraction(7, 10)**2*Fraction(3, 4))

    def test_quote_matches_direct_finite_tree(self):
        x = 500*r.U
        # Exactly two available correct attempts, without an intervening miss.
        total = Fraction()
        for future in product((None, False, True), repeat=2):
            for y in (True, False):
                path = r.play(x, (y, *future), 1, "static")
                if path.gap > 0:
                    continue
                mass = Fraction(7 if y else 3, 10)
                for z in future:
                    mass *= Fraction(10 if z is None else 21 if z else 9, 40)
                total += mass
        self.assertEqual(total, r.quote(x, x, 3))
        self.assertEqual(r.quote(x, x, 1), 0)
        self.assertEqual(r.quote(0, x, 0), 1)

    def test_oracle_and_feasible_policies(self):
        for gap, delay, ev in product((330360000, 630360000, 1231440000),
                                      (1, 2), product((None, False, True), repeat=3)):
            best = enumerate_best(gap, ev, delay)
            self.assertEqual(r.oracle(gap, ev, delay), best)
            for rule in r.RULES:
                path = r.play(gap, ev, delay, rule)
                self.assertGreaterEqual(path.gap, best)
                self.assertLessEqual(path.gap, r.CAP)
                self.assertLessEqual(path.spent, r.LIMIT)
        self.assertEqual(r.hindsight(), dict(online_repair=.36, oracle_repair=.648,
                                           online_mean=351.7022, oracle_mean=-164.95924))

    def test_matched_slots_and_invalid_reverse(self):
        x = 500*r.U
        for ev in product((True, False), repeat=4):
            actions = (1, 2, 3, 4)
            rev, invalid, fair = r.controls(x, ev, actions)
            gap = x + sum(-419797500 if ok else 480202500 for ok in ev)
            self.assertEqual(fair, x+120810000)
            self.assertEqual(rev+gap, 2*fair)
            if ev == (True,)*4:
                self.assertGreater(invalid, 0)
        with self.assertRaises(ValueError):
            r.controls(x, (None,), (1,))

    def test_harm_and_tail_can_disagree(self):
        self.assertEqual(r.tail({100*r.U: 1, 0: 29}), 100/1.5)
        stable = r.cell(3, 1, "stable")["arms"]
        altered = r.cell(3, 1, "reversal")["arms"]
        for row in (stable, altered):
            multi = row["early_multi"]
            self.assertLess(multi["harm"], row["early_stop"]["harm"])
            self.assertGreater(multi["worst5"], row["early_stop"]["worst5"])
            self.assertAlmostEqual(multi["fees"], 30+multi["matched_return_fee"])
        self.assertEqual(stable["early_multi"]["predicted"], stable["early_multi"]["actual"])
        self.assertGreater(altered["early_multi"]["predicted"], altered["early_multi"]["actual"])
        self.assertGreater(altered["early_multi"]["mean"], altered["early_stop"]["mean"])

    def test_release_and_table_integrity(self):
        data = r.report()
        self.assertEqual((data["status"], data["release"]), ("PARTIAL", "BLOCKED"))
        self.assertTrue(data["exploratory"] and data["synthetic"])
        table = r.matrix()
        self.assertEqual(set(table), set(data["cells"]) | set(data["strata"]))
        self.assertEqual(len(table), 12)
        raw = json.dumps(table, allow_nan=False, separators=(",", ":"), sort_keys=True)
        self.assertEqual(sha256(raw.encode()).hexdigest(), data["matrix_sha256"])
        json.dumps(data, allow_nan=False)
