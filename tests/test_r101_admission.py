"""R101 offline counterexamples. No formal packet is constructed here."""
from dataclasses import replace
from fractions import Fraction as Q
from itertools import product
import unittest

from research.round101 import engine as m, replay as r, study as s


def experiment(cells=(1, 3), weights=(1, 3), masks=(1, 1), delay=2):
    offers = []
    for j in range(12):
        c = cells[j] if j < len(cells) else 0
        offers.append(m.Offer(-1 if c & 2 else 1, 1, -1 if c & 1 else 1,
                              weights[j] if c else 1, masks[j] if c else 15, True, j))
    return m.Trial(tuple(offers), (1,)*12, tuple(o.access for o in offers),
                   (-1,)*12, (1,)*12, delay, False)


class Decision(unittest.TestCase):
    def test_locked_fit(self):
        self.assertEqual(s.check_fit(), ((157, 9), (51, 34), (5, 8), (2, 30)))

    def test_decision_threshold_and_ties(self):
        for pair in ((7, 3), (3, 7), (1, 1)):
            self.assertEqual(m.decide(pair), 0)
        for a, b in product(range(1, 13), repeat=2):
            self.assertEqual(m.decide((a, b)), r.expected_action((a, b)))
            self.assertEqual(m.decide((a, b)), -m.decide((b, a)))

    def test_enumerated_information_value(self):
        for counts in (*s.EXPECTED, (1, 1), (7, 3), (3, 7)):
            previous = Q(0)
            for acc in range(50, 101):
                actual = m.gain(counts, acc)
                self.assertEqual(actual, r.enum_gain(counts, acc))
                self.assertGreaterEqual(actual, previous)
                previous = actual
        self.assertEqual(m.gain((2, 30), 80), 0)
        self.assertGreater(m.gain((2, 30), 94), 0)
        with self.assertRaises(ValueError):
            m.gain((1, 1), 101)

    def test_delay_reverses_ranking(self):
        o = m.Offer(1, 1, -1, 1, 15, True, 0)
        self.assertEqual(m.benefit(o, (1, 1), "F", 2), Q(144, 5))
        self.assertEqual(m.benefit(o, (1, 1), "L", 2), Q(864, 25))
        self.assertEqual(m.benefit(o, (1, 1), "L", 3), Q(432, 25))

    def test_product_wastes_fast_exposure(self):
        t = experiment()
        def fast_key(name):
            ids, assignment = m.allocate(t.offers, s.EXPECTED, t.delay, name)
            return ids[assignment.index("F")]
        self.assertEqual(fast_key("route"), 0)
        self.assertEqual(fast_key("product"), 1)
        self.assertEqual(fast_key("swap"), 1)
        self.assertEqual(m.benefit(t.offers[1], s.EXPECTED[3], "F", 2), 0)

    def test_independent_replay_all_bit_signs(self):
        for cells in product((1, 2, 3), repeat=2):
            t = experiment(cells, (1, 3), (15, 12))
            for a, b in product((None, 1, -1), repeat=2):
                revised = replace(t, fast=(a,)*12, late=(b,)*12)
                for arm in ("route", "locked", "blind", "swap", "product", "copy"):
                    out = m.run(revised, s.EXPECTED, arm)
                    self.assertEqual(r.check(revised, s.EXPECTED, arm, out,
                                             m.account(revised, arm, out), m.evaluate(revised, out)), 48)


class Execution(unittest.TestCase):
    def test_chronological_and_unpaid_hidden(self):
        t = experiment((1, 1), (1, 1), (15, 15))
        calls = []
        def supplier(j, key, ch, stamp):
            calls.append((j, key, ch, stamp))
            return m.wire(t, key, ch, "route")
        out = m.policy(t.offers, s.EXPECTED, 2, "route", supplier)
        self.assertEqual([v[-1] for v in calls], [0, 2])
        changed = replace(t, late=(-1,)*12)
        alt = m.run(changed, s.EXPECTED, "route")
        self.assertEqual(out[2][:2], alt[2][:2])
        self.assertNotEqual(out[2][2:], alt[2][2:])
        hidden = replace(t, truth=(-1,)*12, actual=(0,)*12,
                         fast=t.fast[:2]+(None,)*10, late=t.late[:2]+(None,)*10)
        self.assertEqual(out, m.run(hidden, s.EXPECTED, "route"))

    def test_real_restore_and_locked_counterexample(self):
        t = experiment((1, 1), (1, 1), (15, 15))
        recovered = m.evaluate(t, m.run(t, s.EXPECTED, "route"))
        locked = m.evaluate(t, m.run(t, s.EXPECTED, "locked"))
        self.assertEqual(recovered[2]["resume"], 1)
        self.assertEqual(locked[2]["released"], 0)
        self.assertLess(recovered[0], locked[0])
        bad = replace(t, late=(-1,)*12)
        mistaken = m.evaluate(bad, m.run(bad, s.EXPECTED, "route"))
        self.assertGreater(mistaken[0], locked[0])
        self.assertEqual(mistaken[2]["false_release"], 1)

    def test_residual_after_release(self):
        t = experiment((1, 1), (1, 1), (15, 15))
        stale = replace(t, truth=(-1,)*12, late=(-1,)*12, actual=(3,)*12)
        out = m.run(stale, s.EXPECTED, "route")
        a = m.evaluate(stale, out)
        b = m.evaluate(replace(stale, actual=(15,)*12), out)
        self.assertEqual(a[2]["post_release_residual"], 2)
        self.assertEqual(a[2]["post_release_wrong"], 2)
        self.assertGreater(a[0], b[0])

    def test_duplicate_and_missing(self):
        t = experiment((1, 1), (1, 1), (15, 15))
        disguised = replace(t, copied=True)
        self.assertEqual(m.run(t, s.EXPECTED, "copy"), m.run(disguised, s.EXPECTED, "route"))
        empty = replace(t, fast=(None,)*12, late=(None,)*12)
        self.assertEqual(m.run(empty, s.EXPECTED, "route"), m.run(empty, s.EXPECTED, "prior"))
        self.assertEqual(m.account(empty, "route", m.run(empty, s.EXPECTED, "route"))["missing"], 2)

    def test_empty_and_singleton_schedules(self):
        for cells in ((), (1,), (3,)):
            t = experiment(cells)
            for arm in m.ARMS:
                result = m.run(t, s.EXPECTED, arm)
                bill = m.account(t, arm, result)
                self.assertEqual(bill["empty"], 2-len(cells))
                self.assertEqual(bill["bytes"], 146)
                self.assertEqual(bill["total"], 20480+4000*result[1].count("L"))
                r.check(t, s.EXPECTED, arm, result, bill, m.evaluate(t, result))

    def test_every_panel_and_corruption(self):
        for w in m.WORLDS:
            t = m.scene(101002, 0, w)
            for arm in m.ARMS:
                pred = m.run(t, s.EXPECTED, arm)
                bill = m.account(t, arm, pred)
                score = m.evaluate(t, pred)
                r.check(t, s.EXPECTED, arm, pred, bill, score)
                bill["total"] += 1
                with self.assertRaises(ValueError):
                    r.check(t, s.EXPECTED, arm, pred, bill, score)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            m.nominate((1,)*12)
        with self.assertRaises(ValueError):
            m.scene(101001, 0, "other")
        with self.assertRaises(ValueError):
            m.allocate(experiment().offers, s.EXPECTED, 2, "unknown")
        with self.assertRaises(ValueError):
            m.policy(experiment().offers, s.EXPECTED, 2, "route", lambda *a: 7)
        with self.assertRaises(ValueError):
            s.contrast([1, 2], [1, 2])
        with self.assertRaises(ValueError):
            s.run(False, True)

    def test_aggregate_and_pricing(self):
        out = s.report()
        self.assertEqual(out["n"], 24)
        self.assertEqual(out["checks"], 8*24*12*48)
        self.assertEqual((out["status"], out["release"]), ("PARTIAL", "BLOCKED"))
        for w in out["panels"].values():
            for arm in m.COMMON:
                self.assertEqual(w["arms"][arm]["bill"]["total"], 24*24480)
                self.assertEqual(w["arms"][arm]["bill"]["bytes"], 24*146)
            info = w["assumed_vs_realized"]
            for alt in ("blind", "product", "swap"):
                self.assertGreaterEqual(info["route"]["predicted"], info[alt]["predicted"])
        self.assertEqual(out["panels"]["missing"]["route_vs"]["free_prior"]["gap"], .0005)
