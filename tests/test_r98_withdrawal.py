"""Independent finite-state trace checks for the R98 SQLite replay."""
import unittest
from contextlib import closing
from fractions import Fraction as F
from itertools import permutations

from research.round98 import study as t


def oracle(order, routes, mode):
    """Reachability in a time-expanded graph, using sets rather than SQL."""
    active = {"A", "B"}
    result = []
    for clean, edge in zip(order, routes):
        active.discard(clean)
        result.append(tuple(int(s in active) for s in "ABCD"))
        blocked = mode == "fresh" or mode.startswith("fault_") and mode[6:] != edge
        if not blocked and edge[0] in active:
            active.add(edge[-1])
        result.append(tuple(int(s in active) for s in "ABCD"))
    return tuple(result)


class WithdrawalTests(unittest.TestCase):
    def test_old_case_not_new_data(self):
        for broadcast, totals in [(False, [F("9.5"), 9, F("14.5")]),
                                  (True, [F("8.5"), 8, F("12.5")])]:
            rows = [t.old_case(*params, single_notice=broadcast)
                    for params in ((0, True, False), (1, False, False), (1, False, True))]
            self.assertEqual([r["cost"] for r in rows], totals)
            self.assertEqual([r["slots"] for r in rows], [0, 1, 0])
            self.assertEqual([r["summaries"] for r in rows], [0, 2, 0])
        self.assertEqual(t.old_case(2), dict(cost=10, slots=1, summaries=2))
        with self.assertRaises(ValueError):
            t.old_case(1, invalidate_first=True)

    def test_every_schedule_and_lost_ack(self):
        count = 0
        with closing(t.connect()) as db:
            self.assertEqual(db.execute("PRAGMA database_list").fetchall()[0][2], "")
            for mode in t.MODES:
                for order in permutations("ABCD"):
                    for routes in permutations(("AC", "BC", "CD", "DA")):
                        got = t.run(db, order, routes, mode)
                        self.assertEqual(got, oracle(order, routes, mode))
                        self.assertEqual(t.charge(db), 96)
                        self.assertEqual(db.execute("SELECT count(*) FROM event").fetchone()[0], 8)
                        count += 1
        self.assertEqual(count, 4032)

    def test_every_failure_site_in_reinfecting_order(self):
        # C is repaired, then B's stale state reactivates it.
        order, route = "CADB", ("BC", "CD", "DA", "AC")
        with closing(t.connect()) as db:
            for mode in t.MODES:
                expected = oracle(order, route, mode)
                for step in range(8):
                    self.assertEqual(t.run(db, order, route, mode, fault=step), expected)
            self.assertEqual(oracle(order, route, "intent")[1][2], 1)
            self.assertEqual(oracle(order, route, "fresh")[1][2], 0)

    def test_rollback_restart_and_token_conflict(self):
        with closing(t.connect()) as db:
            t.reset(db)
            before = t.snapshot(db)
            with self.assertRaises(InterruptedError):
                t.commit(db, 0, "clean", "A", 0, fail=True)
            self.assertEqual(t.snapshot(db), before)
            self.assertEqual(t.charge(db), 0)
            self.assertFalse(db.in_transaction)
            self.assertTrue(t.commit(db, 0, "clean", "A", 0))
            self.assertFalse(t.commit(db, 0, "clean", "A", 0))
            with self.assertRaises(ValueError):
                t.commit(db, 0, "clean", "B", 0)
            self.assertEqual(t.charge(db), 19)
            self.assertFalse(db.in_transaction)
            self.assertTrue(t.commit(db, 1, "replay", "BC", 1))
            with self.assertRaises(ValueError):
                t.commit(db, 1, "replay", "BC", 0)
            self.assertEqual(t.charge(db), 24)

    def test_invalid_schedules(self):
        with closing(t.connect()) as db:
            for order, routes, mode in [("AABC", t.ROUTES, "fresh"),
                                        ("ABCD", ("AC",)*4, "intent"),
                                        ("ABCD", t.ROUTES, "not_visible")]:
                with self.assertRaises(ValueError):
                    t.run(db, order, routes, mode)

    def test_order_and_matched_error_margins(self):
        result = t.report()
        self.assertEqual(result["orders"]["intent"], result["orders"]["same_source"])
        self.assertEqual(result["totals"]["fresh"]["all"]["residual"], 0)
        self.assertEqual(result["totals"]["intent"]["all"]["unclean"], 254)
        self.assertEqual(result["totals"]["intent"]["forced_A"]["unclean"], 35)
        self.assertEqual(result["orders"]["intent"]["ABCD"]["unclean"], 1)
        self.assertEqual(result["orders"]["intent"]["CDAB"]["unclean"], 22)
        for arm, cases in (("all", (254, 240)), ("forced_A", (35, 24))):
            paired = result["equal_marginal"][arm]
            self.assertEqual(tuple(paired[k]["unclean"] for k in ("clustered", "one_bad")), cases)
            self.assertGreater(paired["clustered"]["residual"], paired["one_bad"]["residual"])
