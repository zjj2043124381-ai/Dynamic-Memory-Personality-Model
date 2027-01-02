"""Offline controls for R62 storage, with fake clocks and no participant data."""
from collections import Counter
from copy import deepcopy
from itertools import count
import json
import unittest
from unittest.mock import patch

from research.round62 import storage as s


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = s.report()
        cls.panel = {(r["extra"], r["method"]): r["quality"]
                     for r in cls.results["rows"]}

    def test_loads_and_replay(self):
        self.assertEqual(len(self.panel), 12)
        self.assertEqual(json.loads(json.dumps(self.results)), s.report())
        for n in s.LOADS:
            plan = s.fixture(n)
            self.assertEqual(tuple(plan), s.PHASES)
            self.assertEqual(len(plan["insert_a"]) + len(plan["insert_b"]), n)
            keys = {row[0] for row in plan["insert_a"] + plan["insert_b"]}
            self.assertEqual(len(keys), n)
            self.assertFalse(keys.intersection(s.KEYS))
            self.assertTrue(all(plan[p] == s.KEYS for p in s.READS))
        with self.assertRaises(ValueError):
            s.fixture(127)

    def test_exact_oracle(self):
        for n in s.LOADS:
            for name in ("scan", "hierarchical"):
                answers = s._run(name, s.fixture(n))[0]
                for phase, values in answers.items():
                    self.assertEqual(values, [s.expected(i, phase) for i in s.KEYS])
                self.assertEqual(answers["read"][33], (33, 2, 10033))
                self.assertIsNone(answers["early_read"][33])
                self.assertIsNone(answers["reread"][31])
                self.assertEqual(answers["reread"][55], (55, 2, 20055))
                self.assertEqual(answers["reread"][64], (64, 2, 20064))
                self.assertEqual(answers["read"][96], (96, 1, 10096))
                self.assertIsNone(answers["check_withdraw"][96])
                self.assertIsNone(answers["reread"][96])

    def test_version_first_no_fallback(self):
        for name in s.METHODS:
            state = s._new(name)
            v1 = (2, 1, 55, 0, 0)
            v2 = (2, 2, 19, 3, 5)
            s._write(name, state, [v1, v2, v1, v1])
            self.assertIsNone(s._read(name, state, 2, 3))
            self.assertEqual(s._read(name, state, 2, 5), (2, 2, 19))
            s._write(name, state, [(2, 3, None, 0, 0), v2])
            self.assertIsNone(s._read(name, state, 2, 6))

    def test_hash_collision_never_returns_another_source(self):
        other = next(k for k in range(1, 1000) if s._slot(k) == s._slot(0))
        state = s._new("sparse")
        s._write("sparse", state, [(0, 2, None, 0, 0), (other, 1, 1, 0, 0)])
        self.assertIsNone(s._read("sparse", state, 0, 6))
        self.assertEqual(s._read("sparse", state, other, 6), (other, 1, 1))

    def test_no_replayed_version_until_fence_eviction(self):
        for name in s.METHODS:
            self.assertEqual(self.panel[0, name]["reread"]["revoked_returned"], 0)
            for n in s.LOADS:
                self.assertEqual(self.panel[n, name]["check_withdraw"]["forbidden"], 0)
        for name in ("sparse", "register"):
            final = self.panel[4096, name]["reread"]
            self.assertEqual(final["revoked_returned"], 16)
            self.assertEqual(final["late_stale"], 16)
            self.assertEqual(final["missed"], 64)
            self.assertEqual(final["correct"], 0)
        self.assertEqual(self.panel[256, "sparse"]["reread"]["revoked_returned"], 12)

    def test_budget_is_bounded_but_refusal_is_not_recall(self):
        for name in ("sparse", "register"):
            state = s._new(name)
            for phase, data in s.fixture(4096).items():
                if phase not in s.READS:
                    s._write(name, state, data)
                    self.assertLessEqual(len(state), 128)
        for row in self.panel.values():
            for q in row.values():
                self.assertEqual(q["needed"], q["correct"] + q["missed"] + q["wrong"])
                self.assertEqual(128, q["needed"] + q["withheld"] + q["forbidden"])
                self.assertEqual(q["groups"]["absent"], {"withheld": 16})
                self.assertEqual(q["recall"], q["correct"] / q["needed"])

    def test_counterbalance(self):
        schedule = list(s._schedule())
        self.assertEqual(len(schedule), 48)
        for n in s.LOADS:
            per_load = [name for _, load, name in schedule if load == n]
            for pos in range(4):
                self.assertEqual(Counter(per_load[pos::4]), Counter(s.METHODS))

    def test_measurement_schema_and_tampering_with_fake_clock(self):
        # Exercise the real ledger paths without generating benchmark claims.
        with patch.object(s, "perf_counter_ns", count(100).__next__), \
             patch.object(s, "process_time_ns", lambda: 0):
            ledger = s.measure()
        self.assertTrue(s.verify(json.loads(json.dumps(ledger))))
        self.assertEqual(ledger["report"], self.results)
        self.assertEqual(ledger["measurements"][0]["ns"]["build"], [1, 0])
        broken = deepcopy(ledger)
        broken["retained"][0]["bytes"]["build"] += 1
        with self.assertRaisesRegex(ValueError, "receipt"):
            s.verify(broken)
        for mutation in (
            lambda t: t["measurements"].pop(),
            lambda t: t["measurements"].reverse(),
            lambda t: t["report"]["rows"].pop(),
            lambda t: t["measurements"][0]["ns"].pop("withdraw"),
            lambda t: t["measurements"][0]["ns"].update(read=[-1, 5]),
            lambda t: t["retained"][0]["bytes"].update(build=True),
        ):
            broken = deepcopy(ledger)
            mutation(broken)
            del broken["receipt_sha256"]
            broken["receipt_sha256"] = s._digest(broken)
            with self.assertRaises(ValueError):
                s.verify(broken)
