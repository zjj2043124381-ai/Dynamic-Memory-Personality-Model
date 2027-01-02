"""R64 development-only fixtures. No sealed evaluation seed is scored."""
from collections import Counter
from itertools import count
import json
import unittest
from unittest.mock import patch

from research.round64 import open_set as m, open_cost as c


class OpenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = m.fixture(m.DEV[0], False)

    def test_profile_pairing_and_source_disjointness(self):
        a, b = self.plan, m.fixture(m.DEV[0], True)
        self.assertEqual(a.truth, b.truth)
        self.assertEqual(a.batches, b.batches)
        self.assertEqual(a.build, b.build)
        self.assertEqual(a.withdraw, b.withdraw)
        self.assertEqual(b.update[:len(a.update)], a.update)
        self.assertEqual(len(b.update)-len(a.update), 96)
        self.assertEqual(len(a.batches), 32)
        for block in a.truth:
            self.assertEqual(Counter(r[0] for r in block), Counter(m.GROUPS))
        other = m.fixture(m.DEV[1], False)
        self.assertTrue({e.key for e in a.build+a.update}.isdisjoint(
                        e.key for e in other.build+other.update))

    def test_repeated_information_no_evidentiary_gain(self):
        state = m.load(self.plan)
        for batch in self.plan.batches:
            dup = m.execute(state, batch, "duplicate")
            silent = m.execute(state, batch, "silent")
            self.assertEqual(sum(asked for _, asked, _ in dup), 3)
            self.assertEqual([r[0] for r in dup], [r[0] for r in silent])
            targeted = m.execute(state, batch, "targeted")
            self.assertEqual([r[1] for r in dup], [r[1] for r in targeted])
            self.assertEqual(sum(r[1] for r in m.execute(state, batch, "uniform")), 3)

    def test_sensor_access_only_after_allocation(self):
        state = m.load(self.plan)
        q, _, rank = self.plan.batches[0]
        class Channel:
            def __init__(self):
                self.calls = []
            def __getitem__(self, j):
                self.calls.append(j)
                return 0
        evidence = Channel()
        for arm in ("silent", "refuse", "duplicate"):
            m.execute(state, (q, evidence, rank), arm)
        self.assertEqual(evidence.calls, [])
        for arm in ("uniform", "targeted"):
            evidence = Channel()
            out = m.execute(state, (q, evidence, rank), arm)
            self.assertEqual(evidence.calls, [j for j, v in enumerate(out) if v[1]])
            self.assertEqual(len(evidence.calls), 3)

    def test_version_fence_cache_and_expiry(self):
        s = m.Archive()
        row = m.Record(10, 1, (0, 1, 2, 3, 4), 1, 3)
        s.write(row)
        hit = s.lookup(row.tags)
        self.assertEqual(s.read(hit), (10, 1))
        s.write(row)
        self.assertEqual(s.lookup(row.tags), hit)
        self.assertEqual(s.work["cache_hits"], 1)
        for revision, values in enumerate((dict(allowed=False), dict(until=m.NOW),
                                           dict(bit=None)), 2):
            s.write(row._replace(version=revision, **values))
            self.assertEqual(len(s.cache), 0)
            s.write(row)
            self.assertIsNone(s.read(hit, 3))
            self.assertIsNone(s.read(s.lookup(row.tags)))
        self.assertNotIn(row.key, s.bits)
        self.assertEqual(s.floor[row.key], -4)
        s.write(row._replace(version=5, bit=0))
        self.assertEqual(s.read(s.lookup(row.tags)), (10, 0))

    def test_no_payload_on_overflow(self):
        state = m.Archive()
        tags = (1, 2, 3, 4, 5)
        for i in range(12):
            state.write(m.Record(i, 1, tags, i % 2, i % 8))
        result = state.lookup(tags)
        self.assertTrue(result[1])
        self.assertIsNone(state.read(result, 2))
        self.assertEqual(state.work["heads"]+state.work["entries"], 8)
        self.assertEqual(state.work["reads"], 0)

    def test_context_does_not_distinguish_identical_twins(self):
        s = m.Archive()
        tags = (1, 2, 3, 4, 5)
        for i in range(2):
            s.write(m.Record(i, 1, tags, i, 7))
        hit = s.lookup(tags[:4]+(0,))
        self.assertFalse(hit[1])
        self.assertIsNone(s.read(hit, 7))
        s.write(m.Record(1, 2, tags, 1, 6))
        self.assertEqual(s.read(s.lookup(tags[:4]+(0,)), 7), (0, 0))

    def test_budget_counts_and_fractional_tail(self):
        self.assertEqual(m._tail([4, 2]+[0]*28), 10/3)
        x = m._panel([self.plan])
        self.assertEqual(json.loads(json.dumps(x)), x)
        self.assertEqual(x["arms"]["refuse"]["charged"], .25)
        for arm, row in x["arms"].items():
            self.assertEqual(row["paid"], 96 if arm in m.PAID else 0)
            self.assertEqual(row["useful"], 192)
            self.assertEqual(row["queries"], 384)
            self.assertEqual(row["misuse"]+row["correct"], row["uses"])
            self.assertEqual(row["net"], row["raw"]+20*row["paid"]+2*row["uses"])
            self.assertEqual(row["denied"], 0)
            w = row["work"]
            self.assertLessEqual(w.get("heads", 0)+w.get("entries", 0), 8*384)

    def test_clock_and_memory_receipts(self):
        with patch.object(c, "perf_counter_ns", count().__next__), \
             patch.object(c, "process_time_ns", lambda: 0):
            bill = c._measure(m.DEV[0])
        self.assertTrue(c._verify(json.loads(json.dumps(bill)), m.DEV[0]))
        self.assertEqual({r["digest"] for r in bill["memory"][1:]},
                         {bill["memory"][1]["digest"]})
        for pos in range(4):
            self.assertEqual(Counter((r["method"], r["slots"]) for r in bill["rows"][pos::4]),
                             Counter(c.VARIANTS))
        bill["memory"][0]["traced_peak"]["query"] = -1
        bill["receipt"] = c._digest({k: v for k, v in bill.items() if k != "receipt"})
        with self.assertRaises(ValueError):
            c._verify(bill, m.DEV[0])

    def test_independent_full_scan_of_decisions(self):
        # No archive/index methods in this oracle. Count triple matches across
        # all live records, then reconstruct rank, purchases and settlements.
        plan = self.plan
        latest = {}
        for block in plan[:3]:
            for event in block:
                if event.key not in latest or event.version > latest[event.key].version:
                    latest[event.key] = event
        live = [e for e in latest.values() if e.bit is not None]
        expected = []
        for (queries, evidence, rank), labels in zip(plan.batches, plan.truth, strict=True):
            pools, priorities = [], []
            for q in queries:
                choices, visits = [], 0
                for e in live:
                    a, b, c0, d, e0 = [x % 32 == y for x, y in zip(q, e.tags, strict=True)]
                    visits += (a and b and c0) + (a and d and e0) + (b and d and e0)
                    n = a + b + c0 + d + e0
                    if n >= 4:
                        choices.append((n, e))
                choices.sort(reverse=True)
                if visits > 5:
                    choices = []
                pools.append(choices)
                if not choices or not choices[0][1].allowed or choices[0][1].until <= 5:
                    priorities.append(3)
                elif len(choices) == 1:
                    priorities.append(2)
                else:
                    priorities.append(int(choices[0][0] != choices[1][0]))
            mask = sorted(range(12), key=lambda i: (priorities[i], rank[i]))[:3]
            charge = 3*20
            for i, choices in enumerate(pools):
                if i in mask:
                    choices = [v for v in choices if v[1].context == evidence[i]]
                if (not choices or not choices[0][1].allowed or choices[0][1].until <= 5 or
                        (len(choices) > 1 and choices[0][0] == choices[1][0])):
                    charge += 500
                else:
                    charge += 127 if choices[0][1].bit == labels[i][2] else 1127
            expected.append(charge)
        self.assertEqual(m._tally(plan, "targeted")[3], expected)
