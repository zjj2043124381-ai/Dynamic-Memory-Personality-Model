"""Off-protocol fixtures for the unknown-key synthetic memory."""
from collections import Counter
from itertools import count
import json
import unittest
from unittest.mock import patch

from research.round63 import index as m, index_cost as meter


class UnknownKeyTests(unittest.TestCase):
    def test_shared_input_prefix_and_ids(self):
        a, b = m.fixture(42, 0), m.fixture(42, 256)
        self.assertEqual((a.build, a.queries, a.withdraw, a.truth),
                         (b.build, b.queries, b.withdraw, b.truth))
        self.assertEqual(a.update, b.update[:len(a.update)])
        self.assertEqual(Counter(t.kind for t in a.truth), {k: 16 for k in m.GROUPS})
        self.assertTrue(all(len(q) == 5 for q in a.queries))
        self.assertEqual(len({e.key for e in a.build}), len(a.build))
        initial = {e.key for e in a.build}
        noise = {e.key for e in b.update[len(a.update):]}
        self.assertTrue(initial.isdisjoint(noise))
        self.assertLess(min(noise), max(initial))
        self.assertGreater(max(noise), min(initial))

    def test_no_query_order_or_truth_access(self):
        plan = m.fixture(43, 16)
        for method in m.METHODS:
            state, first, uses = m._execute(method, plan)
            changed = plan._replace(truth=[], queries=plan.queries[::-1])
            _, second, back = m._execute(method, changed)
            self.assertEqual(first, second[::-1])
            self.assertEqual(uses, [u[::-1] for u in back])
            # Payload inversion cannot change ranking.
            state.bits = {k: 1-v for k, v in state.bits.items()}
            self.assertEqual(first, [state.lookup(q) for q in plan.queries])

    def test_synthetic_ambiguity_is_not_recoverable_from_hidden_ids(self):
        q = (7, 6, 5, 4, -1)
        x, y = (7, 6, 5, 4, 1), (7, 6, 5, 4, 2)
        state = m.Store("scan")
        state.write(m.Event(13, 1, x, 1))
        state.write(m.Event(2, 1, y, 0))
        top = state.lookup(q)
        self.assertEqual(top[0:4], (2, 1, 4, 4))
        self.assertIsNone(state.use(top, True))
        self.assertEqual(state.use(top, False), 0)
        # If a truncated candidate set hides one of two tied matches,
        # the same margin gate can confidently select the other.
        short = m.Store("recent")
        short.write(m.Event(13, 1, x, 1))
        for i in range(7):
            short.write(m.Event(30+i, 1, (0, 0, 0, 0, i), 1))
        short.write(m.Event(2, 1, y, 0))
        self.assertEqual(short.use(short.lookup(q), True), 0)

    def test_normalization_support_threshold_and_trust(self):
        state = m.Store("scan")
        tags = (1, 2, 3, 4, 5)
        state.write(m.Event(7, 1, tags, 1))
        self.assertEqual(state.lookup(tags), state.lookup(tuple(x+m.VOCAB for x in tags)))
        for q, predicted in (((1, 2, 3, -1, -1), 1), ((1, 2, 3, 0, -1), 1),
                             ((1, 2, 3, 0, 0), None), ((1, 2, -1, -1, -1), None)):
            self.assertEqual(state.use(state.lookup(q), True), predicted)
        state.write(m.Event(7, 2, tags, 1, trusted=False))
        top = state.lookup(tags)
        self.assertIsNone(state.use(top, True))
        self.assertEqual(state.use(top, True, trust=False), 1)
        self.assertEqual(state.use(top, False), 1)

    def test_authorization_and_stale_handles(self):
        for name in m.METHODS:
            state = m.Store(name)
            tags = (0, 1, 2, 3, 4)
            e = m.Event(21, 1, tags, 0)
            state.write(e)
            old = state.lookup(tags)
            state.write(e._replace(revision=2, allowed=False))
            for gate in (True, False):
                self.assertIsNone(state.use(old, gate))
                self.assertIsNone(state.use(state.lookup(tags), gate))
            state.write(e._replace(revision=3, active=False))
            self.assertIsNone(state.use(state.lookup(tags), False))
            state.write(e._replace(revision=4, bit=None))
            state.write(e)
            self.assertNotIn(21, state.bits)
            self.assertNotIn(21, state.lookup(tags)[5])
            state.write(e._replace(revision=5, bit=1))
            self.assertIsNone(state.use(old, False))
            self.assertEqual(state.use(state.lookup(tags), True), 1)

    def test_bounded_candidate_budget(self):
        plan = m.fixture(23, 256)
        for name in m.METHODS[1:]:
            _, found, uses = m._execute(name, plan)
            for choice in found:
                self.assertLessEqual(len(choice[5]), m.LIMIT)
                self.assertLessEqual(choice[6], m.LIMIT)
                self.assertEqual(len(set(choice[5])), len(choice[5]))
            self.assertTrue(all(a is None or a == b
                                for a, b in zip(uses[1], uses[0], strict=True)))

    def test_all_queries_in_denominator(self):
        x = m._report((17,), (0,))
        self.assertEqual((x["status"], x["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(len(x["rows"]), 8)
        self.assertEqual(json.loads(json.dumps(x)), x)
        for r in x["rows"]:
            self.assertEqual((r["queries"], r["target"], r["useful"]), (160, 96, 80))
            self.assertEqual(r["uses"] + r["refused"], 160)
            self.assertEqual(r["effective"] + r["misuse"], r["uses"])
            self.assertEqual(r["loss16"], 4*r["refused"] + r["used_loss16"])
            self.assertEqual(r["brier"], r["loss16"]/2560)
            self.assertEqual(r["used_loss16"], r["uses"] + 8*r["outcome_errors"])
            if r["gate"]:
                self.assertEqual(r["top"], r["gate_without_trust"]["top"])

    def test_rotation_and_mock_receipt(self):
        with patch.object(meter, "perf_counter_ns", count().__next__), \
             patch.object(meter, "process_time_ns", lambda: 0):
            bill = meter._measure(29, (0,))
        data = json.loads(json.dumps(bill, sort_keys=True))
        self.assertTrue(meter._verify(data, 29, (0,)))
        self.assertEqual(len(data["rows"]), 16)
        for pos in range(4):
            self.assertEqual(Counter(r["method"] for r in data["rows"][pos::4]),
                             Counter(m.METHODS))
        data["rows"][0]["answer"] = "wrong"
        data["receipt"] = m._digest({k: v for k, v in data.items() if k != "receipt"})
        with self.assertRaises(ValueError):
            meter._verify(data, 29, (0,))
