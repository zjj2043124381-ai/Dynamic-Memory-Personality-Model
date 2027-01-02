"""R62 side metadata survives bounded payload eviction."""
import json
import unittest

from research.round62 import fence as f, storage as s


def evict(store):
    for key in range(1024, 1536):
        store.write((key, 1, key, 0, 0))
    assert store.read(1, 7) is None


class FenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = f.report()
        cls.rows = {(r["extra"], r["method"], r["policy"]): r
                    for r in cls.report["rows"]}

    def test_reference_unchanged(self):
        self.assertEqual(len(self.rows), 18)
        self.assertEqual(json.loads(json.dumps(self.report)), f.report())
        for method in f.METHODS:
            for n in s.LOADS:
                answers = s._run(method, s.fixture(n))[0]
                row = self.rows[n, method, "none"]
                self.assertEqual(row["answer_sha256"], s._digest(answers))
                self.assertEqual(row["entries"], 0)

    def test_withdrawal_and_supersession_are_distinct(self):
        for method in f.METHODS:
            for n in (256, 4096):
                none, markers, full = (self.rows[n, method, p] for p in f.POLICIES)
                self.assertEqual(none["immediate_revoked"], 0)
                self.assertGreater(none["final"]["revoked_returned"], 0)
                self.assertEqual(markers["final"]["revoked_returned"], 0)
                self.assertEqual(markers["final"]["late_stale"], 16)
                self.assertEqual(full["final"]["revoked_returned"], 0)
                self.assertEqual(full["final"]["late_stale"], 0)
                self.assertEqual(full["final"]["missed"], 80)
                self.assertEqual(full["final"]["recall"], 0.)

    def test_metadata_budget(self):
        for (n, _, policy), row in self.rows.items():
            count = {"none": 0, "withdrawals": 16, "full": 112+n}[policy]
            self.assertEqual(row["entries"], count)
            self.assertEqual(row["packed_bytes"], 8*count)

    def test_retry_cannot_rehydrate_or_change_recency(self):
        for method in f.METHODS:
            state = f.Guarded(method, "full")
            original = (1, 1, 23, 0, 0)
            state.write(original)
            state.write((2, 1, 24, 0, 0))
            before = state.state.copy()
            state.write(original)
            self.assertEqual(before, state.state)
            self.assertEqual(state.read(1, 7), original[:3])
            evict(state)
            state.write(original)
            self.assertIsNone(state.read(1, 7))
            self.assertEqual(state.floor[1], 1)

    def test_reauthorize_after_explicit_withdrawal(self):
        for method in f.METHODS:
            for policy in ("withdrawals", "full"):
                state = f.Guarded(method, policy)
                state.write((1, 1, 23, 0, 0))
                state.write((1, 2, None, 0, 0))
                self.assertEqual(state.floor[1], -2)
                evict(state)
                state.write((1, 1, 23, 0, 0))
                self.assertIsNone(state.read(1, 9))
                state.write((1, 3, 44, 0, 0))
                state.write((1, 2, None, 0, 0))
                self.assertEqual(state.read(1, 9), (1, 3, 44))
                self.assertEqual(state.floor[1], 3 if policy == "full" else -2)
                state.write((1, 4, None, 0, 0))
                self.assertIsNone(state.read(1, 9))
                self.assertEqual(state.floor[1], -4)

    def test_pause_and_unknown(self):
        for method in f.METHODS:
            state = f.Guarded(method, "full")
            self.assertIsNone(state.read(1, 5))
            self.assertEqual(state.floor, {})
            state.write((1, 1, 33, 0, 0))
            state.write((1, 2, 77, 3, 5))
            state.write((1, 1, 33, 0, 0))
            self.assertIsNone(state.read(1, 4))
            self.assertEqual(state.read(1, 5), (1, 2, 77))

    def test_reject_invalid_revision_or_method(self):
        with self.assertRaises(ValueError):
            f.Guarded("scan", "full")
        with self.assertRaises(ValueError):
            f.Guarded("sparse", "unknown")
        state = f.Guarded("register", "full")
        for key, version in ((0, 0), (1, True), (-1, 1), (2**32, 2), (5, 2**31)):
            with self.assertRaises(ValueError):
                state.write((key, version, 10, 0, 0))
        self.assertEqual(state.packed(), b"")
