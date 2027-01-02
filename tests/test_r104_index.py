"""R104 development-only deterministic tests. No clock runs."""
import copy
import unittest
from unittest.mock import patch
from research.round104 import engine as e, replay as r, meter as m


class ReaderTests(unittest.TestCase):
    def test_owner_separation_and_clock(self):
        reader = e.Reader("summary")
        for k, bit in ((1, 0), (2, 1)):
            for j in range(2):
                reader.store.commit(e.write(10*k+j, 1, k, 1, bit))
        self.assertEqual([reader.read((k, 1, 1, 1)) for k in (1, 2, 1)], [0, 1, 0])
        self.assertEqual(reader.read((1, 2, 1, 3)), -1)
        with self.assertRaises(ValueError):
            reader.read((1, 1, 1, 2))
        with self.assertRaises(ValueError):
            reader.read((True, 1, 1, 3))

    def test_zero_hop_and_clock_only_activation(self):
        reader = e.Reader("summary")
        for rid in (1, 2):
            reader.store.commit(e.write(rid, 1, 1, 1, 0, start=4, end=7))
        out = [reader.read((1, 1, 1, t)) for t in (1, 3, 4, 5, 7, 8)]
        self.assertEqual(out, [-1, -1, 0, 0, -1, -1])
        self.assertEqual(reader.store.work["time_miss"], 2)
        self.assertEqual(reader.store.work["memo_hits"], 3)

    def test_stale_backup_and_downstream_move(self):
        reader = e.Reader("summary")
        commit = reader.store.commit
        for k in (1, 2):
            commit(e.write(k, 1, 1, k, 0, dest=k+1))
        key = (1, 1, 1, 1)
        self.assertEqual(reader.read(key), -1)
        for j in (3, 4):
            commit(e.write(j, 1, 1, 3, 1))
        self.assertEqual(reader.read(key), 1)
        commit(e.write(4, 2, 1, 8, 1))
        self.assertEqual(reader.read(key), -1)
        commit(e.write(4, 3, 1, 3, 1))
        self.assertEqual(reader.read(key), 1)
        commit(("x", 4, 4))
        self.assertFalse(commit(e.write(4, 3, 1, 3, 1)))
        self.assertEqual(reader.read(key), -1)

    def test_unseen_eligible_witness(self):
        x = e.Reader("summary")
        for rid in (1, 2):
            x.store.commit(e.write(rid, 1, 1, 1, 0))
        for rid in (3, 4):
            x.store.commit(e.write(rid, 1, 1, 1, 1, start=5))
        self.assertEqual([x.read((1, 1, 1, t)) for t in (3, 5)], [0, -1])

    def test_bounded_fallback(self):
        x = e.Reader("summary")
        for rid in range(1, 18):
            x.store.commit(e.write(rid, 1, 1, 1, 1))
        self.assertEqual(x.read((1, 1, 1, 1)), -1)
        self.assertFalse(x.memo)
        x.store.commit(("x", 1, 2))
        self.assertEqual(x.read((1, 1, 1, 1)), 1)
        for j in range(2, 12):
            x.read((1, 1, j, 1))
        self.assertEqual(len(x.memo), 4)

    def test_a_new_alias_can_create_a_cycle(self):
        x = e.Reader("summary")
        x.store.commit(e.write(1, 1, 1, 1, 0, dest=2))
        for j in (2, 3):
            x.store.commit(e.write(j, 1, 1, 2, 1))
        self.assertEqual(x.read((1, 1, 1, 1)), 1)
        x.store.commit(e.write(4, 1, 1, 2, 0, dest=1))
        self.assertEqual(x.read((1, 1, 1, 1)), -1)

    def test_known_failures_and_harm(self):
        report = r.panel(e.DEV[:1], 1)
        for arm in ("summary", "index", "three", "scan"):
            self.assertEqual(report[arm]["counts"]["n"], 168)
            self.assertEqual(report[arm]["counts"]["released_after_withdrawal"], 0)
            self.assertFalse(report[arm]["mismatches"])
        self.assertGreater(report["index"]["counts"]["wrong"], 0)
        self.assertGreater(report["recent"]["counts"]["miss"], 0)
        self.assertGreater(report["first_key"]["counts"]["released_after_withdrawal"], 0)
        self.assertGreater(report["sticky"]["mismatches"]["repaired"], 0)
        self.assertEqual(set(report["revisions_only"]["mismatches"]),
                         {"activated", "expired", "reauthorized"})

    def test_long_reuse_opportunity(self):
        wire, tags = e.traffic(e.DEV[1], 16)
        short = e.traffic(e.DEV[1], 1)[0]
        out, work, _ = e.play(wire, "summary")
        orig, costs, _ = e.play(short, "summary")
        self.assertEqual(out, b"".join(bytes([v])*16 for v in orig))
        self.assertEqual(len(tags), len(out))
        self.assertEqual(work["queries"], costs["queries"])
        self.assertEqual(work["memo_hits"]-costs["memo_hits"], len(orig)*15)

    def test_predicate_guard(self):
        with self.assertRaises(ValueError):
            e.traffic(-1, 16)
        with self.assertRaises(ValueError):
            e.traffic(e.DEV[1], False)
        with self.assertRaises(ValueError):
            r.check(b"\0", b"\1")
        with self.assertRaises(ValueError):
            r.check(b"\0", b"\0", {"attempts": 1}, {})


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.lock = "a"*40
        self.info = m.design(self.lock, False)

    def test_rotation_only_no_registered_data(self):
        order = list(m.schedule(dict(self.info, trials=3)))
        self.assertEqual(len(order), 30)
        self.assertEqual([x["arm"] for x in order if not x["position"]],
                         ["summary", "summary", "scan", "scan", "recent", "recent"])
        self.assertEqual([x["serial"] for x in order], list(range(30)))

    def test_fixed_io_and_incomplete_observation(self):
        info = dict(self.info, loads=[1])
        expected = m.reference(m.wire(info, 1))
        self.assertEqual(expected["summary"]["outcome"], expected["scan"]["outcome"])
        self.assertNotEqual(expected["summary"]["outcome"], expected["recent"]["outcome"])
        self.assertEqual(len({r["source"] for r in expected.values()}), 1)
        jobs = [dict(x, **expected[x["arm"]], cpu_ns=0, elapsed_ns=7, peak_rss_bytes=None,
                     read_bytes=None, write_bytes=1, wall=dict.fromkeys(m.STAGES, 1))
                for x in m.schedule(info)]
        with patch.object(m, "reference", return_value=expected):
            bill = m.pack(info, m._environment(), jobs)
            self.assertFalse(bill["gates"]["1"]["complete"])
            self.assertIsNone(bill["gates"]["1"]["paired"])
            for k, value in (("serial", False), ("outcome", "bad"), ("elapsed_ns", 3),
                             ("trial", 1), ("cpu_ns", -1), ("operations", {})):
                bogus = copy.deepcopy(jobs)
                bogus[0][k] = value
                with self.assertRaises(ValueError):
                    m.pack(info, m._environment(), bogus)

    def test_guarded_design_and_binding(self):
        with self.assertRaises(ValueError):
            m.design("zz"*20, False)
        with self.assertRaises(ValueError):
            m.verify({"design": self.info}, "b"*40)
        with self.assertRaises(FileExistsError):
            m.measure(self.lock, __file__)
