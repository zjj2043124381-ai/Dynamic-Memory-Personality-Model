"""Development-only tests. No measurement subprocess in the test suite."""
import copy
from fractions import Fraction
import unittest
from unittest.mock import patch

from research.round106 import engine as e, replay as r, meter as m


class AdmissionTests(unittest.TestCase):
    def test_development_scenarios(self):
        results = {k: r.one(e.DEV[0], k) for k in e.LOADS}
        cold, hot = (results[k]["operations"] for k in ("cold", "hot"))
        self.assertLess(cold["route"]["memo_writes"], cold["always"]["memo_writes"])
        self.assertGreater(hot["route"]["memo_hits"], hot["twice"]["memo_hits"])
        self.assertGreater(results["shift"]["would_release"], 0)
        self.assertGreater(results["shift"]["operations"]["route"]["stale_penalty"], 0)
        self.assertLess(results["shift"]["route"]["3"]["hits"], 10)
        self.assertGreater(results["shift"]["route"]["6"]["hits"], 0)

    def test_current_query_only(self):
        q = ("q", 1, 1, 1, 1)
        wire = ([e.write(i, 1, 1, 1, 1) for i in (1, 2)], [q, q])
        a = [q, q, ("x", 1, 2), q, q]
        b = [q, q, q, q]
        for arm in e.ARMS:
            self.assertEqual(e.play(wire, arm)[0], bytes([2, 2]))
            self.assertEqual(e.play((wire[0], a), arm)[0], bytes([2, 2, 0, 0]))
            self.assertEqual(e.play((wire[0], b), arm)[0], bytes([2]*4))
            self.assertEqual(e.play((wire[0], a), arm)[1]["merged"], 0 if arm == "raw" else 2)

    def test_negative_and_degenerate_keys(self):
        s = e.Service("route")
        for t in range(1, 12):
            self.assertEqual(s.read((1, 1, 1, t)), -1)
        for i in (1, 2):
            s.edit(e.write(i, 1, 1, 1, 0, start=14, end=16))
        self.assertEqual([s.read((1, 1, 1, t)) for t in (12, 13, 14, 15, 16)],
                         [-1, -1, 0, 0, -1])
        with self.assertRaises(ValueError):
            s.read((1, 1, 1, 15))

    def test_coalesced_readers_cannot_turn_on_route(self):
        s = e.Service("route")
        for _ in range(50):
            s.read((1, 1, 1, 1))
        self.assertFalse(s.active)
        self.assertEqual(s.merged, 49)
        s.read((1, 1, 1, 2))
        self.assertFalse(s.active)
        s.read((1, 1, 1, 3))
        self.assertTrue(s.active)
        for t in range(4, 11):
            s.read((t, 1, 1, t))
        self.assertFalse(s.active)
        self.assertEqual((s.entries, s.exits), (1, 1))

    def test_activation_is_not_mandatory(self):
        s = e.Service("route")
        for t in range(1, 70):
            s.read((1+t%5, 1, 1, t))
        self.assertEqual(s.entries, 0)
        self.assertEqual(s.store.work["queries"], 69)
        self.assertFalse(s.reader.memo)

    def test_no_coalescing_across_edit_or_owner(self):
        s = e.Service("route")
        for j in (1, 2):
            s.edit(e.write(j, 1, 1, 1, 1))
        self.assertEqual(s.read((1, 1, 1, 1)), 1)
        self.assertEqual(s.read((2, 1, 1, 1)), -1)
        s.edit(("x", 2, 2))
        s.edit(e.write(2, 1, 1, 1, 1))
        self.assertEqual(s.read((1, 1, 1, 1)), -1)
        self.assertEqual(s.merged, 0)

    def test_no_future_or_mode_on_wire(self):
        for mode in e.LOADS:
            build, edits = e.fixture(e.DEV[1], mode)
            self.assertTrue(all(len(x) == {"q": 5, "x": 3, "w": 12}[x[0]] for x in build+edits))
            prefix = edits[:100]
            start = [e.play((build, prefix), a)[0] for a in e.ARMS]
            self.assertTrue(all(x == start[0] for x in start))
            stop = [e.play((build, edits), a)[0][:len(start[0])] for a in e.ARMS]
            self.assertEqual(start, stop)
        with self.assertRaises(ValueError):
            e.fixture(e.DEV[0], "unknown")

    def test_second_route_scorer(self):
        for mode in e.LOADS:
            wire = e.fixture(e.DEV[2], mode)
            out, counts = r.route_audit(wire)
            canonical, ops = e.play(wire, "route")
            self.assertEqual(canonical, out)
            for k in counts:
                self.assertEqual(ops.get(k), counts[k])

    def test_blind_prefix_lower_bound(self):
        for a in range(1, 10):
            for g in range(1, 10):
                p, v = e.regret_bound(a, g)
                self.assertEqual(p*a, (1-p)*g)
                self.assertEqual(v, min(max(Fraction(k, a+g)*a, (1-Fraction(k, a+g))*g)
                                        for k in range(a+g+1)))
                self.assertLess(v, min(a, g))
        with self.assertRaises(ValueError):
            e.regret_bound(0, 2)


class BillingTests(unittest.TestCase):
    def setUp(self):
        self.lock = "a"*40
        self.info = m.design(self.lock, False)

    def test_rotation(self):
        order = list(m.schedule(dict(self.info, trials=3)))
        self.assertEqual(len(order), 45)
        for row in order:
            self.assertEqual(row["position"], (e.ARMS.index(row["arm"])-4*row["trial"])%5)
        self.assertEqual([x["serial"] for x in order], list(range(45)))
        self.assertEqual([r["load"] for r in order[::15]], list(e.LOADS))

    def test_practical_margin_does_not_relax_paired_gate(self):
        rows = {a: [dict(cpu_ns=1, elapsed_ns=105 if a == "route" else 100,
                         peak_rss_bytes=4096, payload_bytes=1, persisted_bytes=1,
                         write_bytes=1, read_bytes=1, trial=i, wall={"lookup": 10},
                         position=(e.ARMS.index(a)-4*i)%len(e.ARMS))
                    for i in range(3)] for a in e.ARMS}
        self.assertTrue(m.admission_gates("cold", rows)["practical"])
        self.assertFalse(m.admission_gates("cold", rows)["paired"]["index"])
        self.assertFalse(m.admission_gates("hot", rows)["practical"])
        rows["raw"][0]["cpu_ns"] = 0
        self.assertIsNone(m.admission_gates("cold", rows)["practical"])

    def test_receipt_tampering(self):
        info = dict(self.info, loads=["shift"])
        expected = m.reference(m.wire(info, "shift"))
        self.assertEqual(len({v["outcome"] for v in expected.values()}), 1)
        self.assertEqual(len({v["source"] for v in expected.values()}), 1)
        jobs = [dict(x, **expected[x["arm"]], elapsed_ns=8, cpu_ns=1,
                     peak_rss_bytes=1, read_bytes=1, write_bytes=1,
                     wall=dict.fromkeys(m.STAGES, 1)) for x in m.schedule(info)]
        with patch.object(m, "reference", return_value=expected):
            self.assertTrue(m.pack(info, m._environment(), jobs)["gates"]["shift"]["complete"])
            for name, wrong in (("serial", False), ("operations", {}), ("outcome", ""),
                                ("load", "hot"), ("elapsed_ns", 1), ("position", 3)):
                other = copy.deepcopy(jobs)
                other[0][name] = wrong
                with self.assertRaises(ValueError):
                    m.pack(info, m._environment(), other)

    def test_receipt_guards(self):
        with self.assertRaises(ValueError):
            m.verify({"design": self.info}, "b"*40)
        with self.assertRaises(FileExistsError):
            m.measure(self.lock, __file__)
