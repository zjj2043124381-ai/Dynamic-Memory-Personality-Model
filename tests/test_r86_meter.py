"""Receipt tests use invented counters. They never run a timed trial."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from dmpm.activation_cost import encode
from research.round86 import fixtures, meter, network


LOCK = "a"*40


def fictitious_receipt(body, arm):
    _, fingerprint, _ = meter._execute(body, arm)
    return dict(fingerprint, elapsed_ns=1000, cpu_ns=400, peak_rss_bytes=4096,
                read_bytes=10, write_bytes=5,
                phase_wall_ns=dict.fromkeys(network.STAGES, 50),
                phase_cpu_ns=dict.fromkeys(network.STAGES, 20))


class ReceiptTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(meter, "_spawn", side_effect=fictitious_receipt):
            cls.bill = meter.measure(LOCK)

    def test_full_shape_without_seed_material(self):
        # No actual trial, and no formal data generation.
        rows = list(meter._schedule({"trials": 3, "loads": list(fixtures.LOADS)}))
        self.assertEqual(len(rows), 99)
        self.assertEqual([r["serial"] for r in rows], list(range(99)))
        for trial in range(3):
            for load in fixtures.LOADS:
                block = [r for r in rows if r["trial"] == trial and r["load"] == load]
                self.assertEqual([r["position"] for r in block], list(range(11)))
                self.assertEqual(set(r["arm"] for r in block), set(network.ARMS))
                self.assertEqual(block[0]["arm"], network.ARMS[4*trial])

    def test_replay_no_cost_pass(self):
        with patch.object(meter, "_spawn", side_effect=AssertionError):
            self.assertTrue(meter.verify(self.bill, LOCK))
        self.assertEqual(self.bill["design"]["seeds"], [86001])
        self.assertIsNone(self.bill["gates"]["0"]["paired"])
        self.assertFalse(self.bill["strict_cost"])
        self.assertEqual(self.bill["release"], "BLOCKED")
        self.assertEqual(len({r["source"] for r in self.bill["runs"]}), 1)
        for entry in self.bill["runs"]:
            self.assertEqual(entry["calls"]["repeat"], 37)
            self.assertEqual(entry["visit"]["queries"], 148)
            self.assertEqual(entry["calls"]["withdraw"], 3)

    def test_tamper_even_with_recomputed_digest(self):
        for field, value in (("source", "0"*64), ("outcome", "0"*64),
                             ("position", 1), ("cpu_ns", True), ("elapsed_ns", 5),
                             ("phase_cpu_ns", {"probe": -1}),
                             ("visit", {}), ("maximum_final", {})):
            bad = deepcopy(self.bill)
            bad["runs"][0][field] = value
            del bad["receipt"]
            bad["receipt"] = meter._hash(encode(bad))
            with self.assertRaises(ValueError):
                meter.verify(bad, LOCK)
        with self.assertRaises(ValueError):
            meter.verify(self.bill, "b"*40)

    def test_malformed_schedule_and_no_overwrite(self):
        for kind in ("drop", "duplicate", "exchange"):
            bad = deepcopy(self.bill)
            runs = bad["runs"]
            if kind == "drop":
                runs.pop()
            elif kind == "duplicate":
                runs.append(runs[-1])
            else:
                runs[0], runs[1] = runs[1], runs[0]
            with self.assertRaises(ValueError):
                meter.verify(bad, LOCK)
        with patch.object(meter, "_spawn", side_effect=AssertionError):
            with self.assertRaises(FileExistsError):
                meter.measure(LOCK, Path(__file__))
            with self.assertRaises(ValueError):
                meter.measure(LOCK, fresh=True)
            with self.assertRaises(ValueError):
                meter.measure("not a revision")

    def test_missing_physical_cost_is_blocking(self):
        bad = deepcopy(self.bill)
        bad["runs"][0]["read_bytes"] = None
        rebuilt = meter._pack(bad["design"], bad["runs"], bad["environment"])
        self.assertFalse(rebuilt["gates"]["0"]["complete"])
        self.assertIsNone(rebuilt["gates"]["0"]["paired"])
        self.assertFalse(rebuilt["strict_cost"])
