"""Synthetic paired benchmarks. Never launch a full worker from this suite."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("psutil"), "psutil is required for R48 price checks")
class PairTests(unittest.TestCase):
    @staticmethod
    def fake(bench):
        return {m: {a: [dict(trial=t, position=(i-4*t) % 9,
                             slot=bench.order("serve", t, (i-4*t) % 9).index(m),
                             state_bytes=0, cpu_ns=5, peak_rss_bytes=100,
                             payload_bytes=55, persisted_bytes=22, write_bytes=10,
                             read_bytes=10, elapsed_ns=1000) for t in range(3)]
                    for i, a in enumerate(bench.cache.ARMS)} for m in bench.MODES}

    def test_paired_rotations_and_reversals(self):
        from research.round48 import bench
        rows = self.fake(bench)
        self.assertTrue(bench.aggregate(rows, "serve")["savings"]["switch"]["strict"])
        for i in range(9):
            for t in range(3):
                self.assertEqual(bench.order("serve", t, i), bench.order("full", t, i)[::-1])
        rows["cache"]["switch"][2]["elapsed_ns"] += 1
        check = bench.aggregate(rows, "serve")
        self.assertFalse(check["savings"]["switch"]["strict"])
        self.assertEqual(check["savings"]["switch"]["fraction"], 0)
        self.assertFalse(check["cache"]["strict_cost"])

    def test_on_disk_benchmark_and_tampering(self):
        from hashlib import sha256
        import json
        from pathlib import Path
        from research.round48 import bench
        raw = Path(bench.__file__).with_suffix(".json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(sha256(raw).hexdigest(),
                         "8924c399e78ea6e907c84249996e5c31881900b4f95e64edef0a87bb147aa334")
        data = json.loads(raw)
        before = data["validation"]
        self.assertEqual(before["unique_topics"]+before["avoided_queries"], 608280)
        self.assertEqual(before["unique_topics"], 82731)
        bench.check(data, before)
        for key in ("payload_bytes", "persisted_bytes", "load_or_fit_cpu_ns"):
            corrupted = json.loads(raw)
            corrupted["serve"]["cache"]["arms"]["q"]["runs"][1][key] += 2**45
            with self.assertRaises(ValueError):
                bench.check(corrupted, before)

    def test_wrong_pairing_and_absent_data(self):
        from research.round48 import bench
        rows = self.fake(bench)
        with self.assertRaises(ValueError):
            bench.aggregate(rows, "full")
        rows["cache"]["q"][0]["read_bytes"] = 0
        check = bench.aggregate(rows, "serve")
        self.assertFalse(check["savings"]["q"]["strict"])
        self.assertIsNone(check["savings"]["q"]["fraction"])
