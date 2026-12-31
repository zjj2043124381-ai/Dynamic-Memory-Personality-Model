import json, subprocess, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from run_exp09 import Ledger, Event, q, run, rust_like_event_bytes

class TestExp09(unittest.TestCase):
    def test_roundtrip_hash(self):
        r = run(seed=20261231, n=250)
        self.assertTrue(r["roundtrip_equal"])
        self.assertEqual(r["status"], "PARTIAL")
    def test_replay_deterministic(self):
        a, b = run(seed=7, n=30), run(seed=7, n=30)
        self.assertEqual(a, b)
    def test_monotonic_ids(self):
        l = Ledger(); l.append(Event("e1","p","m",0.1,0.2))
        with self.assertRaises(ValueError): l.append(Event("e1","p","m",0.2,0.3))
    def test_nan_rejected(self):
        with self.assertRaises(ValueError): q(float("nan"))
    def test_fixed_contract(self):
        e={"event_id":"e0","person_id":"p0","memory_id":"m0","weight":0.5,"value":-0.25}
        self.assertEqual(len(rust_like_event_bytes(e)), 3+3+3+16)
    def test_json_report(self):
        r=run(seed=1,n=3)
        self.assertGreaterEqual(r["quantization_collisions"], 0)

if __name__ == "__main__": unittest.main()

