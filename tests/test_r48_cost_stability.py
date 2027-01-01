"""Compare *paired* R48 tariffs across batches without running a worker."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
import unittest


ROOT = Path(__file__).resolve().parents[1]/"research"/"round48"
SHARED = "switch person48 tuned step90 equal fixed90 q window adaptive".split()
LOCKED = SHARED[:6]+["raw", "global", "step_guard"]+SHARED[6:]
EXTRA = "hold48 exit48 full_signal anchor flat reserve0 reserve thin archive item".split()
PHASES = ("serve", "full")
THREE = {"equal", "fixed90", "adaptive"}


def prices(row):
    runs = row["runs"]
    cpu = median(r["cpu_ns"] for r in runs)
    bills = [r["elapsed_ns"]/1e9*(1+r["peak_rss_bytes"]/2**30)
             + r["write_bytes"]/2**30 for r in runs]
    return cpu, bills


def passes(left, right):
    cpu, bills = prices(left)
    limit, caps = prices(right)
    return cpu <= limit and all(x <= y for x, y in zip(bills, caps, strict=True))


class CostStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.primary, cls.pairs, cls.extra = (
            json.loads((ROOT/(name+".json")).read_bytes())
            for name in ("budget", "bench", "consensus_budget"))

    def test_same_predictions_and_packet_before_pairing(self):
        receipt = sha256((ROOT/"budget.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        v = self.pairs["validation"]
        self.assertEqual(v, self.extra["validation"])
        self.assertEqual((v["receipt"], v["model"]), (receipt, self.primary["model"]))
        self.assertEqual(v["scores"], {a: self.primary["scores"][a] for a in SHARED})
        self.assertEqual(set(self.extra["scores"]), set(SHARED) | {"consensus"})
        self.assertEqual({a: self.extra["scores"][a] for a in SHARED}, v["scores"])

    def test_gates_use_only_their_own_phase_and_implementation(self):
        for phase in PHASES:
            pair = self.pairs[phase]
            for batch, table, order, expected in (
                ("primary", self.primary[phase], LOCKED, THREE),
                ("native", pair["native"], SHARED, {"adaptive"} if phase == "serve" else THREE),
                ("cached", pair["cache"], SHARED, THREE),
                ("consensus", self.extra[phase], ["consensus"]+SHARED, THREE),
            ):
                with self.subTest(phase=phase, batch=batch):
                    arms = table["arms"]
                    actual_order = order+EXTRA if batch == "primary" else order
                    self.assertEqual(set(arms), set(actual_order))
                    self.assertTrue(table["within_caps"])
                    for j, name in enumerate(actual_order):
                        row = arms[name]
                        self.assertTrue(all(r["complete"] and not r["violations"] for r in row["runs"]))
                        cpu, fees = prices(row)
                        self.assertEqual((cpu, median(fees)), (row["median_cpu_ns"], row["median_units"]))
                        self.assertEqual(fees, [r["units"] for r in row["runs"]])
                        self.assertEqual([(r["trial"], r["position"]) for r in row["runs"]],
                                         [(t, (j-4*t) % len(arms)) for t in range(3)])
                    wins = {n: passes(arms[order[0]], arms[n]) for n in order[1:]}
                    self.assertEqual(wins, table["paired_cost_pass"])
                    self.assertEqual({n for n, ok in wins.items() if ok}, expected)
                    self.assertFalse(table["strict_cost"])

    def test_median_or_borrowed_bills_would_mask_a_real_failure(self):
        native = self.pairs["serve"]["native"]["arms"]
        old = self.primary["serve"]["arms"]
        cpu, fees = prices(native["switch"])
        for name in ("equal", "fixed90"):
            limit, caps = prices(native[name])
            self.assertLess(cpu, limit)
            self.assertLess(median(fees), median(caps))
            self.assertEqual([i for i in range(3) if fees[i] > caps[i]], [1])
            self.assertFalse(passes(native["switch"], native[name]))
            # Invalid comparison deliberately shown as a counterexample.
            self.assertTrue(passes(native["switch"], old[name]))

    def test_incomplete_win_over_tuned_cannot_pass(self):
        cached = self.pairs["full"]["cache"]["arms"]
        cpu, fees = prices(cached["switch"])
        limit, caps = prices(cached["tuned"])
        self.assertEqual([x <= y for x, y in zip(fees, caps, strict=True)], [True, False, True])
        self.assertGreater(cpu, limit)
        self.assertFalse(passes(cached["switch"], cached["tuned"]))

    def test_cache_savings_compare_like_for_like_not_against_switch(self):
        for phase in PHASES:
            pair = self.pairs[phase]
            improved = set()
            for name in SHARED:
                old, new = (pair[mode]["arms"][name] for mode in ("native", "cache"))
                for a, b in zip(old["runs"], new["runs"], strict=True):
                    self.assertEqual({a["slot"], b["slot"]}, {0, 1})
                    for key in ("trial", "position", "payload_bytes", "persisted_bytes"):
                        self.assertEqual(a[key], b[key])
                rate = 1-median(prices(new)[1])/median(prices(old)[1])
                strict = passes(new, old)
                self.assertEqual(pair["savings"][name], dict(fraction=rate, strict=strict))
                if strict:
                    improved.add(name)
            self.assertEqual(improved, {"switch", "person48", "tuned", "adaptive"})
            self.assertLess(pair["savings"]["step90"]["fraction"], 0)
