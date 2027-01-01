"""R48 cost checks on aggregate receipts and in-memory synthetic rows only."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from statistics import median
import unittest
from unittest.mock import patch

from dmpm.safe_strength import ARMS, GATE

ROOT = Path(__file__).resolve().parents[1] / "research" / "round48"
# Pin the recorded measurements independently of the recalculated charges.
# Repricing a fresh run does not reproduce the original OS counters.
RECEIPT = "a7c2d7ab37647e935e524edbb6aa977e48cd2df5fe65db807e161602b976621d"
CAPS = dict(elapsed_ns=120_000_000_000, peak_rss_bytes=512 << 20, write_bytes=64 << 20)
PAIR = ("switch", "archive")


class RecordedPricing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (ROOT / "budget.json").read_bytes().replace(b"\r\n", b"\n")
        cls.bill = json.loads(cls.raw)
        cls.results = json.loads((ROOT / "results.json").read_bytes())

    def test_record_and_scope(self):
        self.assertEqual(sha256(self.raw).hexdigest(), RECEIPT)
        b = self.bill
        self.assertEqual((b["status"], b["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(b["protocol"], self.results["lock"])
        self.assertEqual(set(b["scores"]), set(ARMS))
        self.assertEqual(b["scores"]["switch"], b["scores"]["archive"])
        self.assertEqual((len(ARMS), len(GATE)), (22, 11))
        self.assertFalse(self.results["all_numeric_checks"])
        s, m = self.results["storage"], b["manifest"]
        self.assertEqual(s["accounts"], sum(m["flow"][t] for t in "AB"))
        self.assertEqual(s["released"], sum(m["support"][t]["context"] for t in "AB"))
        self.assertEqual(s["targets"], sum(m["support"][t]["steps"] for t in "AB"))
        self.assertEqual(s["replayed_targets"], s["targets"])
        for key in ("first_target", "end"):
            self.assertEqual(s[key]["n"], s["accounts"])

    def test_all_rotations_and_independent_prices(self):
        seen = 0
        for name in ("serve", "full", "checkpoint"):
            save = name == "checkpoint"
            phase = self.bill[name]
            order = PAIR if save else ARMS
            self.assertEqual(set(phase["arms"]), set(order))
            if not save:
                self.assertEqual(phase["caps"], CAPS)
                self.assertTrue(phase["within_caps"])
            cpu, price = {}, {}
            for j, arm in enumerate(order):
                group = phase["arms"][arm]
                runs = group["runs"]
                self.assertEqual(len(runs), 3)
                prices = []
                for i, r in enumerate(runs):
                    seen += 1
                    slot = (j - i*(1 if save else 4)) % len(order)
                    self.assertEqual((r["trial"], r["position"]), (i, slot))
                    for field in (*CAPS, "cpu_ns", "read_bytes", "payload_bytes", "persisted_bytes"):
                        self.assertIs(type(r[field]), int)
                        self.assertGreater(r[field], 0)
                    for field, cap in CAPS.items():
                        self.assertLessEqual(r[field], cap)
                    # Windows may round a short fit or load down to zero CPU ticks.
                    self.assertLessEqual(0, r["load_or_fit_cpu_ns"])
                    self.assertLessEqual(r["load_or_fit_cpu_ns"], r["cpu_ns"])
                    units = r["elapsed_ns"]/1e9*(1+r["peak_rss_bytes"]/2**30)
                    units += r["write_bytes"]/2**30
                    self.assertEqual((r["complete"], r["violations"]), (True, []))
                    self.assertEqual(r["units"], units)
                    prices.append(units)
                cpu[arm] = median(r["cpu_ns"] for r in runs)
                price[arm] = prices
                self.assertEqual(group["median_cpu_ns"], cpu[arm])
                self.assertEqual(group["median_units"], median(prices))
            passed = {k: cpu["switch"] <= cpu[k] and
                      all(x <= y for x, y in zip(price["switch"], price[k], strict=True))
                      for k in (("archive",) if save else GATE)}
            if save:
                self.assertEqual(phase["compact_pass"], passed["archive"])
            else:
                self.assertEqual(phase["paired_cost_pass"], passed)
                self.assertEqual(phase["strict_cost"], all(passed.values()))
        self.assertEqual(seen, 138)

    def test_state_delimiters_and_score_sizes(self):
        s = self.results["storage"]
        sizes = {}
        for phase in ("serve", "full", "checkpoint"):
            for arm, group in self.bill[phase]["arms"].items():
                for r in group["runs"]:
                    kept = 0
                    if phase == "checkpoint":
                        key = "compact_bytes" if arm == "switch" else "archive_bytes"
                        kept = s["end"][key]+s["accounts"]  # one LF per row
                    self.assertEqual(r["state_bytes"], kept)
                    body = r["persisted_bytes"]-kept
                    self.assertGreater(body, 0)
                    self.assertEqual(body, sizes.setdefault(arm, body))
        self.assertEqual(sizes["switch"], sizes["archive"])


@unittest.skipUnless(find_spec("psutil") and find_spec("numpy"), "R48 meter dependencies")
class PricingControls(unittest.TestCase):
    def setUp(self):
        from research.round48 import cost, evaluate
        self.cost, self.evaluate = cost, evaluate

    @staticmethod
    def rows(arms):
        checkpoint = arms == PAIR
        return {a: [dict(trial=t, position=(j-t*(1 if checkpoint else 4)) % len(arms),
                         elapsed_ns=1_000_000_000, peak_rss_bytes=1024, write_bytes=512,
                         read_bytes=256, cpu_ns=100, load_or_fit_cpu_ns=0, state_bytes=0,
                         payload_bytes=20, persisted_bytes=5) for t in range(3)]
                for j, a in enumerate(arms)}

    def test_checkpoint_requires_every_bill_but_median_cpu(self):
        rows = self.rows(PAIR)
        runs = rows["switch"]
        def passed():
            return self.cost.checkpoint(rows)["compact_pass"]
        self.assertTrue(passed())
        runs[0]["cpu_ns"] += 1
        self.assertTrue(passed())
        runs[1]["cpu_ns"] += 1
        self.assertFalse(passed())
        runs[1]["cpu_ns"] -= 1
        runs[2]["elapsed_ns"] += 1
        self.assertFalse(passed())

    def test_incomplete_or_over_cap_reference_cannot_authorize_a_pass(self):
        for key, value in (("read_bytes", 0), ("cpu_ns", False), ("peak_rss_bytes", None),
                           *((k, cap+1) for k, cap in CAPS.items())):
            with self.subTest(key=key, value=value):
                rows = self.rows(PAIR)
                rows["archive"][2][key] = value
                report = self.cost.checkpoint(rows)
                self.assertFalse(report["compact_pass"])
                self.assertFalse(report["arms"]["archive"]["within_caps"])

    def test_in_memory_replay_rejects_changed_ledgers(self):
        c, ev = self.cost, self.evaluate
        scores = {a: b"[0.5]" for a in ARMS}
        state = dict(accounts=1, end=dict(compact_bytes=11, archive_bytes=51))
        summary = c.summarize(self.rows(ARMS), ARMS, GATE)
        saved = self.rows(PAIR)
        for arm, size in zip(PAIR, (12, 52), strict=True):
            for r in saved[arm]:
                r.update(state_bytes=size, persisted_bytes=size+5)
        report = dict(status="PARTIAL", release="BLOCKED", protocol=c.LOCK, manifest={},
                      model=c.digest(c.encode([.5])), scores={a: c.digest(b) for a, b in scores.items()},
                      serve=summary, full=deepcopy(summary), checkpoint=c.checkpoint(saved))
        with patch.object(ev, "validate", return_value={}), patch.object(ev, "Path") as path:
            sizes = {"test": 15, "fit": 5}
            path.return_value.__truediv__.side_effect = lambda k: self._file(sizes[k])
            ev.verify_budget(None, report, [.5], scores, state)
            for phase, key, value in (("serve", "elapsed_ns", 10), ("full", "position", 2),
                                      ("full", "load_or_fit_cpu_ns", 101),
                                      ("serve", "state_bytes", 1), ("full", "trial", False),
                                      ("checkpoint", "persisted_bytes", 16),
                                      ("checkpoint", "state_bytes", 11),
                                      ("checkpoint", "payload_bytes", 25),
                                      ("checkpoint", "units", .0001)):
                with self.subTest(phase=phase, field=key):
                    changed = deepcopy(report)
                    changed[phase]["arms"]["switch"]["runs"][0][key] = value
                    with self.assertRaises(ValueError):
                        ev.verify_budget(None, changed, [.5], scores, state)
            with self.assertRaises(ValueError):
                ev.verify_budget(None, report, [.5], dict(scores, archive=b"[0.4]"), state)

    @staticmethod
    def _file(n):
        from unittest.mock import Mock
        f = Mock()
        f.stat.return_value.st_size = n
        return f
