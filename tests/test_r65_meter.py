"""Synthetic 54-worker R65 tariff and input-binding regressions."""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode

if find_spec("psutil") is None:
    raise SkipTest("R50 meter requires psutil")

from research.round65 import meter


ARMS = ("fast", "base", "distill", "hard", "logit", "window", "ema", "equal", "dynamic_q")
STUB = SimpleNamespace(ARMS=ARMS, REG="6"*40, subset=lambda model, arm: model[arm])


def packet(root, stage):
    folder = root/stage
    folder.mkdir()
    data = encode([stage, "synthetic"])
    meta = dict(stage=stage, counts=dict(scored=2), sha256=digest(data))
    (folder/"blocks").write_bytes(data)
    (folder/"manifest").write_bytes(encode(meta))
    return meta


class MeterTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = root = Path(folder.name)
        self.test, self.out = root/"test", root/"bill"
        self.model = {a: [i, a] for i, a in enumerate(ARMS)}
        self.lock = dict(status="PARTIAL", release="BLOCKED", protocol=STUB.REG,
                         models={"1": self.model}, development=packet(root, "dev"))
        self.meta = packet(root, "test")
        self.scores = {a: [.125, .25] for a in ARMS}
        self.calls, self.changes = [], {}

    def worker(self, module, root, phase, arm, target, meta, model, scores):
        self.assertEqual((module, root), ("research.round65.engine", self.test))
        self.assertEqual(meta, {"hashes": {"test": self.meta["sha256"]}})
        params = encode(self.model[arm])
        self.assertEqual(model, digest(params))
        payload = (root/"blocks").stat().st_size
        if phase == "serve":
            self.assertEqual(target.with_name("params").read_bytes(), params)
            payload += len(params)
        else:
            payload += (self.root/"dev"/"blocks").stat().st_size
        body = encode(self.scores[arm])
        scores[arm] = digest(body)
        trial = len(self.calls)//9 % 3
        self.calls.append((phase, arm))
        row = dict(cpu_ns=100, fit_ns=5, read_bytes=88, write_bytes=1 << 25,
                   elapsed_ns=10**9, peak_rss_bytes=1 << 28,
                   payload_bytes=payload, persisted_bytes=len(body))
        row.update(self.changes.get((phase, arm, trial), {}))
        return row

    def measure(self):
        with patch.object(meter.cost, "run_one", self.worker), redirect_stdout(StringIO()):
            return meter.measure(self.test, self.out, self.lock, engine=STUB)

    def verify(self, bill, **kwargs):
        return meter.verify(bill, self.scores, self.test, self.lock, engine=STUB, **kwargs)

    def test_exact_order_receipts_and_archive(self):
        bill = self.measure()
        expected = []
        for phase in ("serve", "full"):
            for trial, start in enumerate((0, 4, 8)):
                for pos, arm in enumerate(ARMS[start:] + ARMS[:start]):
                    expected.append((phase, arm))
                    run = bill[phase]["arms"][arm]["runs"][trial]
                    self.assertEqual((run["trial"], run["position"]), (trial, pos))
                    self.assertEqual(run["units"], 1.28125)
        self.assertEqual(self.calls, expected)
        self.assertEqual({p.name for p in self.root.iterdir()}, {"dev", "test", "bill"})
        self.assertEqual(self.out.read_bytes(), encode(bill)+b"\n")
        sha = digest(self.out.read_bytes())
        self.assertEqual(self.verify(bill, archived_digest=sha), dict.fromkeys(ARMS[1:], True))
        with self.assertRaises(ValueError):
            self.verify(bill, archived_digest="0"*64)

    def test_paired_units_and_median_cpu_independent_across_phases(self):
        self.changes["serve", "window", 2] = dict(elapsed_ns=900_000_000)
        for trial in (0, 2):
            self.changes["full", "logit", trial] = dict(cpu_ns=95)
        bill = self.measure()
        self.assertEqual(bill["serve"]["arms"]["window"]["median_units"], 1.28125)
        self.assertEqual({k for k, v in self.verify(bill).items() if not v}, {"logit", "window"})

    def test_cap_breach_recorded_as_failure(self):
        self.changes["serve", "hard", 0] = dict(peak_rss_bytes=1 << 30)
        bill = self.measure()
        self.assertFalse(any(self.verify(bill).values()))
        self.assertEqual(len(self.calls), 54)

    def test_no_replace_or_retry(self):
        bill = self.measure()
        with patch.object(meter.cost, "run_one", side_effect=RuntimeError("worker")) as fake:
            with self.assertRaises(FileExistsError):
                meter.measure(self.test, self.out, self.lock, engine=STUB)
            fake.assert_not_called()
            self.assertEqual(encode(bill)+b"\n", self.out.read_bytes())
            with self.assertRaises(RuntimeError):
                meter.measure(self.test, self.root/"failed", self.lock, engine=STUB)
            fake.assert_called_once()
            self.assertFalse((self.root/"failed").exists())

    def test_reject_wrong_sequential_lock_or_order_before_running(self):
        for key, value in (("protocol", "f"*40), ("release", "OK"), ("status", "PASS"),
                           ("models", {"1": {"frozen": True}})):
            with self.assertRaises(ValueError):
                meter.measure(self.test, self.out, dict(self.lock, **{key: value}), engine=STUB)
        bad = SimpleNamespace(ARMS=ARMS[::-1], REG=STUB.REG, subset=STUB.subset)
        with self.assertRaises(ValueError):
            meter.measure(self.test, self.out, self.lock, engine=bad)

    def test_reject_counter_and_summary_forgery(self):
        bill = self.measure()
        for key, value in (("position", 0), ("trial", True), ("cpu_ns", -1), ("units", 0.),
                           ("fit_ns", 101), ("complete", False), ("persisted_bytes", 0)):
            bad = deepcopy(bill)
            bad["serve"]["arms"]["fast"]["runs"][1][key] = value
            with self.assertRaises(ValueError, msg=key):
                self.verify(bad)
        for alter in (lambda b: b["full"]["arms"]["base"]["runs"].pop(),
                      lambda b: b["serve"]["arms"].pop("distill"),
                      lambda b: b["full"].update(strict_cost=False),
                      lambda b: b.update(release="OK"), lambda b: b.update(lock="0"*40)):
            bad = deepcopy(bill)
            alter(bad)
            with self.assertRaises(ValueError):
                self.verify(bad)

    def test_uniformly_padded_payload_and_changed_packet(self):
        bill = self.measure()
        bad = deepcopy(bill)
        for data in bad["full"]["arms"].values():
            for row in data["runs"]:
                row["payload_bytes"] += 1
        with self.assertRaises(ValueError):
            self.verify(bad)
        for stage in ("dev", "test"):
            path = self.root/stage/"blocks"
            old = path.read_bytes()
            path.write_bytes(old+b" ")
            with self.assertRaises(ValueError):
                self.verify(bill)
            path.write_bytes(old)

    def test_score_and_model_drift(self):
        bill = self.measure()
        for wrong in ([.25, .125], [.25], [1.2, .25], [True, .25]):
            with self.assertRaises(ValueError):
                meter.verify(bill, dict(self.scores, fast=wrong), self.test, self.lock, engine=STUB)
        self.model["hard"][0] += 1
        with self.assertRaises(ValueError):
            self.verify(bill)
