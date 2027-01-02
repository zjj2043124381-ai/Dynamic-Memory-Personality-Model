"""R64 order, exact R41 prices and stale-bill counterexamples. All synthetic."""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase
from unittest.mock import patch

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm import transfer_memory as engine

if find_spec("psutil") is None:
    raise SkipTest("R64 process meter imports psutil")

from research.round64 import meter


ID = "6"*40
MODULE = "research.round64.synthetic_only"
ARM = engine.ARMS
OPTIONS = dict(engine=engine, module=MODULE, lock_id=ID)


def packet(folder, stage):
    folder.mkdir()
    data = encode([stage, "synthetic"])
    meta = dict(stage=stage, counts=dict(scored=2), sha256=digest(data))
    (folder/"blocks").write_bytes(data)
    (folder/"manifest").write_bytes(encode(meta))
    return meta


def fixture(root, changes=None):
    """Run only a stub. Check the 48 requested positions independently."""
    dev = packet(root/"dev", "dev")
    test = packet(root/"test", "test")
    model = {k: [.05] for k in ("mean", *engine.needed(None, False))}
    model["frozen"] = False
    lock = dict(protocol=ID, development=dev, models={"1": model},
                status="PARTIAL", release="BLOCKED")
    scores = {a: [.125, .25] for a in ARM}
    calls = []
    def fake(module, folder, phase, arm, target, metadata, param_hash, digests):
        params = encode(engine.subset(model, arm))
        if (module != MODULE or metadata["hashes"]["test"] != test["sha256"]
                or param_hash != digest(params)):
            raise AssertionError("unbound worker")
        if phase == "serve" and target.with_name("params").read_bytes() != params:
            raise AssertionError("parameter drift")
        trial = len(calls) // 8 % 3
        calls.append((phase, arm))
        payload = (folder/"blocks").stat().st_size
        payload += len(params) if phase == "serve" else (root/"dev"/"blocks").stat().st_size
        blob = encode(scores[arm])
        digests[arm] = digest(blob)
        run = dict(elapsed_ns=10**9, peak_rss_bytes=1 << 28, write_bytes=1 << 25,
                   cpu_ns=100, fit_ns=5, read_bytes=88, payload_bytes=payload,
                   persisted_bytes=len(blob))
        if changes:
            run.update(changes.get((phase, arm, trial), {}))
        return run

    with patch.object(meter, "run_one", fake), redirect_stdout(StringIO()):
        bill = meter.measure(root/"test", root/"bill", lock, **OPTIONS)
    if (root/"bill").read_bytes() != encode(bill)+b"\n":
        raise AssertionError("bill bytes")
    if {p.name for p in root.iterdir()} != {"dev", "test", "bill"}:
        raise AssertionError("private output retained")
    return bill, scores, test, lock, calls


class MeterTests(TestCase):
    def run_stub(self, changes=None):
        with TemporaryDirectory() as folder:
            return fixture(Path(folder), changes)

    def test_all_six_schedules_and_counter_order(self):
        bill, scores, test, lock, calls = self.run_stub()
        desired = []
        positions = {a: set() for a in ARM}
        for phase, starts in (("serve", (0, 3, 6)), ("full", (4, 7, 2))):
            for trial, start in enumerate(starts):
                for pos in range(8):
                    a = ARM[(start+pos) % 8]
                    desired.append((phase, a))
                    r = bill[phase]["arms"][a]["runs"][trial]
                    self.assertEqual((r["trial"], r["position"]), (trial, pos))
                    self.assertEqual(r["units"], 1.28125)
                    positions[a].add(pos)
        self.assertEqual(calls, desired)
        self.assertEqual({len(v) for v in positions.values()}, {6})
        before = deepcopy(bill)
        self.assertEqual(meter.verify(bill, scores, test, lock, **OPTIONS),
                         dict.fromkeys(ARM[1:], True))
        self.assertEqual(before, bill)

    def test_a_single_bad_pair_fails_even_if_median_ties(self):
        bill, scores, test, lock, _ = self.run_stub({
            ("serve", "window", 2): dict(elapsed_ns=900_000_000)})
        passes = meter.verify(bill, scores, test, lock, **OPTIONS)
        self.assertEqual([k for k, v in passes.items() if not v], ["window"])
        self.assertEqual(bill["serve"]["arms"]["window"]["median_units"], 1.28125)
        self.assertTrue(bill["full"]["strict_cost"])

    def test_median_cpu_and_caps_are_independent(self):
        bill, scores, test, lock, _ = self.run_stub({
            ("full", "logit", i): dict(cpu_ns=95) for i in (0, 2)})
        passes = meter.verify(bill, scores, test, lock, **OPTIONS)
        self.assertEqual([k for k, v in passes.items() if not v], ["logit"])
        for bad in (dict(peak_rss_bytes=1 << 30), dict(read_bytes=0)):
            bill, scores, test, lock, _ = self.run_stub({("serve", "base", 0): bad})
            self.assertFalse(any(meter.verify(bill, scores, test, lock, **OPTIONS).values()))

    def test_tampered_ledger_rejected(self):
        bill, scores, test, lock, _ = self.run_stub()
        for key, value in (("trial", True), ("position", 4), ("fit_ns", 101),
                           ("units", 0.), ("complete", False), ("persisted_bytes", 10**6),
                           ("cpu_ns", -1), ("payload_bytes", 0)):
            bad = deepcopy(bill)
            bad["serve"]["arms"]["adaptive"]["runs"][1][key] = value
            with self.assertRaises(ValueError, msg=key):
                meter.verify(bad, scores, test, lock, **OPTIONS)
        for mutate in (lambda b: b["full"]["arms"]["base"]["runs"].pop(),
                       lambda b: b["serve"]["arms"].pop("window"),
                       lambda b: b["full"].update(strict_cost=False),
                       lambda b: b["order"]["full"][1].reverse(),
                       lambda b: b.update(module="unknown"),
                       lambda b: b["packet_bytes"].update(dev=777),
                       lambda b: b.update(release="OK")):
            bad = deepcopy(bill)
            mutate(bad)
            with self.assertRaises(ValueError):
                meter.verify(bad, scores, test, lock, **OPTIONS)

    def test_changed_scores_and_lock_rejected(self):
        bill, scores, test, lock, _ = self.run_stub()
        for wrong in ([.25, .125], [.125], [1.25, .125], [True, .25]):
            with self.assertRaises(ValueError):
                meter.verify(bill, dict(scores, adaptive=wrong), test, lock, **OPTIONS)
        for change in (dict(protocol="stale"), dict(status="PASS"),
                       dict(models={"1": {"frozen": True}}), dict(note="changed")):
            with self.assertRaises(ValueError):
                meter.verify(bill, scores, test, dict(lock, **change), **OPTIONS)

    def test_no_overwrite_or_retry_after_failed_worker(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            bill, scores, test, lock, _ = fixture(root)
            with patch.object(meter, "run_one", side_effect=RuntimeError("worker")) as fake:
                with self.assertRaises(FileExistsError):
                    meter.measure(root/"test", root/"bill", lock, **OPTIONS)
                fake.assert_not_called()
                self.assertEqual((root/"bill").read_bytes(), encode(bill)+b"\n")
                with self.assertRaises(RuntimeError):
                    meter.measure(root/"test", root/"failed", lock, **OPTIONS)
                fake.assert_called_once()
                self.assertEqual({p.name for p in root.iterdir()}, {"dev", "test", "bill"})
