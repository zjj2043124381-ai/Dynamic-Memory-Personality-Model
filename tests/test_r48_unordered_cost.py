"""Exercise the unordered tariff using only tiny synthetic histories and receipts."""
from copy import deepcopy
from importlib.util import find_spec
import unittest
from unittest.mock import patch

if find_spec("psutil") is None:
    raise unittest.SkipTest("R48 timing requires psutil")

from dmpm import safe_strength, unordered_strength
from research.round48 import unordered_cost as meter


class UnorderedTariffTests(unittest.TestCase):
    def setUp(self):
        self.fit = [.5, .7]
        self.h = [[[], [[1, 0, 1], [2, 0, 1], [3, 1, 0]]],
                  [[[1, 1], [0, 1], [1, 0]], [[2, 0, 1]]],
                  [[[0, 0], [0, 1]], []]]
        self.meta = dict(flow=dict(A=1, B=1), support=dict(
            A=dict(days=2, steps=5), B=dict(days=2, steps=5)))
        controls, detail = {}, {}
        for arm in meter.CONTROLS:
            body = meter.encode([safe_strength.predict(self.h, arm, self.fit)]*2)
            controls[arm] = meter.digest(body)
            detail[arm] = dict(runs=[dict(payload_bytes=800, persisted_bytes=len(body))])
        self.old = dict(manifest=self.meta, protocol=meter.cost.LOCK,
                        model=meter.digest(meter.encode(self.fit)), scores=controls,
                        serve=dict(arms=detail), full=dict(arms=detail))
        for obj, key, value in ((meter, "_frozen", self.old), (meter.cost, "fit", self.fit),
                                (meter.cost, "validate", self.meta),
                                (meter.cost, "histories", [self.h, self.h])):
            patcher = patch.object(obj, key, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_native_paths_preserve_repeats(self):
        self.assertEqual(meter.ARMS, ("unordered", "unordered_fixed", "unordered_static",
                                     "switch", "person48", "tuned", "step90", "equal",
                                     "fixed90", "q", "window", "adaptive"))
        self.assertEqual(meter.GATE, meter.ARMS[1:])
        with patch.object(meter.cost, "worker") as call:
            for a in meter.ARMS:
                fn = unordered_strength.predict if a in unordered_strength.ARMS else safe_strength.predict
                meter.worker("data", "full", a, "out")
                call.assert_called_with("data", "full", a, "out", predict=fn)
            for phase, a in (("checkpoint", "unordered"), ("serve", "archive")):
                with self.assertRaises(ValueError):
                    meter.worker("data", phase, a, "out")
            self.assertEqual(call.call_count, 12)
        valid, scores = meter.preflight("data")
        self.assertEqual((valid["accounts"], valid["days"], valid["targets"]), (2, 4, 10))
        for a in unordered_strength.ARMS:
            body = meter.encode([unordered_strength.predict(self.h, a, self.fit)]*2)
            self.assertEqual(scores[a], meter.digest(body))
            self.assertEqual(valid["persisted_bytes"][a], len(body))

    def test_preflight_blocks_control_drift_and_missing_days_before_work(self):
        with patch.object(meter.cost, "run_one") as launch:
            for field, new in (("switch", None), ("q", "invalid")):
                with patch.dict(self.old["scores"], {field: new}):
                    with self.assertRaisesRegex(ValueError, "control score"):
                        meter.run("data", "unused", replay=True)
            with patch.object(meter.cost, "histories", return_value=[self.h]):
                with self.assertRaisesRegex(ValueError, "coverage"):
                    meter.preflight("data")
            launch.assert_not_called()

    @staticmethod
    def synthetic_run(module, folder, phase, arm, dst, metadata, model, scores):
        size = 100
        return dict(cpu_ns=100, elapsed_ns=200, read_bytes=800, payload_bytes=800,
                    write_bytes=size, peak_rss_bytes=256, persisted_bytes=size,
                    state_bytes=0, load_or_fit_cpu_ns=0)

    def test_all_rotations_replay_and_tamper(self):
        valid, scores = meter.preflight("data")
        calls = []

        def fake(*args):
            calls.append((args[0], args[2], args[3]))
            row = self.synthetic_run(*args)
            row["persisted_bytes"] = row["write_bytes"] = valid["persisted_bytes"][args[3]]
            return row

        with (patch.object(meter.cost, "run_one", side_effect=fake) as launch,
              patch.object(meter, "TemporaryDirectory") as temp,
              patch.object(meter, "Path") as path, patch("builtins.print")):
            path.return_value.exists.return_value = False
            meter.run("data", "unused")
            expected = [(meter.MODULE, phase, meter.ARMS[(pos+4*i) % 12])
                        for phase in ("serve", "full") for i in range(3) for pos in range(12)]
            self.assertEqual(calls, expected)
            output = path.return_value.open.return_value.__enter__.return_value
            path.return_value.read_bytes.return_value = output.write.call_args.args[0]
            meter.run("data", "unused", replay=True)
            self.assertEqual(launch.call_count, 72)
            temp.assert_called_once()
            path.return_value.exists.return_value = True
            with self.assertRaises(FileExistsError):
                meter.run("data", "unused")
        report = meter.json.loads(path.return_value.read_bytes.return_value)
        for k, value in (("position", 1), ("trial", False), ("persisted_bytes", 9),
                         ("state_bytes", 2), ("load_or_fit_cpu_ns", 101),
                         ("payload_bytes", 999), ("elapsed_ns", 201)):
            with self.subTest(field=k):
                bad = deepcopy(report)
                bad["serve"]["arms"]["unordered"]["runs"][0][k] = value
                with self.assertRaises(ValueError):
                    meter.check(bad, valid, scores)
        for a in ("unordered", "unordered_fixed", "unordered_static", "switch"):
            bad = deepcopy(report)
            bad["scores"][a] = "0"*64
            with self.assertRaises(ValueError):
                meter.check(bad, valid, scores)
        del report["full"]["arms"]["step90"]
        with self.assertRaises(ValueError):
            meter.check(report, valid, scores)
