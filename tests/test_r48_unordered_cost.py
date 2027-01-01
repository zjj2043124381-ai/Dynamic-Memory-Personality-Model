"""Exercise the unordered tariff using only tiny synthetic histories and receipts."""
from copy import deepcopy
from importlib.util import find_spec
import unittest
from unittest.mock import patch

if find_spec("psutil") is None:
    raise unittest.SkipTest("R48 timing requires psutil")

from dmpm import safe_strength, unordered_strength
from research.round48 import unordered_common as common, unordered_cost as meter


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

    def synthetic_ledger(self, *, shared=False, guard=False):
        arms = meter.GUARD_ARMS if guard else meter.ARMS
        module = common.__name__ if shared else meter.MODULE
        valid, scores = meter.preflight("data", adapter=common.predict if shared else None,
                                        guard=guard)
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
            meter.run("data", "unused", common=shared, guard=guard)
            expected = [(module, phase, arms[(pos+4*i) % 12])
                        for phase in ("serve", "full") for i in range(3) for pos in range(12)]
            self.assertEqual(calls, expected)
            output = path.return_value.open.return_value.__enter__.return_value
            path.return_value.read_bytes.return_value = output.write.call_args.args[0]
            meter.run("data", "unused", replay=True, common=shared, guard=guard)
            self.assertEqual(launch.call_count, 72)
            temp.assert_called_once()
            path.return_value.exists.return_value = True
            with self.assertRaises(FileExistsError):
                meter.run("data", "unused", common=shared, guard=guard)
        return meter.json.loads(path.return_value.read_bytes.return_value), valid, scores

    def test_all_rotations_replay_and_tamper(self):
        report, valid, scores = self.synthetic_ledger()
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

    def test_guard_pins_factorial_ten_and_all_eleven_legacy_scores(self):
        old, new = meter._reference(False), meter._reference(True)
        self.assertEqual(meter.GUARD_ARMS, ("guard10", *meter.ARMS[1:]))
        self.assertEqual(set(new), set(meter.GUARD_ARMS))
        self.assertEqual([new[a] for a in meter.GATE], [old[a] for a in meter.GATE])
        self.assertEqual(new["guard10"], "94ed0ecb3534a49d21765061ccec409d95c543a5eff26148ea616c427ba21acf")
        with patch.object(meter.cost, "worker") as call:
            with self.assertRaises(ValueError):
                meter.worker("data", "serve", "guard10", "out")
            common.worker("data", "serve", "guard10", "out")
            call.assert_called_once_with("data", "serve", "guard10", "out", predict=common.predict)

    def test_guard_and_prior_ledgers_cannot_be_exchanged(self):
        notes = self.synthetic_ledger()
        scores = notes[2]
        raw = meter.predictor("guard10")(self.h, "guard10", self.fit)
        expected = {a: scores[a] for a in meter.GATE}
        expected["guard10"] = meter.digest(meter.encode([raw]*2))
        with patch.object(meter, "_reference", side_effect=lambda guard: expected if guard else scores):
            shared = self.synthetic_ledger(shared=True)
            guarded = self.synthetic_ledger(shared=True, guard=True)
            for a in ("guard10", "unordered_fixed", "unordered_static", *meter.CONTROLS):
                with patch.dict(expected, {a: "bad"}), self.assertRaisesRegex(ValueError, "reference"):
                    meter.preflight("data", adapter=common.predict, guard=True)
            for i, (report, _, _) in enumerate((notes, shared, guarded)):
                for j, (_, valid, hashes) in enumerate((notes, shared, guarded)):
                    if i != j:
                        with self.assertRaises(ValueError):
                            meter.check(report, valid, hashes, guard=j == 2)
            corrupt = deepcopy(guarded[0])
            corrupt["validation"]["factorial_receipt"] = "changed"
            with self.assertRaises(ValueError):
                meter.check(corrupt, *guarded[1:], guard=True)

    def test_cli_distinguishes_worker_replay_and_invalid_native_guard(self):
        with patch.object(meter, "run") as run, patch.object(meter, "worker") as worker:
            meter.main(["data", "serve", "--common", "--replay"])
            run.assert_called_once_with(folder="data", output="serve", common=True,
                                        guard=False, replay=True)
            meter.main(["data", "shared", "--common", "--guard", "--replay"])
            run.assert_called_with(folder="data", output="shared", common=True,
                                   guard=True, replay=True)
            meter.main(["data", "full", "switch", "out"])
            worker.assert_called_once_with("data", "full", "switch", "out")
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                meter.main(["data", "out", "--guard"])
            self.assertEqual(run.call_count, 2)
        with self.assertRaisesRegex(ValueError, "requires"):
            meter.run("data", "unused", guard=True)
