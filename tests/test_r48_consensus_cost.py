"""Synthetic replay tests. No subprocess, sealed packet, or timing required."""
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from dmpm import consensus_strength
from research.round48 import cache

if find_spec("psutil"):
    from research.round48 import consensus_cost as meter


@unittest.skipUnless(find_spec("psutil"), "meter requires psutil")
class ConsensusPricingTests(unittest.TestCase):
    def test_dispatch_preserves_all_controls_and_uses_one_shared_cache(self):
        h = [[[], [[1, 0, 1], [2, 0, 1], [3, 1, 0]]],
             [[[1, 1], [0, 1], [1, 0]], [[2, 0, 1]]],
             [[[0, 0], [0, 1]], []]]
        fit = [.5, .7]
        queried = []

        native = consensus_strength.predict

        def capture(history, arm, model, *, trace):
            batch = list(history)
            queried.extend(t for t, _ in batch if t)
            return native(batch, arm, model, trace=trace)

        self.assertEqual(meter.ARMS, ("consensus", *cache.ARMS))
        self.assertEqual(meter.GATE, cache.ARMS)
        for arm in cache.ARMS:
            self.assertEqual(meter.predict(h, arm, fit), cache.predict(h, arm, fit))
        with patch.object(consensus_strength, "predict", capture):
            actual, expected = [], []
            got = meter.predict(h, "consensus", fit, trace=actual)
            ref = native(h, "consensus", fit, trace=expected)
            self.assertEqual((got, actual), (ref, expected))
            self.assertEqual(queried, [[(1, 0), (0, 0)], [(0, 0)]])

    def test_worker_forwards_only_the_followup_arms(self):
        with patch.object(meter.cost, "worker") as invoke:
            for phase, arm in (("serve", "reserve"), ("checkpoint", "consensus")):
                with self.assertRaises(ValueError):
                    meter.worker("input", phase, arm, "out")
            meter.worker("input", "full", "consensus", "out")
            invoke.assert_called_once_with("input", "full", "consensus", "out", predict=meter.predict)

    def ledger(self):
        old = json.loads(Path(cache.__file__).with_name("budget.json").read_bytes())
        checks = dict(scores={a: old["scores"][a] for a in meter.GATE},
                      model=old["model"], receipt=cache.RECEIPT)
        candidate = meter.digest(b"[0.5]")
        report = dict(status="PARTIAL", release="BLOCKED", exploratory=True,
                      protocol=meter.cost.LOCK, validation=checks,
                      scores=dict(checks["scores"], consensus=candidate))
        for phase in meter.PHASES:
            originals = old[phase]["arms"]
            payload = originals["switch"]["runs"][0]["payload_bytes"]
            rows = {}
            for j, arm in enumerate(meter.ARMS):
                size = 5 if arm == "consensus" else originals[arm]["runs"][0]["persisted_bytes"]
                rows[arm] = [dict(trial=i, position=(j-4*i) % 10, load_or_fit_cpu_ns=0,
                                  cpu_ns=100, elapsed_ns=200, read_bytes=payload,
                                  payload_bytes=payload, peak_rss_bytes=256, state_bytes=0,
                                  write_bytes=size, persisted_bytes=size) for i in range(3)]
            report[phase] = meter.cost.summarize(rows, meter.ARMS, meter.GATE)
        return report, checks, candidate

    def test_replay_rejects_legacy_score_replacement_and_timing_drift(self):
        report, prior, new = self.ledger()
        meter.check(report, prior, new, 5)
        for arm in ("consensus", "window"):
            bad = deepcopy(report)
            bad["scores"][arm] = "1"*64
            with self.assertRaises(ValueError):
                meter.check(bad, prior, new, 5)
        for field, v in (("trial", False), ("position", 5), ("state_bytes", 1),
                         ("payload_bytes", 4), ("persisted_bytes", 6),
                         ("load_or_fit_cpu_ns", 101), ("units", 9.)):
            with self.subTest(field=field):
                bad = deepcopy(report)
                bad["full"]["arms"]["consensus"]["runs"][0][field] = v
                with self.assertRaises(ValueError):
                    meter.check(bad, prior, new, 5)
        del report["serve"]["arms"]["q"]
        with self.assertRaises(ValueError):
            meter.check(report, prior, new, 5)

    def test_replay_never_starts_the_timer(self):
        report, prior, new = self.ledger()
        with (patch.object(meter, "preflight", return_value=(prior, new, 5)),
              patch.object(meter.cost, "validate", return_value={}),
              patch.object(meter.cost, "run_one") as run,
              patch.object(meter, "Path") as path):
            path.return_value.read_bytes.return_value = meter.encode(report)
            path.return_value.with_name.return_value.read_bytes.return_value = (
                Path(cache.__file__).with_name("budget.json").read_bytes())
            meter.run("packet", "output", replay=True)
            run.assert_not_called()
