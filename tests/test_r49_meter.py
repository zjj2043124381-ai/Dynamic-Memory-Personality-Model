"""No packet or optional runner required. Synthetic rows plus public counters."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from dmpm.account_holdout import CAPS, digest
from dmpm.activation_cost import encode
from dmpm.matched_memory import ARMS, GATE
from research.round49 import meter_check as audit


def _fixture():
    scores = {k: [.25, .125] for k in ARMS}
    model = "d"*64
    meta = dict(stage="final", scored=2, hashes=dict(counts="a"*64, blocks="b"*64))
    phases = {}
    for phase in audit.PHASES:
        arms = {}
        for slot, arm in enumerate(ARMS):
            # Reference wins all median CPU checks and all paired comparisons
            # except full/global trial 1. Its median cost alone would pass.
            runs = []
            seconds = 1 if slot == 0 else 2
            cpu = seconds*1000000
            median_cost = seconds*1.25+.03125
            for t in range(3):
                cheap = phase == "full" and arm == "global" and t == 1
                dt = .5 if cheap else seconds
                runs.append(dict(cpu_ns=cpu, elapsed_fit_ns=0, elapsed_ns=int(dt*1e9),
                                 payload_bytes=1024, persisted_bytes=len(encode(scores[arm])),
                                 peak_rss_bytes=1 << 28, read_bytes=1024, write_bytes=1 << 25,
                                 trial=t, position=(slot-4*t) % len(ARMS),
                                 complete=True, violations=[], units=dt*1.25+.03125))
            arms[arm] = dict(runs=runs, median_units=median_cost, median_cpu_ns=cpu)
        flags = {k: phase != "full" or k != "global" for k in ARMS[1:]}
        phases[phase] = dict(status="PARTIAL", release="BLOCKED", lifecycle="BLOCKED",
                             within_caps=True, caps=dict(CAPS), paired_cost_pass=flags,
                             strict_cost=all(flags.values()), arms=arms)
    budget = dict(status="PARTIAL", release="BLOCKED", lock=audit.LOCK, model=model,
                  manifest=deepcopy(meta), scores={k: digest(encode(v)) for k, v in scores.items()},
                  **phases)
    return budget, scores, meta, model


class MeterTests(unittest.TestCase):
    def test_both_phases_and_all_rotations_even_when_medians_pass(self):
        args = _fixture()
        saved = deepcopy(args)
        self.assertEqual(audit.verify(*args), {k: k != "global" for k in GATE})
        self.assertEqual(args, saved)

    def test_model_input_lock_arm_set_and_all_score_digests(self):
        for key in ("model", "lock", "release", "status", "manifest"):
            b, scores, meta, model = _fixture()
            b[key] = None
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(b, scores, meta, model)
        for arm in ARMS:
            args = _fixture()
            args[1][arm].reverse()
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                audit.verify(*args)
        b, scores, meta, model = _fixture()
        meta["hashes"]["blocks"] = "f"*64
        with self.assertRaises(ValueError):
            audit.verify(b, scores, meta, model)
        args = _fixture()
        del args[1]["swap"]
        with self.assertRaises(ValueError):
            audit.verify(*args)

    def test_tampered_derived_data_and_raw_order(self):
        for phase in audit.PHASES:
            for field, bad in (("position", 99), ("trial", 1), ("elapsed_ns", 1),
                               ("peak_rss_bytes", 1), ("persisted_bytes", 2),
                               ("payload_bytes", 3), ("elapsed_fit_ns", -1),
                               ("units", 9.), ("complete", 1), ("violations", ["cap"])):
                args = _fixture()
                args[0][phase]["arms"]["rate"]["runs"][0][field] = bad
                with self.subTest(phase=phase, field=field), self.assertRaises(ValueError):
                    audit.verify(*args)
            for field in ("within_caps", "strict_cost", "caps", "lifecycle"):
                args = _fixture()
                args[0][phase][field] = None
                with self.subTest(phase=phase, field=field), self.assertRaises(ValueError):
                    audit.verify(*args)
            for field in ("median_cpu_ns", "median_units", "runs"):
                args = _fixture()
                del args[0][phase]["arms"]["swap"][field]
                with self.subTest(phase=phase, field=field), self.assertRaises(ValueError):
                    audit.verify(*args)
            args = _fixture()
            args[0][phase]["paired_cost_pass"]["own"] = False
            with self.assertRaises(ValueError):
                audit.verify(*args)

    def test_cpu_failure_and_incomplete_counter_cannot_pass(self):
        args = _fixture()
        s = args[0]["serve"]
        arm = s["arms"]["step90"]
        for row in arm["runs"]:
            row["cpu_ns"] = 100
        arm["median_cpu_ns"] = 100
        s["paired_cost_pass"]["step90"] = s["strict_cost"] = False
        self.assertFalse(audit.verify(*args)["step90"])
        arm["runs"][0].update(read_bytes=0, complete=False, units=None, violations=None)
        arm.update(median_cpu_ns=None, median_units=None)
        s["within_caps"] = False
        s["paired_cost_pass"] = dict.fromkeys(ARMS[1:], False)
        self.assertFalse(any(audit.verify(*args).values()))

    def test_public_measurements_reprice_without_loading_scores(self):
        path = Path(audit.__file__).with_name("budget.json")
        if not path.is_file():
            self.skipTest("published meter unavailable")
        b = json.loads(path.read_bytes())
        self.assertEqual(b["lock"], audit.LOCK)
        lengths = {k: b["serve"]["arms"][k]["runs"][0]["persisted_bytes"] for k in ARMS}
        for phase in audit.PHASES:
            self.assertEqual(audit._phase(b[phase], lengths), b[phase]["paired_cost_pass"])

    def test_optional_meter_agrees_on_valid_and_over_cap_counters(self):
        try:
            from research.round41.cost import summarize
        except ModuleNotFoundError as exc:
            if exc.name != "psutil":
                raise
            self.skipTest("optional live meter requires psutil")
        args = _fixture()
        b = args[0]
        for phase in audit.PHASES:
            raw = {k: [{name: r[name] for name in audit.RAW} for r in v["runs"]]
                   for k, v in b[phase]["arms"].items()}
            self.assertEqual(summarize(raw, ARMS, ARMS[1:]), b[phase])
            raw["rate"][2]["write_bytes"] = CAPS["write_bytes"]+1
            b[phase] = summarize(raw, ARMS, ARMS[1:])
        self.assertFalse(any(audit.verify(*args).values()))


if __name__ == "__main__":
    unittest.main()
