"""R50 meter. Synthetic scores and public aggregate measurements only."""
from copy import deepcopy
from importlib.util import find_spec
import json
from statistics import median
import unittest

from dmpm.account_holdout import CAPS, digest
from dmpm.activation_cost import encode
from dmpm.dose_policy import ARMS, GATE

if find_spec("psutil") is None:
    raise unittest.SkipTest("R50 live meter imports psutil")

from research.round50 import cost


PHASES = ("serve", "full")
PARAMS = {a: (a,) for a in ("prior", "rich", "short", "long", "recency")}
PARAMS.update(equal=("long", "short"), fixed90=("long", "short"))
PARAMS["global"] = ("long", "short", "weight")
for key in ("selective", "all", "reverse", "flipped"):
    PARAMS[key] = ("long", "short", "rich", "weight")


def parameters(model):
    return {a: encode({k: model[k] for k in keys}) for a, keys in PARAMS.items()}


def fixture():
    """All meters tie exactly. Use a hand-priced example independent of summarize."""
    dev = dict(stage="dev", term="2013J", sha256="d"*64, counts=dict(scored=4))
    test = dict(stage="test", term="2014J", sha256="a"*64, counts=dict(scored=2))
    model = dict(long=[1.], short=[2.], rich=[3.], recency=[4.], prior={"AAA": .2}, weight=1.)
    lock = dict(development=dev, models={"1": model})
    params = parameters(model)
    scores = {k: [.125, .25] for k in ARMS}
    b = dict(status="PARTIAL", release="BLOCKED", lock=cost.LOCK,
             dev=deepcopy(dev), test=deepcopy(test),
             models={k: digest(v) for k, v in params.items()},
             scores={k: digest(encode(v)) for k, v in scores.items()})
    for phase in PHASES:
        arms = {}
        for slot, arm in enumerate(ARMS):
            size = 5000 if phase == "full" else 1024+len(params[arm])
            runs = [dict(cpu_ns=100, fit_ns=1, elapsed_ns=10**9,
                         peak_rss_bytes=1 << 28, write_bytes=1 << 25, read_bytes=10000,
                         payload_bytes=size, persisted_bytes=len(encode(scores[arm])),
                         trial=t, position=(slot-4*t) % 12, complete=True, violations=[],
                         units=1.28125) for t in range(3)]
            arms[arm] = dict(runs=runs, median_cpu_ns=100, median_units=1.28125)
        b[phase] = dict(status="PARTIAL", release="BLOCKED", lifecycle="BLOCKED",
                        within_caps=True, caps=dict(CAPS), arms=arms, strict_cost=True,
                        paired_cost_pass=dict.fromkeys(GATE, True))
    return b, scores, test, lock


class MeterTests(unittest.TestCase):
    def test_models_outputs_inputs_and_non_mutating_equality_gate(self):
        args = fixture()
        before = deepcopy(args)
        self.assertEqual(cost.verify(*args), dict.fromkeys(GATE, True))
        self.assertEqual(args, before)
        for arm in ARMS:
            b, scores, test, lock = fixture()
            scores[arm].reverse()  # Same serialized length, different prediction order.
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                cost.verify(b, scores, test, lock)
        for field in ("lock", "test", "dev", "release", "status"):
            args = fixture()
            args[0][field] = None
            with self.subTest(field=field), self.assertRaises(ValueError):
                cost.verify(*args)
        args = fixture()
        args[3]["models"]["1"]["short"] = [7.]
        with self.assertRaises(ValueError):
            cost.verify(*args)

    def test_forged_scores_with_recomputed_hashes_and_lengths_still_fail(self):
        for values in ([.25], [1.2, .1], [-.1, .2], [True, .1]):
            b, scores, test, lock = fixture()
            scores["all"] = values
            b["scores"]["all"] = digest(encode(values))
            for phase in PHASES:
                for row in b[phase]["arms"]["all"]["runs"]:
                    row["persisted_bytes"] = len(encode(values))
            with self.subTest(values=values), self.assertRaises(ValueError):
                cost.verify(b, scores, test, lock)

    def test_packet_drift_unknown_fields_and_non_integer_metadata(self):
        for phase in PHASES:
            for k, val in (("trial", False), ("position", 0.), ("fit_ns", True),
                           ("payload_bytes", 12345), ("extra", 1)):
                args = fixture()
                args[0][phase]["arms"]["selective"]["runs"][0][k] = val
                with self.subTest(k=k, phase=phase), self.assertRaises(ValueError):
                    cost.verify(*args)
            args = fixture()
            del args[0][phase]["arms"]["prior"]
            with self.assertRaises(ValueError):
                cost.verify(*args)

    def test_one_expensive_rotation_or_faster_reference_in_either_phase(self):
        for phase in PHASES:
            args = fixture()
            s = args[0][phase]
            # Median cost ties. One trial costs the candidate one extra write byte.
            r = s["arms"]["fixed90"]["runs"][1]
            r["write_bytes"] -= 1
            r["units"] -= 2**-30
            # Same tariff, strictly faster median CPU, with one slow outlier.
            a = s["arms"]["equal"]
            a["median_cpu_ns"] = 99
            for row, cpu in zip(a["runs"], (99, 99, 110)):
                row["cpu_ns"] = cpu
            s["paired_cost_pass"].update(fixed90=False, equal=False)
            s["strict_cost"] = False
            self.assertEqual(cost.verify(*args), {k: k not in ("fixed90", "equal") for k in GATE})

    def test_rotation_missing_receipt_and_tampered_price(self):
        for phase in PHASES:
            for field, val in (("position", 17), ("trial", 2), ("fit_ns", -1), ("fit_ns", 101),
                               ("persisted_bytes", 9), ("units", 1.), ("complete", 1),
                               ("elapsed_ns", 1), ("write_bytes", 1), ("peak_rss_bytes", 1)):
                args = fixture()
                args[0][phase]["arms"]["rich"]["runs"][0][field] = val
                with self.subTest(phase=phase, field=field), self.assertRaises(ValueError):
                    cost.verify(*args)
            args = fixture()
            args[0][phase]["arms"]["global"]["runs"].pop()
            with self.assertRaises(ValueError):
                cost.verify(*args)
            args = fixture()
            args[0][phase]["paired_cost_pass"]["all"] = False
            with self.assertRaises(ValueError):
                cost.verify(*args)

    def test_unavailable_meter_or_one_over_cap_counter_blocks_every_pass(self):
        for incomplete in (True, False):
            args = fixture()
            s = args[0]["serve"]
            arm = s["arms"]["long"]
            r = arm["runs"][0]
            if incomplete:
                r.update(read_bytes=0, complete=False, violations=None, units=None)
                arm.update(median_cpu_ns=None, median_units=None)
            else:
                r.update(write_bytes=(1 << 26)+1, violations=["write_bytes"],
                         units=1.3125+2**-30)
            s.update(within_caps=False, strict_cost=False, paired_cost_pass=dict.fromkeys(GATE, False))
            self.assertEqual(cost.verify(*args), dict.fromkeys(GATE, False))

    def test_reprice_aggregate_receipts_and_compare_actual_packet_lengths(self):
        path = cost.PARAMS.with_name("budget.json")
        if not path.exists():
            self.skipTest("optional public meter not present")
        b = json.loads(path.read_bytes())
        lock = json.loads(cost.PARAMS.read_bytes())
        params = parameters(lock["models"]["1"])
        self.assertEqual(b["dev"], lock["development"])
        self.assertEqual(b["models"], {k: digest(v) for k, v in params.items()})
        self.assertEqual(b["lock"], cost.LOCK)
        self.assertEqual(b["scores"]["global"], b["scores"]["short"])
        self.assertEqual(set(b["scores"]), set(ARMS))
        sizes = {a: set() for a in ARMS}
        both = dict.fromkeys(GATE, True)
        for phase in PHASES:
            s = b[phase]
            self.assertEqual((s["status"], s["release"], s["lifecycle"]),
                             ("PARTIAL", "BLOCKED", "BLOCKED"))
            packets, units, cpu = set(), {}, {}
            self.assertTrue(s["within_caps"])
            for slot, arm in enumerate(ARMS):
                a = s["arms"][arm]
                self.assertEqual(len(a["runs"]), 3)
                units[arm] = []
                for t, row in enumerate(a["runs"]):
                    self.assertEqual((row["trial"], row["position"]), (t, (slot-4*t) % 12))
                    self.assertTrue(all(0 < row[k] <= v for k, v in CAPS.items()))
                    self.assertTrue(0 <= row["fit_ns"] <= row["cpu_ns"])
                    packets.add(row["payload_bytes"]-(len(params[arm]) if phase == "serve" else 0))
                    sizes[arm].add(row["persisted_bytes"])
                    charge = (row["elapsed_ns"]/1e9 * (1+row["peak_rss_bytes"]/2**30)
                              + row["write_bytes"]/2**30)
                    self.assertEqual(row["units"], charge)
                    units[arm].append(charge)
                cpu[arm] = median(r["cpu_ns"] for r in a["runs"])
                self.assertEqual(a["median_cpu_ns"], cpu[arm])
                self.assertEqual(a["median_units"], median(units[arm]))
            self.assertEqual(len(packets), 1)
            gate = {k: cpu["selective"] <= cpu[k] and
                    all(x <= y for x, y in zip(units["selective"], units[k])) for k in GATE}
            self.assertEqual(s["paired_cost_pass"], gate)
            self.assertEqual(s["strict_cost"], all(gate.values()))
            for k in GATE:
                both[k] &= gate[k]
        self.assertTrue(all(len(v) == 1 for v in sizes.values()))
        results = path.with_name("results.json")
        if results.is_file():
            data = json.loads(results.read_bytes())
            self.assertEqual(data["test"], b["test"])
            for k in GATE:
                c = data["contrasts"]["selective-"+k]
                self.assertEqual(c["cost_pass"], both[k])
                self.assertEqual(c["joint_pass"], both[k] and c["risk_pass"])
