"""Independent audit of the two public R60 process ledgers. No pupil inputs."""
from fractions import Fraction
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

from dmpm import roster_memory as m
from research.round60 import student

ROOT = Path(__file__).resolve().parents[1] / "research" / "round60"
MAIN = ("adaptive", "base", "logit", "window", "ema", "equal", "dynamic_q")
STUDENT = ("student", "base", "logit", "window", "dynamic_q")
CAPS = {"elapsed_ns": 120_000_000_000, "peak_rss_bytes": 512 << 20,
        "write_bytes": 64 << 20}
COUNTERS = {*CAPS, "cpu_ns", "read_bytes", "payload_bytes", "persisted_bytes",
            "trial", "position", "fit_ns"}


def price(row):
    # Slot seconds plus GiB seconds plus OS GiB writes. Compute a single
    # rational number before rounding, without calling the production meter.
    numerator = row["elapsed_ns"] * ((1 << 30) + row["peak_rss_bytes"])
    numerator += row["write_bytes"] * 10**9
    return Fraction(numerator, 10**9 << 30)


class R60BillingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main, cls.small = (json.loads((ROOT / name).read_bytes())
                               for name in ("budget.json", "student_budget.json"))

    def check_phase(self, ledger, arms, phase):
        data = ledger[phase]
        self.assertEqual((data["status"], data["release"], data["lifecycle"]),
                         ("PARTIAL", "BLOCKED", "BLOCKED"))
        self.assertEqual(data["caps"], CAPS)
        self.assertEqual(set(data["arms"]), set(arms))
        prices, cpu, within = {}, {}, True
        for i, arm in enumerate(arms):
            result = data["arms"][arm]
            runs = result["runs"]
            self.assertEqual(len(runs), 3)
            for trial, row in enumerate(runs):
                self.assertEqual(set(row), COUNTERS | {"complete", "violations", "units"})
                for k in COUNTERS:
                    self.assertIs(type(row[k]), int)
                    self.assertGreaterEqual(row[k], 0 if k in {"trial", "position", "fit_ns"} else 1)
                self.assertEqual(row["trial"], trial)
                self.assertEqual((row["position"] + 4*trial) % len(arms), i)
                self.assertLess(row["position"], len(arms))
                self.assertLessEqual(row["fit_ns"], row["cpu_ns"])
                self.assertIs(row["complete"], True)
                exceeded = [k for k, cap in CAPS.items() if row[k] > cap]
                self.assertEqual(row["violations"], exceeded)
                within &= not exceeded
                quoted = float(price(row))
                self.assertLessEqual(abs(quoted-row["units"]), 2*math.ulp(quoted))
            prices[arm] = [price(x) for x in runs]
            cpu[arm] = sorted(x["cpu_ns"] for x in runs)[1]
            self.assertEqual(result["median_cpu_ns"], cpu[arm])
            median = float(sorted(prices[arm])[1])
            self.assertLessEqual(abs(result["median_units"]-median), 2*math.ulp(median))
        self.assertIs(data["within_caps"], within)
        self.assertTrue(within)
        candidate = arms[0]
        passed = {k: within and cpu[candidate] <= cpu[k] and
                  all(prices[candidate][i] <= prices[k][i] for i in range(3))
                  for k in arms[1:]}
        self.assertEqual(data["paired_cost_pass"], passed)
        self.assertIs(data["strict_cost"], all(passed.values()))
        return {k for k, ok in passed.items() if ok}

    def test_reprice_all_72_receipts_and_rebuild_joint_gates(self):
        self.assertEqual(m.ARMS, MAIN)
        self.assertEqual(student.ARMS, STUDENT)
        for bill, arms in ((self.main, MAIN), (self.small, STUDENT)):
            self.assertEqual((bill["status"], bill["release"]), ("PARTIAL", "BLOCKED"))
            served = self.check_phase(bill, arms, "serve")
            fitted = self.check_phase(bill, arms, "full")
            self.assertEqual(served & fitted, {"dynamic_q"})
            if arms == STUDENT:
                self.assertIn("base", served)
                self.assertNotIn("base", fitted)

    def test_common_inputs_and_shared_outputs_without_pooling_timing(self):
        for field in ("dev", "test", "lock", "platform", "psutil", "python"):
            self.assertEqual(self.main[field], self.small[field])
        for arm in set(MAIN) & set(STUDENT):
            for field in ("models", "scores"):
                self.assertEqual(self.main[field][arm], self.small[field][arm])
        outputs, payloads, full = {}, {}, set()
        for bill, arms in ((self.main, MAIN), (self.small, STUDENT)):
            for phase in ("serve", "full"):
                for arm in arms:
                    for row in bill[phase]["arms"][arm]["runs"]:
                        size = row["persisted_bytes"]
                        self.assertEqual(outputs.setdefault(arm, size), size)
                        payload = row["payload_bytes"]
                        if phase == "full":
                            full.add(payload)
                        else:
                            self.assertEqual(payloads.setdefault(arm, payload), payload)
        self.assertEqual(len(full), 1)
        self.assertGreater(min(full), max(payloads.values()))

    def test_distillation_refits_teacher_but_serves_student_only(self):
        # Synthetic records and stub heads. A charged refit must build the
        # teacher first and pass it to the student, then omit it from service.
        school = next(s for s in range(1, 9000) if m.fold(s) == "fit")
        rows = [(school, str(z), [(t, 90 + t + z) for t in range(1, 10)])
                for z in (-1, 1)]
        calls = []

        def record(samples, key, teacher=None):
            calls.append((key, len(samples), None if teacher is None else teacher["base"]))
            return [len(calls)]

        with patch.object(m, "regress", side_effect=record):
            artifact = student.fit(rows, "student")
        self.assertEqual(calls, [("base", 16, None), ("student", 16, [1])])
        self.assertEqual(set(artifact), {"scale", "student"})
        self.assertEqual(artifact["student"], [2])
        self.assertEqual(student.subset(dict(artifact, base=[1]), "student"), artifact)

    def test_reuse_sensitivity_does_not_replace_the_registered_gate(self):
        # Illustrative arithmetic only. One full fit + service, then identically
        # priced extra services on both sides. No repeated deployment measured.
        def totals(arm, extra):
            fitted = self.small["full"]["arms"][arm]["runs"]
            served = self.small["serve"]["arms"][arm]["runs"]
            pairs = list(zip(fitted, served, strict=True))
            bill = [price(f) + extra*price(s) for f, s in pairs]
            cpu = sorted(f["cpu_ns"] + extra*s["cpu_ns"] for f, s in pairs)[1]
            return bill, cpu

        for extra, expected in enumerate((0, 1, 2, 3)):
            student_bill, student_cpu = totals("student", extra)
            base_bill, base_cpu = totals("base", extra)
            self.assertEqual(sum(s <= b for s, b in zip(student_bill, base_bill, strict=True)),
                             expected)
            self.assertEqual(student_cpu <= base_cpu, extra == 3)
        self.assertFalse(self.small["full"]["paired_cost_pass"]["base"])
