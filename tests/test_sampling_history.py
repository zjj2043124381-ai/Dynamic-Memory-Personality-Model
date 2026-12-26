import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

from dmpm.sampling_history import Trial, person_features, read_trials, study


def make_trials(person="p", n=24, phase=0):
    return [
        Trial(person, i, ("left", "right")[i % 2], (i % 7) / 7,
              "left" if (i * i + 3 * i + phase) % 11 < 6 else "right")
        for i in range(1, n + 1)
    ]


class ForecastOrder(unittest.TestCase):
    def test_key_enters_only_after_prediction(self):
        events = make_trials()
        alt = events.copy()
        for i, t in enumerate(alt[8:], 8):
            alt[i] = Trial(t.person, t.number, t.initial, t.confidence,
                           "left" if t.key == "right" else "right")
        actual = list(person_features(events))
        other = list(person_features(alt))
        self.assertEqual(actual[:8], other[:8])
        self.assertEqual(actual[8][:-1], other[8][:-1])
        self.assertNotEqual(actual[8][-1], other[8][-1])
        self.assertNotEqual(actual[9][2][6], other[9][2][6])
        self.assertNotEqual(actual[9][2][8:], other[9][2][8:])
        self.assertEqual(actual, list(person_features(events[::-1])))

    def test_no_key_means_no_update(self):
        a = Trial("p", 1, "left", 0.7, "right")
        b = Trial("p", 2, "left", 0.2, None)
        c = Trial("p", 3, "right", 0.7, "left")
        rows = list(person_features([a, b, c]))
        self.assertEqual(rows, list(person_features([a, c])))
        self.assertEqual(rows[0][2][4:], (0.5, 0.5, 0, 0, 0, 0, 0, 0))
        self.assertEqual(rows[1][2][4:8], (1 / 3, 0.5, -1, -0.25))
        self.assertEqual([r[1] for r in rows], [1, 3])

    def test_one_trace_clamps_only_memory_not_baseline(self):
        a = Trial("p", 1, "left", 0.5, "left")
        b = Trial("p", 2, "left", 0.5, "right")
        c = Trial("p", 3, "left", 0.5, "right")
        x = list(person_features([a, b, c], 1))[-1][2]
        z = list(person_features([b, c], 1))[-1][2]
        self.assertNotEqual(x[4], z[4])
        self.assertEqual(x[8:], z[8:])
        self.assertLess(x[-1], 0)

    def test_invalid_histories(self):
        a, b = make_trials(n=2)
        for records in ([], [a, a], [b, make_trials("q")[0]]):
            with self.assertRaises(ValueError):
                list(person_features(records))
        for n in (False, 0, 1.5):
            with self.assertRaises(ValueError):
                list(person_features([a], n))
        for c in (-0.1, float("nan"), 1.1):
            with self.assertRaises(ValueError):
                Trial("p", 1, "left", c, "left")

    def test_input_order_and_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "keys.csv"

            def write(block):
                with p.open("w", newline="", encoding="utf-8") as handle:
                    out = csv.writer(handle)
                    out.writerow("Trial Block Participant Response1 Conf1 CipResponse".split())
                    out.writerow([26, block, "p", "left", 0, "['None']"])
                    out.writerow([28, 2, "p", "right", 1, '["\'left\'", "\'right\'"]'])

            write(2)
            self.assertEqual([r.key for r in read_trials(p)], [None, "left"])
            write(1)
            with self.assertRaises(ValueError):
                list(read_trials(p))


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"),
                     "numerical extras not installed")
class CrossFit(unittest.TestCase):
    def test_two_splits_and_closed_forms(self):
        data = sum((make_trials(str(i), phase=i) for i in range(3)), [])
        r = study(data, cutoff=16, window=3, draws=39)
        self.assertEqual((r["train"], r["test"], r["people"]), (48, 24, 3))
        self.assertEqual(r, study(data[::-1], 16, 3, 39))
        for split in ("time", "other_people_fit"):
            scores = r[split]["person_mean_nll"]
            self.assertTrue(all(math.isfinite(v) and v >= 0 for v in scores.values()))
            for names, summary in r[split]["differences"].items():
                a, b = names.split("_minus_")
                self.assertEqual(summary["people"], 3)
                self.assertAlmostEqual(summary["mean"], scores[a] - scores[b], places=12)

    def test_missing_support_fails(self):
        data = make_trials("p") + make_trials("q", 5)
        for cases in (data, data[:24], [Trial(s, i, "left", 0.5, "left")
                                       for s in ("p", "q") for i in (1, 15)]):
            with self.assertRaises(ValueError):
                study(cases, cutoff=12, draws=0)
