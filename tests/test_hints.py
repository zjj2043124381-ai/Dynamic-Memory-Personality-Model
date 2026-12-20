"""Synthetic checks for the first-action study. No student records."""

import csv
import io
import math
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import hints as h


def sample():
    rng = np.random.default_rng(365)
    data = []
    for t in range(64):
        for person in range(50):
            if person % 7 == 0 and t < 42:
                continue
            action = int(rng.random() < .1+.1*(person % 3))
            data.append(h.Trial(len(data), person, person % 22, t//5,
                                h.TYPES[(t+person) % 4], t % 4+1, action))
    return data


def trial(i, action=0):
    return h.Trial(i, 100, 20, 40, "fill_in", 2, action)


def make_csv(items):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=[*h.REQUIRED, "correct", "hint_count"])
    writer.writeheader()
    row = dict(zip(h.REQUIRED, ["7", "100", "20", "40", "fill_in", "1", "tutor", "2", "0"]))
    for update in items:
        writer.writerow({**row, **update})
    f.seek(0)
    return f


@unittest.skipIf(np is None, "optional NumPy dependency")
class HintTests(unittest.TestCase):
    def test_input_and_cuts(self):
        f = make_csv([{"order_id": 92}]*369+[
            {"order_id": 9, "first_action": 1, "correct": 0, "hint_count": 5},
            {"order_id": 1, "correct": 1}, {"order_id": 5, "original": 0},
            {"tutor_mode": "test"}, {"hint_total": 0}, {"first_action": 2},
            {"user_id": ""}, {"order_id": 6}, {"order_id": 6}])
        rows, flow = h.records(f)
        self.assertEqual(rows, [trial(1), trial(9, 1)])
        self.assertEqual(flow, dict(total=378, preview=369, included=2, ambiguous=2,
                                    mode=2, unavailable=1, other_action=1, missing_key=1))
        self.assertEqual(h.records(make_csv([{"correct": 1, "hint_count": 3}]), 0)[0],
                         h.records(make_csv([{"correct": 0, "hint_count": 0}]), 0)[0])

    def test_reject_ambiguous_input(self):
        with self.assertRaises(ValueError):
            h.records(io.StringIO("wrong,header\n"))
        with self.assertRaises(ValueError):
            h.design([trial(5), trial(5)])
        with self.assertRaises(ValueError):
            h.design([trial(8), trial(1)])
        with patch("pathlib.Path.read_bytes", return_value=b"fake"):
            with self.assertRaisesRegex(ValueError, "checksum"):
                h.read("file")

    def test_matches_direct_sum_at_band_boundaries(self):
        history = h.History()
        values = []
        for i in range(83):
            for j, half in enumerate((4, 16)):
                mass = num = 0.
                for lo, hi in ((4, 8), (8, 24), (24, len(values))):
                    band = values[lo:hi]
                    for k, outcome in enumerate(band, lo):
                        w = 2**(-k/half)
                        mass += w
                        num += w*(outcome - sum(band)/len(band))
                self.assertAlmostEqual(history.residual(j), num/(1+mass), places=13)
            values.insert(0, int(i % 3 == 0))
            history.add(trial(i, values[0]))

    def test_swap_preserves_base_and_constant_band_vanishes(self):
        def features(at):
            history = h.History()
            for i in range(30):
                history.add(trial(i, int(i in at)))
            return np.array(history.features(trial(30)))
        for left, right in ((25, 22), (21, 6), (5, 0)):
            u, v = features([left]), features([right])
            np.testing.assert_array_equal(u[:-2], v[:-2])
            self.assertTrue(np.all(u[-2:] > v[-2:]))
        np.testing.assert_allclose(features(range(30))[-2:], 0, atol=1e-14)

    def test_first_predict_then_update(self):
        data = [trial(t) for t in range(40)]
        before = h.design(data)
        data[30] = trial(30, 1)
        after = h.design(data)
        np.testing.assert_array_equal(after.x[:31], before.x[:31])
        self.assertEqual(after.x[31, 0], 1.)
        np.testing.assert_array_equal(np.bincount(after.stage), [24, 6, 10])
        fixed = h.design(data, freeze=True)
        np.testing.assert_array_equal(fixed.prior[30:], np.full(10, 30))
        np.testing.assert_array_equal(fixed.x[30:], h.design(
            [trial(t) for t in range(40)], freeze=True).x[30:])

    def test_separate_people_and_assignments(self):
        docs = [trial(1, 1), trial(2)._replace(person=12), trial(3)._replace(assignment=1),
                trial(4)._replace(assignment=1), trial(5)]
        x = h.design(docs).x
        self.assertEqual(x[1, 4], 0)
        self.assertEqual(x[2, 4], 1)
        self.assertEqual(x[2, 16], .5)
        self.assertEqual(x[3, 14], 1)
        self.assertEqual(x[4, 14], 0)
        self.assertEqual(x[4, 16], 2/3)

    def test_person_and_school_folds(self):
        data = sample()
        data[0] = data[0]._replace(school=301)
        b = h.design(data)
        for block in (False, True):
            seen = np.zeros(len(data), int)
            for first, later in h.splits(b, school=block):
                self.assertTrue(np.all(b.stage[first] == 0))
                self.assertTrue(np.all(b.stage[later] > 0))
                self.assertFalse(set(b.person[first]) & set(b.person[later]))
                if block:
                    self.assertNotIn(data[0].person, b.person[first | later])
                    self.assertFalse(set(b.school[first]) & set(b.school[later]))
                seen[later] += 1
            valid = (b.stage > 0)
            if block:
                valid &= (b.person != data[0].person)
            np.testing.assert_array_equal(seen, valid.astype(int))

    def test_catalog_sensitivity(self):
        data = [trial(i) for i in range(27)]
        before = h.design(data)
        data[-1] = trial(26)._replace(available=20)
        after = h.design(data)
        self.assertNotEqual(before.x[-1, 9], after.x[-1, 9])
        np.testing.assert_array_equal(h.flexible(before), h.flexible(after))

    def test_cluster_and_individual_weights(self):
        b = h.design([trial(0), trial(1), trial(2)._replace(person=300)])
        loss = {"base": np.array([0., 0., 4.]), "both": np.ones(3)}
        record = h.summary(b, loss, np.ones(3, bool), draws=205)
        self.assertEqual(record["gain"], 1)
        self.assertAlmostEqual(record["by_row"], 1/3)
        self.assertEqual(record["positive"], 1)
        self.assertEqual(record["by_school_ci"], [1, 1])
        self.assertEqual(record["by_person_ci"], [-1, 3])

    def test_future_action_changes_no_previous_score(self):
        data = sample()
        b = h.design(data)
        losses = h.score(b)
        data[-1] = data[-1]._replace(action=1-data[-1].action)
        changed = h.score(h.design(data))
        for key in losses:
            np.testing.assert_allclose(changed[key][:-1], losses[key][:-1],
                                       rtol=1e-13, equal_nan=True)

    def test_comparable_rows_and_real_scoring(self):
        report = h.evaluate(sample(), draws=99)
        a, b = report["rolling_matched"], report["frozen"]
        for key in ("rows", "people", "schools", "hints"):
            self.assertEqual(a[key], b[key])
        for name in ("test", "validation", "same_assignment", "changed_assignment",
                     "early_history", "expanded", "school_holdout"):
            item = report[name]
            self.assertGreater(item["rows"], 0)
            self.assertAlmostEqual(item["gain"], item["loss"]["base"]-item["loss"]["both"])
            self.assertTrue(all(math.isfinite(v) for v in item["loss"].values()))
        self.assertEqual(report["test"]["rows"],
                         report["same_assignment"]["rows"]+report["changed_assignment"]["rows"])
        self.assertEqual(set(report["test"]["loss"]),
                         {"base", "both", "last_three", "four", "sixteen", "context"})
