"""Synthetic regression tests for post-recognition choices."""

import csv
import io
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import reminders as r


def event(p, t, chosen, source=None, reward=1, copies=1):
    values = np.zeros((3, 8))
    values[chosen, 0] = 1
    if source is not None:
        values[:, 5] = 2*np.eye(3)[source]-1
        values[:, 6] = values[:, 5]*reward
        values[:, 7] = [.25, -.5, .75]
    return p, t, copies, values


def series():
    rng = np.random.default_rng(7)
    return [event(p, t, rng.integers(3), (p+t) % 3, (-1)**(t+p), 1+(p == 3))
            for p in range(15) for t in (240, 255, 270, 289, 328, 370, 400, 414, 458)]


def csv_data(rows):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["participant_id", "option", "trial_n", *r.FIELDS])
    for p, t, copies, matrix in rows:
        for _ in range(copies):
            for i in (2, 1, 0):
                writer.writerow([p, i+1, float(f"{p}{t}"), *matrix[i]])
    return stream.getvalue()


@unittest.skipIf(np is None, "requires numpy")
class ReminderTests(unittest.TestCase):
    def test_matrix_order_and_duplicates(self):
        rows = [event(87, 413, 2, 0, -1, 2), event(87, 268, 1), event(33, 440, 0, 1)]
        data = r.records(io.StringIO(csv_data(rows)))
        self.assertEqual([v[:3] for v in data], [(0, 268, 1), (0, 413, 2), (1, 440, 1)])
        np.testing.assert_equal(data[1][3], rows[0][3])

    def test_bad_rows(self):
        lines = csv_data([event(87, 240, 2, 0)]).splitlines()
        for raw in ("age\n1", lines[0]+"\n"+lines[1], "\n".join(lines+[lines[-1]]),
                    csv_data([event(8, 480, 1)]), csv_data([event(8, 239, 1)]),
                    csv_data([event(1, 300, 0), event(1, 300, 1)])):
            with self.assertRaises(ValueError):
                r.records(io.StringIO(raw))
        with patch("pathlib.Path.read_bytes", return_value=b"unverified"):
            with self.assertRaisesRegex(ValueError, "pinned"):
                r.read("x")

    def test_history_updates_only_after_scoring(self):
        rows = [event(0, 240, 0, 2), event(0, 246, 1), event(0, 400, 2, 1),
                event(0, 410, 0, 0), event(1, 402, 1, 1)]
        d = r.examples(rows)
        self.assertEqual(d.y.tolist(), [0, 2, 0, 1])
        np.testing.assert_equal(d.x[1, :, 7], [0, 1, 0])
        np.testing.assert_equal(d.x[1, :, 8], [1, 1, 0])
        np.testing.assert_allclose(d.x[1, :, 9], [.4, .4, .2])
        np.testing.assert_equal(d.x[1, :, 13], rows[0][3][:, 7])
        np.testing.assert_equal(d.x[3, :, [7, 8, 13]], 0)
        rows[2] = event(0, 400, 0, 1)
        revised = r.examples(rows)
        np.testing.assert_equal(d.x[:2], revised.x[:2])
        self.assertFalse(np.array_equal(d.x[2], revised.x[2]))
        np.testing.assert_equal(d.x[3], revised.x[3])

    def test_recent_window_and_other_options(self):
        rows = [event(0, 240, 0)]+[event(0, 241+i, 2) for i in range(8)]
        d = r.examples(rows+[event(0, 400, 1, 1, -1)])
        np.testing.assert_equal(d.x[0, :, 8], [0, 0, 8])
        np.testing.assert_equal(d.x[0, :, 14], [.25, .5, .75])
        np.testing.assert_equal(d.x[0, :, 11], [1, -1, 1])
        self.assertEqual(d.source[0], 1)

    def test_ambiguous_predictors(self):
        for col, v in ((0, 1), (1, .2), (3, np.nan), (5, 0), (6, 1), (7, 2)):
            row = event(0, 400, 1, 2)
            row[3][0, col] = v
            with self.assertRaises(ValueError):
                r.examples([row])
        extra = event(0, 410, 2)
        extra[3][2, 7] = .1
        for rows in ([extra], [], [event(0, 410, 2)], [event(0, 410, 0, 2)]*2):
            with self.assertRaises(ValueError):
                r.examples(rows)

    def test_two_axes_of_separation(self):
        d = r.examples(series())
        splits = list(r.splits(d))
        self.assertEqual(len(splits), 5)
        seen = []
        for train, test in splits:
            self.assertFalse(set(d.person[train]) & set(d.person[test]))
            self.assertLess(d.time[train].max(), d.time[test].min())
            seen.extend(test)
        self.assertEqual(sorted(seen), np.flatnonzero(d.time >= 400).tolist())
        for train, test in r.splits(d, True):
            self.assertNotIn(3, d.person[np.r_[train, test]])

    def test_all_models_equivariant_to_renaming(self):
        rows = series()
        original = r.scores(r.examples(rows))
        swapped = r.scores(r.examples([(p, t, n, m[[2, 0, 1]]) for p, t, n, m in rows]))
        for name in r.COLUMNS:
            self.assertAlmostEqual(original["loss"][name], swapped["loss"][name], places=8)

    def test_compare_versions(self):
        a, b = series(), series()
        b[0][3][2, 7] = -.2
        b[0][3][1, 7] = .2
        self.assertEqual(r.compare(a, b), dict(changed_events=1, changed_cells=2))
        b[1][3][0, 4] = -1
        for rows in (b, b[1:]):
            with self.assertRaises(ValueError):
                r.compare(a, rows)

    def test_resampling_and_counts(self):
        data = r.study(series(), 3)
        self.assertEqual(data["omitted"]["people"], 14)
        self.assertEqual(data["main"]["test"], 45)
        self.assertEqual(data["repeated"], 9)
        self.assertEqual(data["probes_repeated"], 9)
        self.assertEqual(data["people_repeated"], 1)
        self.assertEqual(data["early"], 90)
        self.assertEqual(data["rounds"], 3)
        a = r.resample(r.examples(series()), 3)
        np.testing.assert_allclose(data["intervals"]["context"], np.quantile(a[:, 0], [.025, .975]))
        self.assertNotEqual(data["main"]["context_gain"], data["repeated_weight"]["context_gain"])

    def test_invalid_study(self):
        for count in (1, -1, True, 2.2):
            with self.assertRaises(ValueError):
                r.study([], count)
        with self.assertRaisesRegex(ValueError, "held-out"):
            r.scores(r.examples([event(1, 304, 2, 0)]))
        with self.assertRaisesRegex(ValueError, "training"):
            list(r.splits(r.examples([event(1, 400, 0, 1)])))
        with self.assertRaisesRegex(ValueError, "policy"):
            r.scores(r.examples(series()), "double")


if __name__ == "__main__":
    unittest.main()
