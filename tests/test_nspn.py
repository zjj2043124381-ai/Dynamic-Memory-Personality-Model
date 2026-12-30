"""The transfer cohort is fixed by dates of observation, never score."""
import csv
import io
import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import nspn as t


@unittest.skipIf(np is None, "requires numpy and scipy")
class TransferTests(unittest.TestCase):
    @staticmethod
    def data(rows):
        fp = io.StringIO(newline="")
        writer = csv.writer(fp)
        writer.writerow(t.FIELDS)
        writer.writerows(rows)
        return fp.getvalue().encode()

    @staticmethod
    def row(person, visit, trial, a=1, s=2, reward=0):
        return [person, visit, trial, a, 2, .33, .52, reward, int(a != s), s]

    def records(self, people):
        return [self.row(i, j, k) for i in range(1, people+1)
                for j in (1, 2) for k in range(2, t.STOP[j-1]+1)]

    def test_strict_alignment_and_no_gap_compaction(self):
        rows = self.records(4)
        for i, j, k in ((1, 1, 121), (2, 2, 151), (3, 2, 152)):
            rows.remove(self.row(i, j, k))
        # The later visit has enough rows in total for all four people.
        pairs, counts = t.contiguous(t.parse(self.data(rows)))
        self.assertEqual(counts, (4, 3, 3, 2))
        self.assertEqual(pairs[0][0].shape, (120, 3))
        self.assertEqual(pairs[0][1].shape, (150, 3))
        self.assertTrue((pairs[0][1] == [1, -1, -1]).all())
        with self.assertRaises(ValueError):
            t.cohort(self.data(rows))

    def test_order_and_transition_consistency(self):
        a, b = self.row(9, 1, 2), self.row(9, 2, 2)
        wrong = b.copy()
        wrong[-2] = 0
        for rows in ([a], [a, a, b], [self.row(9, 1, 3), a, b],
                     [a, wrong], [a, self.row(9, 2, 202)],
                     [a, self.row(9, 2, 5, reward=2)], [a, b[:-1]]):
            with self.assertRaises(ValueError):
                t.parse(self.data(rows))

    def test_keys_never_features(self):
        rows = self.records(1)
        changed = [row.copy() for row in rows]
        for row in changed:
            row[0] = 91
            row[4:7] = [1, .65, .73]
        for label in (0, 1):
            clean = t.contiguous(t.parse(self.data(rows)))[0][0][label]
            other = t.contiguous(t.parse(self.data(changed)))[0][0][label]
            np.testing.assert_array_equal(clean, other)

    def test_prior_relabeling_is_an_involution(self):
        rows = self.records(1)
        rows[0] = self.row(1, 1, 2, a=2, s=2, reward=1)
        pairs, _ = t.contiguous(t.parse(self.data(rows)))
        flipped = t.recode(pairs)
        np.testing.assert_array_equal(flipped[0][0][0], [1, 1, 1])
        np.testing.assert_array_equal(flipped[0][1], pairs[0][1])
        np.testing.assert_array_equal(t.recode(flipped)[0][0], pairs[0][0])
        np.testing.assert_array_equal(flipped[0][0][:, :2].prod(1),
                                      pairs[0][0][:, :2].prod(1))

    def test_confirmation_uses_only_observed_prefix(self):
        rng = np.random.default_rng(61)
        old = rng.choice([-1., 1.], (120, 3))
        new = rng.choice([-1., 1.], (150, 3))
        changed = new.copy()
        changed[50:] *= -1.
        g = t.review.r.g
        for name in t.review.st.BASES:
            cols = g.v.l.designs(old, (name,))[name].shape[1]
            grid = g.widened([(old, new), (old, changed)], np.zeros(cols), name)[0]
            # Features at choice 50 can use only earlier outcomes.
            np.testing.assert_allclose(grid[0][0, :51], grid[0][1, :51], atol=1.e-12)
            changed_old = g.widened([(-old, new)], np.zeros(cols), name)[0]
            np.testing.assert_allclose(grid[0][0, :, 0], changed_old[0][0, :, 0],
                                       atol=1.e-12, rtol=0)
