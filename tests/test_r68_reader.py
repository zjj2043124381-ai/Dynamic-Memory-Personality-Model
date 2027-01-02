"""R68 synthetic projection. No respondent file, external catalog or API."""
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from research.round68 import reader as r


K = [0, 5, -1, 2]
U = [1, 6, -1, 1]
MAPPING = [("A", "B", 1), ("C", "D", 2), ("E", "F", 4)]


def sample():
    return dict(IDSCHOOL=[2., 3, 1], IDSTUD=[1, 2., 3],
                A=[1, 2, None], B=[2, 7, 1],
                C=[3, 4, float("nan")], D=[2, None, 0],
                E=[4, 1, -1], F=[4., 9, 2])


def project(frame, country="ZZZ", mode="strict", keys=None):
    with patch.object(r.catalog, "project", return_value=([], [K, K, U] if keys is None else keys)) as p:
        with patch.object(r, "_mapping", return_value=MAPPING):
            rows = r.project(frame, None, country, mode)
        p.assert_called_once_with(None, mode)
        return rows


class ReaderTests(TestCase):
    def test_sort_history_duplicates_and_unscorable(self):
        rows = project(sample())
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], [1, sha256(b"R68|ZZZ|3").hexdigest(), "test",
                                   [], [[K, 1], [U, 0]]])
        self.assertEqual(rows[1][3], [[K, 1], [K, 0], [U, 1]])
        self.assertEqual(rows[1][4], [[K, 0], [K, 1], [U, 1]])
        rows[1][3][0][0][1] = 0
        self.assertEqual(rows[1][3][1][0], K)

    def test_country_and_order(self):
        data = {k: list(reversed(v)) for k, v in sample().items()}
        self.assertEqual(project(data), project(sample()))
        self.assertNotEqual(project(data)[0][1], project(data, "XXX")[0][1])
        self.assertEqual(project(data, mode="geometry"), project(data))

    def test_invalid_choices_never_become_failures(self):
        for value in (True, False, "1", 2.1, 0, 5, -1, float("nan"), float("inf"), None):
            data = sample()
            data["B"][1] = value
            self.assertEqual(len(project(data)), 2)
        for value in (1, 2., 3., 4):
            data = sample()
            data["B"][1] = value
            self.assertEqual(project(data)[-1][-1], [[K, int(value == 1)]])

    def test_roster_and_alignment_fail_closed(self):
        for field, values in (("IDSCHOOL", [1, None, 2]), ("IDSTUD", [2, 2, 3]),
                              ("IDSTUD", [True, 2, 3]), ("IDSTUD", [1, 1.5, 2]), ("F", [2])):
            with self.assertRaises(ValueError):
                project(dict(sample(), **{field: values}))
        bad = sample()
        del bad["C"]
        with self.assertRaisesRegex(ValueError, "required survey"):
            project(bad)
        for keys in ([K], [K, U, [0, 0, 4, 0]]):
            with self.assertRaises(ValueError):
                project(sample(), keys=keys)

    def test_eligibility_before_scoring_header_locations(self):
        h = ["Key ", "Item ID (2024)", "MaxiMUM Points", "Subject", "Grade", "Response Options",
             "Item Type", "Scaling Status", "Item ID\n(2023)"]
        a = [" C ", "v", 1, "S", 8, 4, "MC", "Yes", "u"]
        ignored = [None, None, 1, "S", 8, 3, "MC", "Yes", None]
        self.assertEqual(r._items(iter([h, ignored, a])), [("u", "v", 3)])
        for invalid in ([h, a, a], [h, [""]+a[1:]], [h, ["AB"]+a[1:]], [h+["Key"], a]):
            with self.assertRaises(ValueError):
                r._items(iter(invalid))

    def test_no_access_to_nontarget_columns(self):
        class KeepOnly(dict):
            def __getitem__(self, name):
                if name not in self:
                    raise AssertionError("irrelevant column accessed")
                return super().__getitem__(name)
        self.assertEqual(project(KeepOnly(sample())), project(sample()))
