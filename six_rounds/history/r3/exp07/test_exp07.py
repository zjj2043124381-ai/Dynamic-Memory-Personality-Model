import unittest
from run_exp07 import apply_retraction, make_items


class RevocationTests(unittest.TestCase):
    def test_cascade_removes_all_paths(self):
        row = apply_retraction(make_items(), "cascade_retraction", {"e0003"})
        self.assertEqual(row["revocation_leakage"], 0.0)

    def test_append_only_leaks(self):
        row = apply_retraction(make_items(), "append_only", {"e0003"})
        self.assertGreater(row["revocation_leakage"], 0.9)

    def test_neighbor_retention(self):
        row = apply_retraction(make_items(), "cascade_retraction", {"e0003"})
        self.assertEqual(row["collateral_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
