import unittest

from dmpm.withdrawal_probe import crash_trial, stale_reader, STAGES


class TestWithdrawal(unittest.TestCase):
    def test_kill_points(self):
        for stage in STAGES:
            with self.subTest(stage=stage):
                result = crash_trial(stage)
                self.assertEqual(result["recovered_ids"],
                                 [1, 2, 3, 4] if stage == "before_commit" else [4])
                self.assertTrue(result["backup_still_contains_marker"])
                self.assertFalse(result["after_retry_and_checkpoint_hits"])
                self.assertFalse(result["after_close_hits"])
                self.assertEqual("store.db" in result["before_reopen_hits"],
                                 stage != "after_checkpoint")

    def test_reader(self):
        record = stale_reader()
        self.assertEqual(record["old_reader_ids"], [1, 2, 3, 4])
        self.assertEqual(record["writer_ids"], [4])
        self.assertTrue(record["checkpoint_busy"])
        self.assertIn("store.db", record["pinned_hits"])
        self.assertTrue(record["retry_checkpoint"])
        self.assertEqual(record["refreshed_ids"], [4])
        self.assertFalse(record["drained_hits"])

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            crash_trial("unknown")
