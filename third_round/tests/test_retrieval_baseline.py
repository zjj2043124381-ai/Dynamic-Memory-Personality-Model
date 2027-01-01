import json
import unittest

from dmpm.retrieval_baseline import (
    MemoryRecord,
    Query,
    dynamic_q,
    full_read,
    query_value,
    run_synthetic,
    run_suite,
    run_recurrent_q,
    run_equal_budget_baseline,
    run_recurrent_suite,
    select,
    synthetic_data,
    window,
)


class RetrievalBaselineTests(unittest.TestCase):
    def setUp(self):
        self.records = (
            MemoryRecord("old", 0, (1, 0), 1),
            MemoryRecord("recent", 4, (1, 0), -1),
            MemoryRecord("other", 5, (0, 1), 1),
            MemoryRecord("future", 9, (1, 0), 99),
        )
        self.query = Query("q", 5, (1, 0))

    def test_full_read_and_window_respect_temporal_barrier(self):
        full = full_read(self.query, self.records)
        self.assertEqual(full.candidate_ids, ("old", "recent", "other"))
        self.assertNotIn("future", full.candidate_ids)
        short = window(self.query, self.records, size=1)
        self.assertEqual(short.candidate_ids, ("recent", "other"))
        self.assertNotIn("future", short.candidate_ids)

    def test_query_value_and_q_only_differ_when_values_differ(self):
        value = query_value(self.query, self.records)
        q_only = query_value(self.query, self.records, q_only=True)
        self.assertNotEqual(value.score, q_only.score)
        self.assertEqual(value.chosen_path, ("old",))

    def test_dynamic_q_freezes_explicit_q(self):
        first = dynamic_q(self.query, self.records, frozen_q=(0, 1))
        second = dynamic_q(Query("q2", 6, (1, 0)), self.records, frozen_q=(0, 1))
        self.assertEqual(first.query, second.query)
        self.assertTrue(first.frozen_q)

    def test_no_memory_and_random_q_controls(self):
        none = select(self.query, self.records, no_memory=True)
        self.assertEqual((none.score, none.probability, none.candidate_ids), (0.0, .5, ()))
        import random
        a = select(self.query, self.records, random_q=True, rng=random.Random(7))
        b = select(self.query, self.records, random_q=True, rng=random.Random(7))
        self.assertEqual(a.query, b.query)
        self.assertTrue(a.random_q)

    def test_synthetic_selection_path_is_json_safe_and_has_no_outcome(self):
        result = run_synthetic(17, n_records=8, n_queries=4)
        json.dumps(result, allow_nan=False)
        path = result["selection_path"]["dynamic_q"]
        self.assertTrue(path)
        self.assertTrue(all("candidate_ids" in row and "chosen_path" in row for row in path))
        self.assertTrue(all("outcome" not in row and "label" not in row for row in path))

    def test_synthetic_stream_is_deterministic(self):
        self.assertEqual(run_synthetic(3, n_records=6, n_queries=3),
                         run_synthetic(3, n_records=6, n_queries=3))
        data = synthetic_data(3, n_records=6, n_queries=3)
        self.assertEqual(len(data.records), 6)
        self.assertEqual(len(data.queries), len(data.outcomes))

    def test_suite_exposes_all_primary_strategies(self):
        suite = run_suite(5, n_records=5, n_queries=2)
        self.assertEqual(set(suite), {"full_read", "window", "dynamic_q", "query_value"})
        self.assertTrue(all("selection_path" in value for value in suite.values()))

    def test_recurrent_q_respects_budget_and_hides_outcomes(self):
        data = synthetic_data(11, n_records=8, n_queries=6)
        report = run_recurrent_q(data, read_budget=2, window_size=2)
        self.assertLessEqual(report["cost_ledger"]["read_calls"], 2)
        self.assertEqual(report["cost_ledger"]["queries"], 6)
        self.assertTrue(all("outcome" not in row and "label" not in row
                            for row in report["selection_path"]))
        self.assertTrue(all(row["action"] in {"read", "skip"}
                            for row in report["selection_path"]))

    def test_recurrent_q_is_deterministic_and_updates_after_selection(self):
        data = synthetic_data(12, n_records=8, n_queries=6)
        a = run_recurrent_q(data, read_budget=6, window_size=2, alpha=.5)
        b = run_recurrent_q(data, read_budget=6, window_size=2, alpha=.5)
        self.assertEqual(a, b)
        self.assertEqual(a["final_q"]["updates"], 6)
        self.assertGreaterEqual(a["cost_ledger"]["writes"], 0)

    def test_equal_budget_controls_have_matching_query_count(self):
        data = synthetic_data(13, n_records=8, n_queries=6)
        q = run_equal_budget_baseline(data, read_budget=3)
        w = run_equal_budget_baseline(data, strategy="window", read_budget=3,
                                      window_size=2)
        self.assertEqual(q["cost_ledger"]["read_calls"], 3)
        self.assertEqual(w["cost_ledger"]["read_calls"], 3)
        self.assertEqual(len(q["selection_path"]), len(w["selection_path"]))

    def test_recurrent_suite_contains_paired_costed_arms(self):
        suite = run_recurrent_suite(14, read_budget=2, n_records=8, n_queries=4)
        self.assertEqual(set(suite), {"dynamic_q_recurrent",
                                      "query_value_equal_budget",
                                      "window_equal_budget"})
        self.assertTrue(all("cost_ledger" in arm for arm in suite.values()))


if __name__ == "__main__":
    unittest.main()
