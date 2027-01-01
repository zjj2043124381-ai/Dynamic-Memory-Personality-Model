import unittest

from exp06.synthetic import (
    high_surprise_low_value,
    low_surprise_high_value,
    noisy_tv,
    run_counterexample,
    select_top,
    synthetic_counterexamples,
)


class SyntheticTests(unittest.TestCase):
    def test_fixture_shapes_and_reproducibility(self):
        fixtures = synthetic_counterexamples(seed=17)
        self.assertEqual(set(fixtures), {"low_surprise_high_value", "high_surprise_low_value", "noisy_tv"})
        self.assertEqual([e.as_dict() for e in noisy_tv(seed=17)],
                         [e.as_dict() for e in fixtures["noisy_tv"]])
        for events in fixtures.values():
            self.assertEqual(len(events), len({e.event_id for e in events}))
            self.assertTrue(all(0 <= e.surprise <= 1 for e in events))

    def test_surprise_counterexamples_have_oracle_gain(self):
        for events in (low_surprise_high_value(), high_surprise_low_value(), noisy_tv()):
            report = run_counterexample(events, budget=len(events) // 2)
            self.assertGreater(report["oracle_value"]["net_delta_v"],
                               report["surprise"]["net_delta_v"])

    def test_low_surprise_useful_items_are_missed(self):
        events = low_surprise_high_value()
        selected = select_top(events, len(events) // 2, key="surprise")
        self.assertTrue(all(not events[i].informative for i in selected))

    def test_noisy_tv_surprise_pays_for_zero_information(self):
        events = noisy_tv()
        selected = select_top(events, len(events) // 2, key="surprise")
        self.assertTrue(all(events[i].source == "noisy-TV" for i in selected))
        self.assertTrue(all(events[i].value == 0 for i in selected))

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            run_counterexample(high_surprise_low_value(), budget=0)

    def test_oracle_uses_declared_cost_penalty(self):
        events = high_surprise_low_value()
        report = run_counterexample(events, budget=4, cost_penalty=2.0)
        # All costs in this fixture are equal, so the ranking is unchanged,
        # while the reported net value must subtract twice the mean cost.
        self.assertAlmostEqual(report["oracle_value"]["net_delta_v"],
                               report["oracle_value"]["gross_delta_v"] - 2 * report["oracle_value"]["mean_cost"])


if __name__ == "__main__":
    unittest.main()


