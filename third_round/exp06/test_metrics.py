import unittest

from exp06.metrics import (
    binary_rates,
    delta_v,
    evi_components,
    evaluate_budget,
    ffr,
    frr,
    net_benefit,
)


class ErrorRateTests(unittest.TestCase):
    def test_ffr_and_frr_have_different_denominators(self):
        rates = binary_rates([1, 1, 0, 0, 0], [1, 0, 1, 0, 1])
        self.assertEqual((rates.tp, rates.tn, rates.fp, rates.fn), (1, 1, 2, 1))
        self.assertAlmostEqual(rates.ffr, 2 / 3)
        self.assertAlmostEqual(rates.frr, 1 / 2)
        self.assertAlmostEqual(ffr([1, 1, 0, 0, 0], [1, 0, 1, 0, 1]), 2 / 3)
        self.assertAlmostEqual(frr([1, 1, 0, 0, 0], [1, 0, 1, 0, 1]), 1 / 2)

    def test_missing_class_is_explicit(self):
        with self.assertRaises(ValueError):
            binary_rates([1, 1], [1, 0])
        rates = binary_rates([1, 1], [1, 0], zero_division="zero")
        self.assertEqual(rates.tp, 1)
        self.assertEqual(rates.frr, 0.5)

    def test_bad_alignment_and_nonbinary_values(self):
        with self.assertRaises(ValueError):
            binary_rates([1, 0], [1])
        with self.assertRaises(ValueError):
            binary_rates([1, 2], [1, 0])


class EviTests(unittest.TestCase):
    def test_perfect_information_and_cost(self):
        utility = [[1.0, 0.0], [0.0, 1.0]]
        out = evi_components([0.5, 0.5], utility)
        self.assertAlmostEqual(out["baseline"], 0.5)
        self.assertAlmostEqual(out["gross_evi"], 0.5)
        out = evi_components([0.5, 0.5], utility, info_cost=0.6)
        self.assertAlmostEqual(out["net_evi"], -0.1)

    def test_uninformative_signal_has_zero_evi(self):
        utility = [[1.0, 0.0], [0.0, 1.0]]
        out = evi_components([0.5, 0.5], utility, [[1, 1], [1, 1]])
        self.assertAlmostEqual(out["gross_evi"], 0.0)

    def test_signal_rows_are_normalized_by_state(self):
        utility = [[1.0, 0.0], [0.0, 1.0]]
        one = evi_components([0.5, 0.5], utility, [[1, 0], [0, 1]])
        scaled = evi_components([0.5, 0.5], utility, [[4, 0], [0, 2]])
        self.assertAlmostEqual(one["net_evi"], scaled["net_evi"])


class NetValueTests(unittest.TestCase):
    def test_delta_v_subtracts_cost_penalty(self):
        self.assertAlmostEqual(
            net_benefit([2, 4], [1, 1], cost=[0.5, 1], cost_penalty=2),
            0.5,
        )
        self.assertAlmostEqual(delta_v([2, 4], [1, 1], cost=[0.5, 1], cost_penalty=2), 0.5)

    def test_selected_mask_and_total(self):
        self.assertAlmostEqual(
            net_benefit([3, 100], [0, 0], cost=[1, 1], selected=[True, False]),
            2,
        )
        self.assertAlmostEqual(
            net_benefit([3, 100], [0, 0], cost=[1, 1], selected=[True, False], normalize=False),
            2,
        )

    def test_budget_uses_observable_score(self):
        result = evaluate_budget([1, 10, 2], 0, [0, 0, 0], budget=1, scores=[.9, .1, .8])
        self.assertEqual(result["indices"], [0])
        self.assertAlmostEqual(result["gross_delta_v"], 1)


if __name__ == "__main__":
    unittest.main()


