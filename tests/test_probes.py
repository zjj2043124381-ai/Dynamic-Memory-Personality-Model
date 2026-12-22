from collections import Counter
from itertools import product
from unittest import TestCase

from dmpm.probes import count_bounds, order_census, study


def compatible(n, seen, successes, errors, changed, monotone):
    # Fix which records are positive; exchangeability makes their order irrelevant.
    labels = (1,) * successes + (0,) * (seen - successes)
    outcomes = set()
    for probed in product(range(2), repeat=n):
        if sum(x != y for x, y in zip(probed, labels)) > errors:
            continue
        for direct in product(range(2), repeat=n):
            if monotone and any(x < y for x, y in zip(probed, direct)):
                continue
            if sum(x != y for x, y in zip(probed, direct)) <= changed:
                outcomes.add(sum(direct))
    return outcomes


class ProbeTests(TestCase):
    def test_every_integer_is_attainable_even_with_missingness_and_errors(self):
        for n in range(1, 5):
            for m in range(n + 1):
                for x, e, h, mono in product(range(m+1), range(m+1), range(n+1), (False, True)):
                    lower, upper = count_bounds(x, m, n, errors=e, changed=h, monotone=mono)
                    truth = compatible(n, m, x, e, h, mono)
                    self.assertEqual(set(range(lower, upper+1)), truth, (x, m, n, e, h, mono))

    def test_input_domains(self):
        for args in ((-1, 2, 2), (3, 2, 2), (1, 3, 2), (0, 0, 0), (True, 1, 1), (1., 1, 1)):
            with self.assertRaises(ValueError):
                count_bounds(*args)
        for options in (dict(errors=3), dict(changed=4), dict(errors=-1), dict(changed=1.5),
                        dict(monotone=1)):
            with self.assertRaises(ValueError):
                count_bounds(1, 2, 3, **options)

    def test_same_probed_choices_even_if_missing_records_were_known(self):
        data = study()["probe_only"]
        self.assertEqual(data["probed_difference"], 2)
        self.assertEqual(data["unrestricted"], (-3, 3))
        self.assertEqual(data["monotone"], (-1, 3))
        self.assertEqual(data["monotone_one_treatment_reactor"], (0, 3))
        self.assertEqual([w["unprobed_difference"] for w in data["witnesses"]], [1, -1])
        for world in data["witnesses"]:
            for g in ("control", "treatment"):
                self.assertTrue(all(x <= y for x, y in zip(world[g+"_unprobed"], data[g+"_probed"])))
            self.assertEqual(world["unprobed_difference"],
                             sum(world["treatment_unprobed"]) - sum(world["control_unprobed"]))

    def test_quads_by_person_level_enumeration(self):
        # Separate enumeration with one missing outcome and zero or one bad label.
        possibilities = {}
        for x in range(6):
            labels = (1,)*x + (0,)*(5-x)
            possibilities[x] = {sum(row) for row in product(range(2), repeat=6)
                                if sum(a != b for a, b in zip(labels, row)) <= 1}
        result = order_census()
        freqs = Counter()
        compatible_worlds = 0
        for key in product(range(6), repeat=4):
            stats = []
            for a, b, c, d in product(*(possibilities[k] for k in key)):
                compatible_worlds += 1
                stats.append((d-c) - (b-a))
            freqs["negative" if max(stats) < 0 else
                  "positive" if min(stats) > 0 else "includes_zero"] += 1
        self.assertEqual(freqs, result["sign_of_interaction"])
        self.assertEqual(freqs, dict(positive=35, negative=35, includes_zero=1226))
        self.assertEqual(compatible_worlds, 234256)
        self.assertEqual(compatible_worlds, result["compatible_quadruples"])
        self.assertEqual(result["positive_control_treatment_pairs"], [(0, 4), (0, 5), (1, 5)])
        self.assertEqual(result["example"]["interaction"], (-5, 5))
        self.assertEqual(result["example"]["direct"], (1, 6))
        self.assertEqual(result["example"]["probed"], (1, 6))
