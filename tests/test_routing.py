import io
import json
import unittest
from contextlib import redirect_stdout
from fractions import Fraction as F
from itertools import product

from dmpm import routing as r


class RoutingTests(unittest.TestCase):
    def test_expected_marginals_and_dependence(self):
        # E[X1 X2] factors into source and processor agreement moments.
        for same, rho in product((False, True), (0, F(1, 2), 1)):
            cells = r._likelihood(same, rho)
            self.assertEqual(sum(cells.values()), 1)
            for idx in (0, 1):
                self.assertEqual(sum(p for x, p in cells.items() if x[idx] == 1), F(37, 50))
            moment = (1 if same else F(9, 25)) * (rho + (1-rho)*F(16, 25))
            self.assertEqual(sum(a*b*p for (a, b), p in cells.items()), moment)

    def test_only_one_read_when_copies_are_exact(self):
        result = r.evaluate(.5, True, 1)["results"]
        self.assertEqual(result["calibrate"]["rule"], "once")
        self.assertAlmostEqual(result["calibrate"]["brier"], .74*.26)
        for row in result.values():
            self.assertEqual(row["reads"], 1)
            self.assertEqual(row["fixed_two_brier"], row["brier"])

    def test_same_reliability_different_value_of_second_check(self):
        def row(same, rho):
            return r.evaluate(.75, same, rho)["results"]["calibrate"]
        self.assertEqual(row(False, 0)["rule"], "twice")
        self.assertEqual(row(True, 0)["rule"], "conflict")
        self.assertAlmostEqual(row(True, 0)["reads"], 1.428)
        self.assertGreater(row(False, 1)["total"], row(False, 0)["total"])
        self.assertLess(row(True, 0)["total"], row(True, 1)["total"])

    def test_selective_discount_changes_sign_with_context(self):
        a = r.evaluate(1)["results"]
        b = r.evaluate(.5)["results"]
        c = r.evaluate(.25)["results"]
        self.assertEqual(a["keep"], a["calibrate"])
        self.assertLess(a["keep"]["total"], a["ignore"]["total"])
        self.assertEqual(b["ignore"], b["calibrate"])
        self.assertLess(b["ignore"]["total"], b["keep"]["total"])
        self.assertEqual(c["discount"], c["ignore"])
        self.assertLess(c["calibrate"]["total"], c["discount"]["total"])

    def test_full_enumeration_matches_independent_backward_induction(self):
        # Joint masses for observations under today's + and - hypotheses.
        def best(a, b, agree, fee):
            def risk(u, v):
                return u*v/(u+v) if u+v else 0

            def masses(x, z, y):
                return (1 + F(12, 25)*y*(x+z) + x*z*agree)/4

            branches = []
            for x in (-1, 1):
                leaves = [(a*masses(x, z, 1), b*masses(x, z, -1)) for z in (-1, 1)]
                u, v = map(sum, zip(*leaves))
                branches.append(min(risk(u, v), fee*(u+v) + sum(risk(*l) for l in leaves)))
            return min(risk(a, b), fee + sum(branches))

        for q, same, rho, fee in product((0, F(7, 20), F(1, 2), 1),
                                         (False, True), (0, F(2, 3), 1), (0, F(1, 100), 1)):
            a = F(1+3*q, 5)
            moment = (1 if same else F(9, 25)) * (rho + (1-rho)*F(16, 25))
            result = r.evaluate(q, same, rho, fee)["results"]
            oracle = result["calibrate"]["total"]
            self.assertAlmostEqual(oracle, float(best(a, 1-a, moment, fee)))
            self.assertTrue(all(oracle <= v["total"] + 1e-13 for v in result.values()))

    def test_fixed_budget_score_is_not_selected_sample_score(self):
        a = r.evaluate(1, cost=.01)["results"]["keep"]
        b = r.evaluate(1, cost=0)["results"]["keep"]
        self.assertEqual(a["rule"], "conflict")
        self.assertLess(a["reads"], b["reads"])
        self.assertEqual(a["fixed_two_brier"], b["brier"])
        self.assertGreater(a["brier"], b["brier"])

    def test_tie_prefers_stop_and_cost_is_not_charged(self):
        # Independent of the old record, one check reduces risk by .24 squared.
        a = r.evaluate(.5, True, 1, F(36, 625))["results"]["calibrate"]
        self.assertEqual((a["rule"], a["reads"], a["total"]), ("stop", 0, .25))

    def test_invalid_rates_and_source_flag(self):
        for kwargs in ({"stay": True}, {"stay": -.01}, {"coupling": 1.01}, {"cost": -1},
                       {"same_source": 1}, {"stay": float("nan")}, {"cost": float("inf")}):
            with self.assertRaises(ValueError):
                r.evaluate(**kwargs)

    def test_translated_cli_and_stable_json(self):
        self.assertEqual(set(r.LABELS), {"zh-Hans", "zh-Hant", "en", "ja", "es"})
        for lang in r.LABELS:
            stream = io.StringIO()
            with redirect_stdout(stream):
                r.main(["--lang", lang, "--stay", "1/2", "--same-source", "--coupling", "1"])
            self.assertIn(r.RULES[lang][1], stream.getvalue())
            self.assertIn("0.202400", stream.getvalue())
        with redirect_stdout(io.StringIO()) as stream:
            r.main([])
        self.assertEqual(json.loads(stream.getvalue()), r.evaluate())
