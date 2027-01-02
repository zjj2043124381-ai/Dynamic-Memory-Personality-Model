"""No private data required to inspect the frozen release."""
from unittest import TestCase
from copy import deepcopy
from unittest.mock import patch
from research.round95 import verify


class R95Evidence(TestCase):
    def test_release(self):
        verify.check()
        result = verify.archive.load("results")
        self.assertFalse(result["joint"])
        p = result["panels"]
        self.assertEqual(sum(x["counts"]["scored"] for x in p.values()), 7571)
        self.assertEqual(sum(x["counts"]["forecasts"] for x in p.values()), 82534)
        for x in p.values():
            self.assertFalse(x["short_pass"])
            self.assertFalse(x["joint"])
            self.assertFalse(x["gates"]["full"]["prediction"])
            self.assertGreater(x["prefixes"]["full"], 0)
            self.assertGreater(x["gates"]["full"]["contrast"]["gap"], 0)
            self.assertLess(x["gates"]["logit"]["contrast"]["gap"], 0)
            self.assertEqual(x["prefixes"]["logit"], 0)

    def test_changed_record(self):
        load = verify.archive.load
        for kind in ("arm", "charge", "joint", "clock"):
            def mutate(name):
                out = deepcopy(load(name))
                if name == "results":
                    group = out["panels"]["SGP"]
                    if kind == "arm":
                        del group["gates"]["own"]
                    if kind == "charge":
                        group["actions"]["counts"]["matched"]["fee"] = 0.
                    if kind == "joint":
                        group["gates"]["full"]["joint"] = True
                if kind == "clock" and name == "budget_mar":
                    out["full"]["arms"]["double"]["runs"].pop()
                return out
            with patch.object(verify.archive, "load", side_effect=mutate):
                with self.assertRaises(ValueError):
                    verify.check()
