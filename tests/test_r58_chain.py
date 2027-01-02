"""Minimal R58 cross-block non-composability examples, all synthetic."""
import json
import unittest
from unittest.mock import patch

from dmpm import recoverable as m
from research.round58 import chain


def model(preferred):
    values = {a: [.002 if a == preferred else .001, 0., 0.] for a in m.BRANCHES}
    prior = dict(weights=[float(p == .5) for p in m.GRID], home=0.)
    return dict(prior=prior, table={f"{s}/{j}/pool": values
                                    for s in (-1, 1) for j in range(3)})


def row(bits):
    return (897654, [(0, int(y)) for y in bits])


class ChainTests(unittest.TestCase):
    def test_two_blocks_are_needed_and_sufficient(self):
        # Two cold forecasts, three in block one, one in block two.
        for bits, arm in (("0001110", "hold"), ("0001100", "reselect")):
            out = chain.report([row(bits), row(bits[:-1]), row("01")], model("exit"))
            self.assertEqual(out["all"], out["short"])
            self.assertEqual(out["all"]["people"], 3)
            b = out["all"]["branches"]
            self.assertEqual((b[arm]["reserve_breaches"], b[arm]["end_breaches"]), (1, 1))
            self.assertAlmostEqual(b[arm]["max_matched_reserve"]*1e6, 7600.25)
            self.assertAlmostEqual(b[arm]["max_chained_reserve"]*1e6, 7600.25+3039)
            self.assertEqual(b["chosen"]["reserve_breaches"], 0)
            self.assertAlmostEqual(b["chosen"]["max_block_end"]*1e6, 6078)

    def test_reservation_can_fail_without_end_breach(self):
        out = chain.report([row("0001111")], model("exit"))
        b = out["short"]["branches"]["hold"]
        self.assertEqual((b["reserve_breaches"], b["end_breaches"]), (1, 0))
        self.assertAlmostEqual(b["max_block_end"]*1e6, 7600.25)

    def test_early_exit_can_forfeit_replenishment(self):
        out = chain.report([row("0001001001")], model("hold"))
        self.assertIsNone(out["short"])
        b = out["all"]["branches"]
        self.assertAlmostEqual(b["exit"]["max_block_end"]*1e6, 3*3039)
        self.assertEqual(b["chosen"]["end_breaches"], 0)
        self.assertNotIn("897654", json.dumps(out, allow_nan=False))

    def test_declines_charge_once_per_block(self):
        mod = model("exit")
        for v in mod["table"].values():
            v["exit"] = [0., 1., .1]
        out = chain.report([row("0000000")], mod)
        for b in out["all"]["branches"].values():
            self.assertAlmostEqual(b["max_block_end"], 2*m.PROBE)

    def test_reject_invalid_inputs_and_tampered_forks(self):
        with self.assertRaises(ValueError):
            chain.report([], model("hold"))
        with self.assertRaises(ValueError):
            chain.report([row("1")], model("exit"))
        for bound, message in ((.009, "unsafe local"), (.001, "chosen path")):
            with patch.object(chain, "_fork", return_value=dict(gain=0., max_reserve=bound)):
                with self.assertRaisesRegex(ValueError, message):
                    chain.report([row("1110")], model("hold"))
