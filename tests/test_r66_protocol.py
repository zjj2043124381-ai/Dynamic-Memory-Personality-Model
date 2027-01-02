"""Boundary tests for R66 shared evaluation and anonymous sample custody."""
import unittest

from research.round66 import evaluate as e, source, meter, anonymous


class Study(unittest.TestCase):
    def test_early_breach_is_not_erased(self):
        rows = {"m": [.1, 0.], "c": [.06, .5], "d": [.1, .1]}
        self.assertEqual(e.prefix(rows, "m", ("c", "d")), ["c"])
        rows["m"] = [.068, 0.]
        self.assertEqual(e.prefix(rows, "m", ("c", "d")), [])

    def test_short_means_and_harm_must_both_pass(self):
        def check(v):
            return e.guard({"n": 2, "paired": {"q": v}}, ("q",))
        self.assertFalse(e.guard({"n": 0}, ("q",)))
        base = dict(harm_rate=.5, gap=0., paired_cvar05=.01)
        self.assertTrue(check(base))
        for k in base:
            self.assertFalse(check(dict(base, **{k: base[k]+1.e-6})))

    def test_zero_upper_and_ties_fail(self):
        b = dict(mean={"upper": 0.}, paired={"upper": .01}, tail={"upper": .001},
                 incidence={"upper": .5}, bank_means={"A": -.1, "B": 0.})
        result = e.criteria(dict(gap=-.1, worst_deletion=0.), b, .3, .3)
        self.assertEqual({k for k, v in result.items() if not v},
                         {"deletion", "upper", "harm", "parity"})

    def test_missing_sampling_cells_fail(self):
        rows = [[1, "p", 1, 0, 1], [2, "q", 1, 1, 2]]
        source._validate(rows, 2, 2, 1)
        for j in (0, 1, 3):
            bad = [r.copy() for r in rows]
            bad[1][j] = bad[0][j]
            with self.assertRaises(ValueError):
                source._validate(bad, 2, 2, 1)

    def test_roster_is_not_positionally_aligned(self):
        with self.assertRaises(ValueError):
            e._design([[1, "p", 1, 0, 1.]], [[3, "p"]], {}, "mem", ("q",))
        with self.assertRaises(ValueError):
            e._design([[1, "p", 1, 0, 1.]], [[1, "q"]], {}, "mem", ("q",))

    def test_meter_rejects_incomplete_or_wrong_lock(self):
        d = dict(status="PARTIAL", release="BLOCKED", protocol=meter.REG,
                 models={"1": {k: None for k in anonymous.ARMS}})
        meter._check(anonymous, d, meter.REG)
        with self.assertRaises(ValueError):
            meter._check(anonymous, d, "0"*40)
        del d["models"]["1"]["equal"]
        with self.assertRaises(ValueError):
            meter._check(anonymous, d, meter.REG)

    def test_wrong_projection_or_family(self):
        with self.assertRaises(ValueError):
            source.project({"items": [[1, 2, 3, 4]]}, None, "dev", "test")
        with self.assertRaises(ValueError):
            e.evaluate({"stage": "test"}, [], {}, {}, seed=1)
        with self.assertRaises(ValueError):
            e.evaluate({"stage": "validation"}, [], {}, {k: False for k in anonymous.ARMS[1:]}, seed=1)
