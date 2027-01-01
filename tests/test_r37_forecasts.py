from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dmpm.account_holdout import (CAPS, cohort, evaluate, is_dev, load_external,
                                   metering, summarize_costs, score_matrix)
from dmpm.recovery_forecast import ARMS, Forecast
from dmpm.replay_check import challenge, check

try:
    import numpy as np
except ImportError:
    np = None


class ForecastTests(unittest.TestCase):
    def test_batch_order_and_initial_state(self):
        b = [(1, 1), (0, 0), (1, 0)]
        for policy in ARMS:
            a, c = Forecast(policy), Forecast(policy)
            self.assertEqual(a.predict(1), 5000)
            a.update(b)
            c.update(reversed(b))
            self.assertEqual([a.predict(i) for i in (0, 1)],
                             [c.predict(i) for i in (0, 1)])
        a = Forecast()
        a.update(b)
        self.assertEqual([a.predict(0), a.predict(1), a.q], [4031, 4447, 4791])

    def test_risk_adapts_after_feedback(self):
        a, u = Forecast(), Forecast("uniform")
        for _ in range(12):
            a.update([(0, 1)])
            u.update([(0, 1)])
        self.assertEqual(len(a.window), 8)
        self.assertNotEqual(u.predict(1), a.predict(1))
        before = list(a.risks)
        a.predict(0)
        self.assertEqual(before, a.risks)
        self.assertFalse(u.ops["risk_writes"])

    def test_no_within_timestamp_leak(self):
        prefix = [(0, 1)]*11
        actual = evaluate([(0, prefix), (1, [(0, 0), (0, 1)])], "full")[0]
        pre = 120000//13
        self.assertEqual(actual, [pre**2 + (10000-pre)**2, 2, 0, 0])

    def test_day_boundary_and_whole_prefix(self):
        person = [(0, [(1, 0)]*9), (42, [(0, 1)]*4),
                  (86399, [(0, 1)]), (86400, [(1, 1)]*2)]
        self.assertEqual(evaluate(person, "window8")[0][1::2], [3, 2])

    def test_invalid(self):
        for p in ([], [(1, [(0, 1)]*10)], [(0, [(1, 1)]*11), (0, [(0, 1)])]):
            with self.assertRaises(ValueError):
                evaluate(p, "adaptive")
        for batch in ([], [(1, True)], [(2, 0)], [(0, -1)]):
            with self.assertRaises(ValueError):
                Forecast().update(batch)
        with self.assertRaises(ValueError):
            Forecast("oracle")

    def test_whole_accounts(self):
        dev = next(i for i in range(200) if is_dev(i))
        test, excluded = [i for i in range(200) if not is_dev(i)][:2]
        rows = [(test, k, 4, 1+k//10) for k in range(11)]
        rows += [(dev, 0, 1, 1), (excluded, 0, 3, 1)]
        movies = {k: k % 2 for k in range(11)}
        data, counts = cohort(rows, movies)
        self.assertEqual(data, cohort(rows[::-1], movies)[0])
        self.assertEqual((counts["eligible_people"], counts["development_people"],
                          counts["excluded_people"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            cohort(rows + rows[-1:], movies)

    def test_fail_closed_archive(self):
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "bad.zip"
            fake.write_bytes(b"no")
            with self.assertRaisesRegex(ValueError, "wrong MovieLens"):
                load_external(fake)

    def test_replay_challenge(self):
        with patch("dmpm.replay_check.shutil.which", return_value=None):
            result = check()
            self.assertEqual(result["batches"], 3288)
            self.assertEqual(result["python_sha256"],
                             "d1d1e54af60bd520520b03037d94000c15acc22ff0faaceeb134bbb686d7039a")
            self.assertIsNone(result["byte_equal"])
            self.assertEqual(result["release_gate"], "BLOCKED")
            self.assertNotEqual(result["python_sha256"], check(challenge(37))["python_sha256"])
            with self.assertRaises(RuntimeError):
                check([[[ (0, 1) ]]], require=True)


class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(elapsed_ns=10**9, peak_rss_bytes=2**28, write_bytes=2**20,
                        cpu_ns=10, read_bytes=22, persisted_bytes=20, payload_bytes=12,
                        input_digest="fixed", output_digest="stable", ops={})

    def test_once_only(self):
        self.assertEqual(metering(self.row)["units"], 1.25+1/1024)
        self.assertEqual(metering(self.row), metering(dict(self.row, cpu_ns=10**8)))
        for name, cap in CAPS.items():
            self.assertEqual(metering(dict(self.row, **{name: cap}))["violations"], [])
            self.assertEqual(metering(dict(self.row, **{name: cap+1}))["violations"], [name])

    def test_missing_is_not_free(self):
        for v in (False, None, 0, -1, float("nan")):
            self.assertIsNone(metering(dict(self.row, write_bytes=v))["units"])

    def test_budget_mismatch(self):
        data = {k: [dict(self.row, repetition=n) for n in range(3)] for k in ARMS}
        self.assertTrue(summarize_costs(data)["comparable_under_caps"])
        data["adaptive"][1]["peak_rss_bytes"] = None
        self.assertFalse(summarize_costs(data)["comparable_under_caps"])
        data["uniform"][0]["input_digest"] = "changed"
        with self.assertRaises(ValueError):
            summarize_costs(data)

    @unittest.skipIf(np is None, "requires NumPy")
    def test_same_denominators(self):
        data = {name: [[1, 3, 0, 0], [2, 4, 1, 2]] for name in ARMS}
        self.assertEqual(score_matrix(data, 2)[0].shape, (1, len(ARMS)))
        data["context"][1][1] = 5
        with self.assertRaises(ValueError):
            score_matrix(data)


@unittest.skipIf(np is None, "requires NumPy")
class RiskTests(unittest.TestCase):
    def test_fractional_boundary(self):
        from dmpm.person_risk import cvar95
        self.assertAlmostEqual(cvar95([1, .4]+[0]*28), .8)
        self.assertEqual(cvar95([-1, -.2]), -.2)
        self.assertEqual(cvar95([.2]*20), .2)
        with self.assertRaises(ValueError):
            cvar95([float("nan")])

    def test_panel(self):
        from dmpm.person_risk import panel
        keys = ([1, 2], ["a", "b"], ["x", "y"])
        rows = [(i, s, m, int(s=="a")) for i in keys[0] for s in keys[1] for m in keys[2]]
        np.testing.assert_equal(panel(rows, *keys), np.full((2, 2), .5))
        for broken in (rows[1:], rows + [rows[0]], rows[:-1]+[(3, "b", "y", 0)]):
            with self.assertRaises(ValueError):
                panel(broken, *keys)

    def test_joint_bounds_and_difference_of_tails(self):
        from dmpm.person_risk import paired_risk
        x = [[.9, .1, .9], [.1, .9, .1]] * 20
        r = paired_risk(x, ("a", "b", "same"), draws=300)
        b = r["contrasts"]["b"]
        self.assertEqual(b["delta_cvar95"]["estimate"], 0)
        self.assertAlmostEqual(b["cvar95_harm"]["estimate"], .8)
        self.assertIsNone(r["contrasts"]["same"]["mean_harm"]["bootstrap_simultaneous"])
        self.assertEqual(r, paired_risk(x, ("a", "b", "same"), draws=300))
        self.assertGreater(r["contrasts"]["same"]["mean_harm"]["bounded_simultaneous"][1], 0)

    def test_quantile_envelope(self):
        from dmpm.person_risk import _dkw_tail
        lo, hi = _dkw_tail(np.zeros(100), .01, 0, 1)
        self.assertAlmostEqual(lo, 0.)
        self.assertAlmostEqual(hi, .2)
        np.testing.assert_allclose(_dkw_tail(np.ones(30), 1, -1, 1), (-1, 1))

    def test_synthetic_no_peeking(self):
        from dmpm.reversal_stress import streams, predict
        source = iter(streams())
        zero = next(source)[2]
        np.testing.assert_equal(zero, next(source)[2])
        change = zero.copy()
        change[:, 40:] = 1-change[:, 40:]
        x, y = predict(zero), predict(change)
        np.testing.assert_equal(x[:, :41], y[:, :41])
        self.assertTrue((x[:, 41] != y[:, 41]).any())
        self.assertTrue(np.all((x >= 0) & (x <= 1)))

    def test_historical_reduction(self):
        from dmpm.archived_risk import rerun
        r = rerun()["simulations"]
        self.assertEqual(r["R36"]["harmed"], 112)
        self.assertAlmostEqual(r["R36"]["mean_harm"], .0514166370)
        self.assertAlmostEqual(r["R36"]["cvar95"]["dynamic_gate"], .2957529339)
        self.assertEqual(r["r36_family"]["release_gate"], "BLOCKED")

    def test_learned_strength_is_causal_in_time(self):
        from dmpm.reversal_stress import adaptive_strength
        x = np.zeros((2, 100))
        x[0, 10:] = 1
        p = adaptive_strength(x)
        np.testing.assert_equal(p[0, :11], p[1, :11])
        self.assertAlmostEqual(p[0, 0], .7)
        self.assertTrue(.5 < p[0, -1] < .9)
        self.assertTrue(.1 < p[1, -1] < .5)

    def test_old_split_is_disjoint(self):
        import json
        from pathlib import Path
        from zipfile import ZipFile
        root = Path(__file__).resolve().parents[1]/"research/round30_36"
        with ZipFile(root/"artifacts/round30.zip") as z:
            data = json.loads(z.read("r30/experiments/exp02/exp02_external_holdout_r30_results.json"))
        ids = [{k for r in data["observations"] if r["split"] == s for k in r["person_ids"]}
               for s in ("train", "holdout")]
        self.assertEqual([len(v) for v in ids], [678, 168])
        self.assertFalse(ids[0] & ids[1])
        other = json.loads((root/"manifests/casino_split_leakage_audit.json").read_bytes())
        self.assertEqual(other["speaker_overlap"]["cross_split_speakers"], 179)
