import json
import unittest
from itertools import product
from math import sqrt
from statistics import fmean, stdev

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None
else:
    from dmpm import design as d


def _probability(name, days, b, g, h):
    """Independent evaluator for direct Bernoulli likelihoods."""
    t = np.array(days)[None, :, None] / np.reshape(h, (-1, 1, 1))
    curve = {
        "single": lambda x: 2. ** (-x),
        "dual": lambda x: (8. ** (-x) + (7 / 8) ** x) / 2,
        "hyperbolic": lambda x: 1 / (1 + x),
        "stretched": lambda x: 2. ** (-(x ** .55)),
    }
    if name == "weak_dual":
        name, g = "dual", .08
    z = np.reshape(b, (-1, 1, 1)) + np.reshape(g, (-1, 1, 1)) * [-1., 1.] * curve[name](t)
    return 1 / (1 + np.exp(-z))


def _full_kl(days):
    """No symmetry shortcut. Both intercept signs and every rival triple."""
    params = np.array(list(product(*d.GRID)))
    rival = {k: _probability(k, days, *params.T) for k in d.FAMILIES}
    values = []
    for name, b, g, h in product(d.FAMILIES, *d.DEVELOPMENT):
        p = _probability(name, days, b, g, h)

        def distance(q):
            kl = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
            return kl.mean(axis=(1, 2)).min()

        values.append(min(distance(q) for k, q in rival.items() if k != name))
    return fmean(values)


@unittest.skipIf(np is None, "optional NumPy study")
class DesignTests(unittest.TestCase):
    def test_freeze_and_profiled_kl(self):
        days, trace = d._freeze()
        self.assertEqual(days, (0, 3, 4, 15, 16, 48, 55, 64, 128))
        self.assertEqual(len(days), len(set(days)))
        self.assertEqual(len(days), len(d.LOG_DAYS))
        self.assertEqual(len(trace), len(days) - 1)
        self.assertTrue(all(x <= y + 1e-14 for x, y in zip(trace, trace[1:])))
        for schedule, score in ((d.LOG_DAYS, trace[0]), (days, trace[-1])):
            self.assertAlmostEqual(score, _full_kl(schedule), places=13)
        for dev, evaluation in zip(d.DEVELOPMENT, d.EVALUATION):
            self.assertFalse(set(dev) & set(evaluation))

    def test_structural_alias_and_zero_gain(self):
        # At 0 and the common true half-life, even nonzero signal gives no
        # information about which family generated the two response laws.
        for k in (*d.FAMILIES, "stretched"):
            z = d._logits(k, [0, 7], .45, 2.4, 7)
            np.testing.assert_allclose(z, [[-1.95, 2.85], [-.75, 1.65]])
        # If every probe is immediate, the freely fitted families also coincide.
        winners, _ = d._evaluate((0,) * len(d.LOG_DAYS), *d._draws(31, 8))
        self.assertTrue(np.all(winners == d.DECISIONS.index("unresolved")))
        # With exactly balanced outcomes at every signed delay, g=0 and the
        # first h selected by the tie rule must not register as an h endpoint.
        counts = np.full((2, len(d.WORLDS), len(d.LOG_DAYS), 2), d.REPEATS / 2)
        ids = np.stack([d._fit(d._logits(k, d.LOG_DAYS, *d._PARAMS.T), counts)
                        for k in d.FAMILIES], axis=-1)
        for row in d._edges(ids).values():
            for edges in row.values():
                self.assertEqual(edges["g_zero"], 2)
                self.assertEqual(edges["h_low"] + edges["h_high"], 0)
        ids[0] = len(d.GRID[2])
        ids[1] = len(d._PARAMS) - 1
        self.assertEqual(d._edges(ids)["stretched"]["dual"],
                         dict(b_low=1, b_high=1, g_high=1, g_zero=0, h_low=1, h_high=1))

    def test_fits_and_holdout_against_direct_bernoulli_loss(self):
        theta, train, test = d._draws(91, 4)
        self.assertFalse(np.array_equal(train, test))
        self.assertEqual(train.shape, (4, 1, 9, 2, 16))
        params = np.array(list(product(*d.GRID)))
        for days in (d.LOG_DAYS, d._freeze()[0]):
            winners, selected = d._evaluate(days, theta, train, test)
            _, changed = d._evaluate(days, theta, train, 1 - test)
            np.testing.assert_array_equal(selected, changed)
            candidates = [_probability(k, days, *params.T) for k in d.FAMILIES]
            for i, truth in enumerate(zip(*theta)):
                for j, world in enumerate(d.WORLDS):
                    p = _probability(world, days, *truth)[0, ..., None]
                    early = (train[i, 0] < p).sum(axis=-1)
                    late = (test[i, 0] < p).sum(axis=-1)
                    losses = []
                    for k, candidate in enumerate(candidates):
                        nll = -(early * np.log(candidate)
                                + (16 - early) * np.log(1 - candidate)).sum(axis=(1, 2))
                        best = np.flatnonzero(nll <= nll.min() + 1e-12)[0]
                        self.assertEqual(selected[i, j, k], best)
                        q = candidate[best]
                        losses.append(-np.sum(late * np.log(q) + (16 - late) * np.log(1 - q)))
                    ordered = sorted(losses)
                    winner = losses.index(ordered[0]) if ordered[1] - ordered[0] >= 1 else 3
                    self.assertEqual(winners[i, j], winner)
        np.testing.assert_array_equal(d._decide(np.array([[1., 1., 3.], [1., 2., 3.],
                                                          [2., 1.01, 4.]])), [3, 0, 3])

    def test_inverse_uses_whole_runs_and_handles_empty_decisions(self):
        winners = np.array([[0, 0, 1], [0, 1, 1], [1, 1, 1], [3, 3, 3]])
        inverse = d._inverse(winners[..., None] == np.arange(4), 3)["by_decision"]
        np.testing.assert_allclose(inverse["single"]["probability"], [2/3, 1/3, 0])
        np.testing.assert_allclose(inverse["single"]["mcse"], [sqrt(8/243), sqrt(8/243), 0])
        self.assertEqual(inverse["single"]["runs_with_decision"], 2)
        self.assertIsNone(inverse["hyperbolic"]["probability"])
        self.assertIsNone(inverse["hyperbolic"]["mcse"])
        self.assertIsNone(inverse["unresolved"]["mcse"])

    def test_metrics_and_paired_precision(self):
        seed, runs = 43, 23
        report = d.study(seed, runs)
        self.assertEqual(report, d.study(seed, runs))
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        draws = d._draws(seed, runs)
        rates = {}
        for key in ("log", "optimized"):
            result = report[key]
            wins, _ = d._evaluate(result["days"], *draws)
            rates[key] = [sum(row[i] == i for i in range(3)) / 3 for row in wins]
            metrics = result["metrics"]
            self.assertAlmostEqual(metrics["recovery"]["mean"], fmean(rates[key]))
            self.assertAlmostEqual(sum(metrics[k]["mean"] for k in
                                       ("recovery", "wrong", "unresolved")), 1)
            self.assertAlmostEqual(metrics["omitted_assigned"]["mean"], np.mean(wins[:, 3] < 3))
            self.assertAlmostEqual(metrics["weak_assigned"]["mean"], np.mean(wins[:, 4] < 3))
            self.assertAlmostEqual(metrics["weak_wrong"]["mean"],
                                   np.mean(np.isin(wins[:, 4], [0, 2])))
            forward = result["forward"]
            p = np.array(forward["counts"]) / runs
            np.testing.assert_allclose(p.sum(axis=1), 1)
            np.testing.assert_allclose(p, forward["probability"])
            np.testing.assert_allclose(np.sqrt(p * (1 - p) / (runs - 1)), forward["mcse"])
            for inverse in ("closed", "expanded"):
                info = result[inverse]
                prior = np.array(info["prior"])
                for j, label in enumerate(d.DECISIONS):
                    col = prior * p[:len(prior), j]
                    estimate = info["by_decision"][label]["probability"]
                    if col.sum():
                        np.testing.assert_allclose(estimate, col / col.sum())
                    else:
                        self.assertIsNone(estimate)
        delta = [a - b for a, b in zip(rates["optimized"], rates["log"])]
        paired = report["optimized_minus_log"]["recovery"]
        self.assertAlmostEqual(paired["mean"], fmean(delta))
        self.assertAlmostEqual(paired["mcse"], stdev(delta) / sqrt(runs))

    def test_locked_budget_and_reference_run(self):
        result = d.study()
        plan = result["design"]
        self.assertEqual(plan["train_trials"], plan["test_trials"])
        self.assertEqual(plan["test_trials"], 288)
        self.assertEqual(plan["triples_per_family"], 9 * 11 * 25)
        self.assertEqual(plan["margin_total_nats"], 1)
        self.assertEqual(result["runs"], 512)
        for key, count in (("log", 336), ("optimized", 368)):
            rows = result[key]["forward"]["counts"]
            self.assertEqual(sum(rows[i][i] for i in range(3)), count)
            self.assertEqual([sum(row) for row in rows], [512] * 5)
        for seed in (True, 0, 2**31, 2.5):
            with self.assertRaises(ValueError):
                d.study(seed, 3)
        for runs in (False, 0, 1, 3.5):
            with self.assertRaises(ValueError):
                d.study(3, runs)
