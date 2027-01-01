"""Rank coupling, fees and replay controls, without STAR records."""
from importlib.util import find_spec
import json
from pathlib import Path
from random import Random
from unittest import TestCase, skipUnless


@skipUnless(find_spec('numpy'), 'batched replay')
class TestRerank(TestCase):
    @classmethod
    def setUpClass(cls):
        from research.round54 import rerank
        cls.r = rerank
        cls.model = json.loads(Path(rerank.__file__).with_name('lock.json').read_bytes())['models']['1']

    def test_tie_cluster_replication_and_mass(self):
        np = self.r.np
        system = np.array([0, 0, 1, 1, 1])
        score = np.array([.25, .25, .625, .875, np.nan])
        weights = np.array([[1, 1], [0, 2], [2, 0]])
        wave = self.r._Wave(score, system)
        ranks, fraction = wave.weighted(weights, weights[:, system])
        np.testing.assert_allclose(ranks[0], score)
        np.testing.assert_allclose(ranks[1, 2:4], [.25, .75])
        np.testing.assert_allclose(ranks[2, :2], [.5, .5])
        np.testing.assert_allclose(fraction, [0., .5, 1.])

    def test_absent_wave_is_not_imputed(self):
        np = self.r.np
        system = np.array([0, 1])
        wave = self.r._Wave(np.array([.5, np.nan]), system)
        weights = np.array([[0, 2]])
        with self.assertRaisesRegex(ValueError, 'empty wave'):
            wave.weighted(weights, weights[:, system])

    def test_batch_vs_scalar_feedback_and_missing_action_fees(self):
        from dmpm import reset_memory as m
        np = self.r.np
        rng = Random(274)
        pupils = [[rng.random()]+[rng.choice((None, rng.random(), rng.random()))
                                  for _ in range(3)] for _ in range(200)]
        waves = np.asarray(pupils, dtype=float).reshape(4, 50, 4).transpose(2, 0, 1)
        result = self.r._paths(waves, self.model).reshape(len(self.r._REFS), -1)
        for i, row in enumerate(pupils):
            def score(arm):
                actions = m.stream(row, arm, self.model)
                terms = [(p-(v >= .5))**2 for (p, _), v in zip(actions, row[1:]) if v is not None]
                if not terms:
                    return 0.
                return (sum(terms)+m.FEE*sum(abs(s) for _, s in actions))/len(terms)
            for j, k in enumerate(self.r._REFS):
                self.assertAlmostEqual(result[j, i], score('dynamic')-score(k), places=13)

    def test_drift_in_frozen_contrast_fails(self):
        rows = [(i % 3, (.5, .5, .5, .5)) for i in range(9)]
        bad = {k: dict(bounds=dict(mean=dict(estimate=1.))) for k in self.r._REFS}
        with self.assertRaisesRegex(ValueError, 'forecast drift'):
            self.r._report(rows, self.model, dict(versus=bad), 4)

    def test_post_hoc_archive(self):
        out = json.loads(Path(self.r.__file__).with_name('rerank.json').read_bytes())
        self.assertIs(out['post_hoc'], True)
        self.assertEqual((out['status'], out['release']), ('PARTIAL', 'BLOCKED'))
        self.assertEqual((out['draws'], out['seed']), (2000, 54001))
        self.assertEqual(set(out['comparisons']), set(self.r._REFS))
        for c in out['comparisons'].values():
            self.assertLess(c['reranked']['p025'], 0.)
            self.assertGreater(c['reranked']['p975'], 0.)
            self.assertTrue(0 < c['sign_changes'] < 2000)
