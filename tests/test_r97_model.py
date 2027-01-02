"""R97 design, cache, selection, replay and non-identifiability checks."""
import unittest
import numpy as np

from research.round89.data import Data
from research.round97 import model, replay, audit


def fixture():
    rng = np.random.default_rng(97001)
    ids = np.arange(150)
    schools = ids//3
    who = np.repeat(ids, 10)
    fam = np.tile(np.arange(10), len(ids))
    old = np.repeat(ids, 7)
    history = np.tile([10, 11, 12, 12, 13, 14, 15], len(ids))
    edges = {i: {i, (i+5) % 10, i % 4+10} for i in range(10)}
    p = (ids % 5)/10+.3
    y = (rng.random(len(who)) < p[who]).astype(int)
    h = (rng.random(len(old)) < p[old]).astype(int)
    d = Data(schools, np.array(["XX"]*len(ids)), schools % 5, who, fam,
             fam % 2, fam % 5, fam % 5, y, old, history, history % 2, h,
             np.ones(len(who), bool))
    return d, edges


class Compressed(unittest.TestCase):
    def test_half_units(self):
        d, _ = fixture()
        labels = d.h_labels.copy()
        labels[:7] = [1, 1, 1, 0, 1, 0, 1]
        r = model.collapse(d._replace(h_labels=labels))
        w = model.summarize(r, len(d.schools), set())
        np.testing.assert_array_equal(w[0], [3, 3, 3, 6])
        w = model.summarize(r, len(d.schools), {12})
        np.testing.assert_array_equal(w[0], [2, 3, 2, 6])
        with self.assertRaises(ValueError):
            model.collapse(d._replace(h_family=np.zeros_like(d.h_family)))

    def test_word_limits(self):
        w = np.array([[44, 0, 88, 0], [0, 44, 0, 88], [0, 0, 0, 0], [13, 3, 17, 5]])
        blob = model.pack(w)
        self.assertEqual(blob.nbytes, 16)
        np.testing.assert_array_equal(model.unpack(blob), w)
        for bad in ([45, 0, 0, 0], [1, 0, 3, 0], [0, 1, 0, -1], [1., 1., .1, 0.],
                    [np.nan, 1., .1, 0.], [2**63, 2**63, 0, 0]):
            with self.assertRaises(ValueError):
                model.pack(np.asarray([bad]))
        with self.assertRaises(ValueError):
            model.unpack(np.array([1 << 26], np.uint32))
        with self.assertRaises(ValueError):
            model.unpack(blob.astype(np.uint64))

    def test_exact_reader(self):
        random = np.random.default_rng(97002)
        b = random.normal(size=10)
        m = random.normal(size=(100, 4))
        s = np.arange(100) % 2
        c, h = model.reader(b)
        actual = model.features(m, np.arange(100), s)@b
        np.testing.assert_allclose(actual, c[s]+(h[s]*m).sum(axis=1), atol=1.e-12)
        with self.assertRaises(ValueError):
            model.reader(b[:-1])

    def test_two_views(self):
        d, edges = fixture()
        for purged in (False, True):
            c = replay.Check(d)
            p, n, gate, novel, diag = model.predict(d, edges, purged, c)
            np.testing.assert_allclose(p["full"], p["word"], atol=1.e-12)
            np.testing.assert_array_equal(p["sparse"], np.where(gate, p["readout2"], p["readout1"]))
            self.assertTrue(np.all(n == 6-purged))
            self.assertEqual(c.finish(d)["fits"], 50)
            self.assertFalse(novel.any())
            self.assertEqual(diag["book_bytes"], 4*len(d.schools)*10)

    def test_held_labels_and_forbidden_history(self):
        d, graph = fixture()
        left = model.predict(d, graph, True)
        test = (d.folds[d.people] == 1) & (d.family == 0)
        changed = d._replace(
            h_labels=np.where(d.h_family == 10, 1-d.h_labels, d.h_labels),
            labels=np.where((d.folds[d.people] == 1) | (d.family % 5 == 0),
                            1-d.labels, d.labels))
        right = model.predict(changed, graph, True)
        for k in left[0]:
            np.testing.assert_array_equal(left[0][k][test], right[0][k][test])
        np.testing.assert_array_equal(left[2][test], right[2][test])

    def test_crossed_floor(self):
        d, graph = fixture()
        broken = d._replace(schools=np.zeros_like(d.schools))
        with self.assertRaises(ValueError):
            model.predict(broken, graph, False)
        graph[0] = {0}
        with self.assertRaises(ValueError):
            model.predict(d, graph, True)

    def test_zero_support(self):
        d, graph = fixture()
        none = np.array([], dtype=int)
        blank = d._replace(h_people=none, h_labels=none, h_family=none, h_subject=none)
        p, n, gate, _, _ = model.predict(blank, graph, True)
        np.testing.assert_allclose(p["constant"], p["word"], atol=1.e-12)
        self.assertFalse(n.any())
        self.assertFalse(gate.any())

    def test_sparse_boundaries(self):
        x = np.repeat(np.array([[.5, -.5]]), 9, axis=0)
        r, s, both, allow, _ = model.compressed(x, x, np.arange(9), np.arange(9) % 2)
        self.assertFalse(allow.any())
        np.testing.assert_array_equal(r, s)
        np.testing.assert_allclose(r, both)
        np.testing.assert_array_equal(model.bins(np.array([-.75, .25, .75])), [2, 4, 5])
        with self.assertRaises(ValueError):
            model.pca(x, 3)

    def test_counterexample(self):
        w = audit.witness()
        self.assertTrue(w["pre_equal"] and not w["erase_equal"])
        self.assertGreater(w["input_share"], .99)
        self.assertAlmostEqual(w["input_brier"], .25)
        self.assertLess(w["output_brier"], .075)

    def test_random_slots(self):
        d, _ = fixture()
        gate = np.arange(len(d.people)) % 7 == 0
        rate = audit.equal_reads(d, gate)
        self.assertAlmostEqual(rate.sum(), gate.sum())
        self.assertTrue(np.all((rate >= 0) & (rate <= 1)))
        for fold in range(5):
            for fam in range(10):
                ids = (d.folds[d.people] == fold) & (d.family == fam)
                self.assertAlmostEqual(rate[ids].sum(), gate[ids].sum())

    def test_aggregate_privacy(self):
        d, graph = fixture()
        info = audit.analyze(d, graph, True)
        self.assertAlmostEqual(info["brier"]["word"], info["brier"]["full"], places=12)
        valid = d.people == 0
        values = {"full": np.ones(len(d.people))}
        loss = {k: values["full"] for k in model.ARMS}
        groups = audit.scores(d, loss, {"few": valid, "rest": ~valid})
        self.assertNotIn("brier", groups["rest"])
        self.assertNotIn("paired", groups["few"])
        self.assertEqual(info["traffic"]["read_bytes"]["head16"], 2*len(d.people))

    def test_tamper_detection(self):
        d, graph = fixture()
        check = replay.Check(d)
        def adversary(*args):
            args[-1][0] ^= np.uint32(1)
            check(*args)
        with self.assertRaisesRegex(ArithmeticError, "state serialization"):
            model.predict(d, graph, True, adversary)
