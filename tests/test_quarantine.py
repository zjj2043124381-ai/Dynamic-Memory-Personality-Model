import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import quarantine as q


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class ArchiveTests(unittest.TestCase):
    def panel(self, seed, n=3, length=92):
        rng = np.random.default_rng(seed)
        x = rng.choice([-1., 1.], (n, length, 3))
        x[:, 6::7, :2] = 0.
        hints = np.zeros(x.shape[:2])
        hints[:, 6::14] = 1.
        hints[:, 13::28] = -1.
        return x, hints

    def test_alignment(self):
        a = b"subject,0,1,2,3,4,condition\n0,0.0,1.0,,2.0,2.0,regular\n"
        b = b"subject,0,1,2,3,4\n0,1.0,0.0,,2.0,3.0\n"
        x, h, g = q.decode(a, b, 1, 5)
        np.testing.assert_array_equal(x[0, :, 0], [-1, 1, 0, 0, 0])
        np.testing.assert_array_equal(x[0, :, 1], [1, -1, 0, 0, 0])
        np.testing.assert_array_equal(h[0], [0, 0, 0, -1, 1])
        self.assertEqual(g.tolist(), ["regular"])
        for bad in (b.replace(b"2.0", b"1.0"), b.replace(b",,", b",1.0,"),
                    b.replace(b"0,1.0", b"2,1.0"), b.replace(b",1,2", b",2,1")):
            with self.assertRaises(ValueError):
                q.decode(a, bad, 1, 5)
        with self.assertRaises(ValueError):
            q.cohort(a, b)

    def test_exact_age_and_reblocking(self):
        # Width 2. The record at 0 conflicts at 1 and expires after the
        # prediction at 2. Trial 2 itself cannot help authorize retrieval.
        rows = [(1, 1, 1), (1, -1, 1), (1, 1, 1), (1, 1, 1),
                (0, 0, 1), (-1, 1, 1), (1, 1, 1), (1, -1, 1), (1, 1, 1)]
        z = np.array(list(q.archive(rows, 2)))
        np.testing.assert_allclose(z[:7, 1], z[:7, 2])
        self.assertGreater(z[7, 2], z[7, 1])
        self.assertEqual(z[8, 2], z[8, 1])
        self.assertAlmostEqual(z[7, 2], 2.5/3.5 - 1/2)  # the other card was rewarded on trial 5

    def test_replay_all_conflicts(self):
        # Rebuild every eligible long-term record without a queue or age bins.
        for rows in self.panel(71, n=2, length=45)[0]:
            for w in (1, 2, 4, 8, 16, 32):
                for t, v in enumerate(q.archive(rows, w)):
                    expected = 0.
                    for k in (-1, 1):
                        total, size = 0., 1.
                        for i, (a, reward, _) in enumerate(rows[:t]):
                            if k != a:
                                continue
                            later = [b for c, b, _ in rows[i+1:min(i+w, t)] if c == a]
                            if t <= i+w:
                                mass = 1.
                                for b in later:
                                    mass = np.clip(mass+.5*b*reward/(1+mass), .25, 2.)
                                if later and later[-1] != reward:
                                    mass *= .25
                            else:
                                past = [b for c, b, _ in rows[:i] if c == a]
                                mass = 1. if (reward < 0 and
                                              4*(1+past.count(-1)) <= 2+len(past)) else .5
                                votes = [b for c, b, _ in rows[i+w+1:t] if c == a]
                                if -reward in later and votes[-2:] != [reward]*2:
                                    continue
                            total += mass*reward
                            size += mass
                        expected += k*total/size
                    self.assertAlmostEqual(expected, v[2], places=12)

    def test_no_future_or_group(self):
        train, _ = self.panel(2)
        data, hints = self.panel(3)
        base = q.predict(train, data, hints)
        train[:, ::2, 2] *= -1
        hints[:, 83:] *= -1
        data[:, 83:, 1] *= -1
        data[:, 84:, 0] *= -1
        data[:, ::3, 2] *= -1
        other = q.predict(train, data, hints)
        for block in (0, 1):
            for k in base[block]:
                np.testing.assert_allclose(base[block][k][:, :84], other[block][k][:, :84],
                                           rtol=0, atol=1e-12)
        np.testing.assert_allclose(base[3][:, :84], other[3][:, :84], atol=1e-12)

    def test_unsigned_control(self):
        # No previous conflict. Two rewards agree, so the sham adds a unit
        # out of thin air. The two real history-based rules cannot do that.
        x = [(1., 1., 1.)]*4
        s = np.array(list(q.archive(x, 2, audit=True)))
        self.assertEqual(s[2, 1], s[2, 2])
        self.assertEqual(s[2, 1], s[2, 6])
        self.assertGreater(s[2, 7], s[2, 1])
        self.assertEqual(s[2, 10], 1.)
        self.assertAlmostEqual(s[2, 7], 3.25/4.25)
        x = [(1., r, 1.) for r in (-1, 1, 1, 1, 1, 1)]
        s = np.array(list(q.archive(x, 2, audit=True)))
        self.assertEqual(s[5, 2], s[5, 1])
        self.assertGreater(s[5, 6], s[5, 2])

    def test_posthoc_does_not_change_frozen_scores(self):
        dev, _ = self.panel(99)
        rows, hints = self.panel(6)
        locked = q.predict(dev, rows, hints)
        audit = q.predict(dev, rows, hints, audit=True)
        self.assertEqual(len(audit[1]), 34)
        for j in (0, 1):
            for key, x in locked[j].items():
                np.testing.assert_allclose(audit[j][key], x, rtol=0., atol=1e-12)
        np.testing.assert_array_equal(locked[4], audit[4])
        # A later message must not influence its own forecast.
        rows[:, 84:, 0] *= -1
        hints[:, 84:] *= -1
        altered = q.predict(dev, rows, hints, audit=True)
        for key, x in audit[1].items():
            np.testing.assert_allclose(altered[1][key][:, :85], x[:, :85], atol=1e-12)

    def test_old_order(self):
        a, b = q.witness()["summaries"]
        self.assertAlmostEqual(a[1], 67/85)
        self.assertAlmostEqual(a[2], 38/47)
        self.assertAlmostEqual(b[2], 67/85)
        self.assertAlmostEqual(a[6], b[6])
        self.assertAlmostEqual(a[0], b[0])

    def test_waiting_for_information(self):
        self.assertAlmostEqual(q.retention_value(0, 0, 8, .5, .01)["keep_net"], 1/300)
        self.assertAlmostEqual(q.retention_value(0, 0, 8, .25, .01)["keep_net"], -1/300)
        self.assertLess(q.retention_value(5, 8, 0, .5, .01)["read_net"], 0)
        self.assertGreater(q.retention_value(6, 8, 0, .5, .01)["read_net"], 0)
        for args in [(3, 2, 0, .5, .01), (0, 0, 0, 1.01, 0), (0, 0, 0, 1, -.1)]:
            with self.assertRaises(ValueError):
                q.retention_value(*args)

    def test_option_tree(self):
        # Recursive posterior predictive branches rather than count sums.
        def visit(a, b, left):
            p = a/(a+b)
            if left == 0:
                return max(0., .25-(.04*p+.64*(1-p))-.01)
            return p*visit(a+1, b, left-1)+(1-p)*visit(a, b+1, left-1)
        for k in range(5):
            for m in range(9):
                self.assertAlmostEqual(q.retention_value(k, 4, m, .7, .01)["keep_net"],
                                       .7*visit(k+1, 5-k, m)-.01, places=14)

    def test_hint_timing(self):
        rows = [(0, 0, 1)]*3
        x = list(q.context(rows, [-1, 0, 1]))
        self.assertEqual([v[1] for v in x], [0., -1., -.5])
        self.assertEqual([v[0][1] for v in x], [0., 1., 0.])

    def test_tracker_and_abstention(self):
        y = np.array([[1., 0., 1., -1.]])
        _, w = q.mix([np.ones_like(y), -np.ones_like(y)], y)
        np.testing.assert_allclose(w.sum(-1), 1.)
        self.assertEqual(w[0, 0, 0], .5)
        self.assertAlmostEqual(w[0, 1, 0], q.expit(.5))
        self.assertAlmostEqual(w[0, 2, 0], q.expit(.5*.97))
        self.assertGreater(w[0, 3, 0], w[0, 1, 0])

    def test_joint_scoring(self):
        dev, _ = self.panel(17)
        rows, hints = self.panel(218, n=2, length=92)
        rows = np.tile(rows, (1, 10, 1))
        hints = np.tile(hints, (1, 10))
        pred = q.predict(dev, rows, hints)
        z, logits, _, _, _ = pred
        report = q.summarize(rows, np.array(["regular", "irregular"]), pred)
        self.assertEqual(report["family"], 26)
        self.assertEqual(len(report["late"]["differences"]), 26)
        p = q.expit(z["conflict"])
        a = q.expit(logits["adaptive"])
        probs = np.stack(((1-p)*(1-a), (1-p)*a, p), axis=-1)
        np.testing.assert_allclose(probs.sum(-1), 1.)
        losses = []
        for who in range(2):
            part = []
            for t in range(800, 920):
                y = rows[who, t, 0]
                if y or hints[who, t]:
                    k = 2 if hints[who, t] else int(y > 0)
                    part.append(-np.log(probs[who, t, k]))
            losses.append(np.mean(part))
        self.assertAlmostEqual(report["late"]["all"]["joint"]["adaptive"], np.mean(losses))


if __name__ == "__main__":
    unittest.main()
