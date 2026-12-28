import io
import tempfile
import unittest
import zipfile
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import reversal as r


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class ReversalTests(unittest.TestCase):
    def panel(self, n=4, length=95, seed=512):
        rng = np.random.default_rng(seed)
        panel = rng.choice([-1., 1.], size=(n, length, 3))
        panel[:, 7::19, :2] = 0
        return panel

    def raw(self):
        start = np.arange(160.)*4
        return dict(A=np.ones(160), R=np.ones(160), a_side=np.ones(160),
                    random_lr=np.full(160, 2), T=SimpleNamespace(
                        trial_onset=start, onset_choice=start+1, onset_fb=start+2))

    def test_layout_clock_and_missing(self):
        d = self.raw()
        for key in ("A", "R", "a_side"):
            d[key][3] = np.nan
        d["T"].onset_choice[3] = d["T"].onset_fb[3] = np.nan
        x = r.decode(d)
        np.testing.assert_array_equal(x[3], [0, 0, 1])
        d["random_lr"][22] = 1
        with self.assertRaisesRegex(ValueError, "side"):
            r.decode(d)
        d["a_side"][22] = 2
        self.assertEqual(r.decode(d)[22, 2], -1)
        d["T"].onset_fb[1] = d["T"].trial_onset[2]
        with self.assertRaisesRegex(ValueError, "timing"):
            r.decode(d)

    def test_reject_bad_input(self):
        for x in ([], [[0, -1, 1]], [[1, 0, 1]], [[1, 1, np.nan]],
                  [[1, 1, 0]], [[1, 2, 1]], [[1, -1]]):
            with self.assertRaises(ValueError):
                r.validate(x)
        with self.assertRaisesRegex(ValueError, "empty"):
            r.means(np.ones((1, 81)), np.zeros((1, 81)))

    def test_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "bad.zip")
            p.write_bytes(b"not a zip")
            with self.assertRaisesRegex(ValueError, "specified"):
                r.load_panel(p)

    def test_disjoint_members_no_unused_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "public.zip")
            with zipfile.ZipFile(p, "w") as z:
                for i, session in product(range(40), (1, 2)):
                    name = f"RL_retest_OSF_v3/data/raw_data_files/OPVOL_1_{i}_d{session}_0_WS.mat"
                    z.writestr(name, bytes([i, session]))
                z.writestr("unrelated.mat", b"invalid")
            seen = []
            def fake_mat(f, **kwargs):
                self.assertIsInstance(f, io.BytesIO)
                self.assertNotIn("C", kwargs["variable_names"])
                seen.append(tuple(f.read()))
                return self.raw()
            with patch.object(r, "DIGEST", r.hashlib.sha256(p.read_bytes()).hexdigest()), \
                    patch.object(r, "loadmat", fake_mat):
                r.load_panel(p)
                self.assertEqual(len(seen), 24)
                self.assertEqual({v for _, v in seen}, {1})
                r.load_panel(p, test=True)
                self.assertEqual({v for _, v in seen[24:]}, {2})
                self.assertEqual(len(seen), len({i for i, _ in seen}))
                self.assertEqual(len(seen), 40)

    def test_prediction_precedes_choice_and_feedback(self):
        # Flipping both at once would preserve the shared evidence a*r.
        x = self.panel(1, length=36)[0]
        cues, states = r.features(x)
        for pos, (choice, reward, _) in enumerate(x):
            # A manufactured answer in a missing slot must differ from the last signal.
            changes = ([(-choice, reward), (choice, -reward)] if choice else
                       [(1., 1. if cues[pos, 2] <= 0 else -1.)])
            for action, result in changes:
                y = x.copy()
                y[pos, :2] = action, result
                other, changed = r.features(y)
                end = pos+1
                np.testing.assert_array_equal(cues[:end], other[:end])
                for key in states:
                    np.testing.assert_array_equal(states[key][:end], changed[key][:end])
                if end < len(x):
                    self.assertNotEqual(cues[end, 2], other[end, 2],
                                        "the next prediction must see the changed evidence")

    def test_only_past_feedback_changes_later_state(self):
        x = self.panel(1)[0]
        y = x.copy()
        y[5, 1] *= -1
        _, a = r.features(x)
        _, b = r.features(y)
        for k in a:
            np.testing.assert_array_equal(a[k][:6], b[k][:6])
            self.assertFalse(np.allclose(a[k][6], b[k][6]), k)

    def test_label_swap_and_screen_invariance(self):
        x = self.panel(1)[0]
        cues, a = r.features(x)
        rev, b = r.features(x*[-1, 1, -1])
        other, c = r.features(x*[1, 1, -1])
        np.testing.assert_allclose(cues, -rev)
        np.testing.assert_allclose(cues, other)
        for k in a:
            np.testing.assert_allclose(a[k], -b[k], atol=1e-12)
            np.testing.assert_allclose(a[k], c[k])

    def test_expire_after_score_even_on_missed_slot(self):
        x = r.validate([[1, 1, 1], [0, 0, 1], [0, 0, 1]])
        z = list(r.reads(x, 1))
        np.testing.assert_allclose(z[0], np.zeros(6))
        np.testing.assert_allclose(z[1], [.5]*6)
        np.testing.assert_allclose(z[2], [1/3]*4 + [0., 0.])

    def test_delete_prevents_backflow(self):
        x = r.validate([[1, 1, 1], [1, -1, 1], [0, 0, 1], [0, 0, 1]])
        z = list(r.reads(x, 2))
        # Old +1 now has weight .75 and access .25. The negative is not rare.
        self.assertAlmostEqual(z[2][0], (.1875-1)/2.1875)
        self.assertAlmostEqual(z[2][1], -.5)
        self.assertEqual(z[2][0], z[2][2])
        np.testing.assert_allclose(z[3][:4], [-.2, -.2, -.5, -.5])

    def test_never_conflicted_matches_all_routes(self):
        x = self.panel(1)[0]
        x[:, 1] = x[:, 0]
        for state in r.reads(x, 4):
            np.testing.assert_allclose(state[0], state[:4])

    def test_short_conflict_can_recover(self):
        x = r.validate([[1, 1, 1], [1, -1, 1], [1, 1, 1], [0, 0, 1]])
        z = list(r.reads(x, 4))[-1]
        self.assertGreater(z[0], z[3])
        self.assertAlmostEqual(z[3], .5)

    def test_complement_is_an_assumption(self):
        x = r.validate([[1, 1, 1], [0, 0, 1]])
        _, stats = r.features(x)
        self.assertEqual(stats["Q"][1, 0], .125)
        self.assertEqual(stats["dual"][1, 0], .25)

    def test_personalization_cannot_use_suffix_labels(self):
        train = self.panel()
        test = self.panel(2, seed=513)
        a, ids = r.predictors(train, test)
        for column in (0, 1):
            other = test.copy()
            other[0, r.CUT:, column] *= -1
            b, ids2 = r.predictors(train, other)
            self.assertEqual(ids, ids2)
            for key in a:
                # No access to the first scored response, or to anyone else's future.
                np.testing.assert_allclose(a[key][0, :r.CUT+1], b[key][0, :r.CUT+1],
                                           rtol=0, atol=1e-12)
                np.testing.assert_allclose(a[key][1], b[key][1], rtol=0, atol=1e-12)
            self.assertFalse(np.allclose(a["fit_linked"][0, r.CUT+1:],
                                         b["fit_linked"][0, r.CUT+1:]))

    def test_decomposition_and_intervals(self):
        out = r.evaluate(self.panel(), self.panel(3, seed=514))
        gains = out["gain_low_high_people"]
        self.assertEqual(len(gains), 16)
        self.assertAlmostEqual(gains["short_part"][0]+gains["archive_part"][0],
                               gains["delete_total"][0])
        for avg, lo, hi, count in gains.values():
            self.assertTrue(lo <= avg <= hi)
            self.assertTrue(0 <= count <= 3)
        np.testing.assert_allclose(r.paired(np.ones(4), 16), [1, 1, 1, 4])
        self.assertGreaterEqual(out["bootstrap_radius"], 0)

    def test_missing_rows_are_not_losses_and_persons_equal(self):
        loss = np.array([[1., 54.], [1., 3.]])
        answers = np.array([[1, 0], [1, -1]])
        np.testing.assert_allclose(r.means(loss, answers, 0), [1., 2.])
        self.assertAlmostEqual(r.means(loss, answers, 0).mean(), 1.5)

    def test_real_erasure_matches_shadow_implementation(self):
        """Independent list replay, with actual removal and no 'conflicted' flag."""
        def literal(prefix, width):
            v = []
            for item in (-1, 1):
                short = []
                long_r = long_n = neg = total = 0
                for j, (a, reward, _) in enumerate(prefix):
                    if short and j-short[0][0] >= width:
                        _, sign, weight, priority = short.pop(0)
                        long_r += priority*sign
                        long_n += priority
                    if a == item:
                        short = [(t, sign, min(2., w+.5/(1+w)), q)
                                 for t, sign, w, q in short if sign == reward]
                        q = 2 if reward < 0 and (neg+1)/(total+2) <= .25 else 1
                        short.append((j, reward, 1., q))
                        total += 1
                        neg += int(reward < 0)
                v.append((long_r/2+sum(w*s for _, s, w, _ in short)) /
                         (1+long_n/2+sum(w for _, _, w, _ in short)))
            return v[1]-v[0]

        rng = np.random.default_rng(773)
        for width in r.WIDTHS:
            for _ in range(60):
                prefix = rng.choice([-1., 1.], size=(39, 3))
                prefix[rng.random(len(prefix)) < .15, :2] = 0
                rows = np.vstack((prefix, [0., 0., 1.]))
                self.assertAlmostEqual(literal(prefix, width), list(r.reads(rows, width))[-1][3])
