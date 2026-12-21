"""Unit tests on neutral dialogues. No corpus or web account is needed."""
from unittest import TestCase, skipIf

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import conversation as c
    from dmpm.plasticity import Episode, State, Rule


def example(i, codes=(1, 3, 2, 0, 4, 1, 12, 8, 1)):
    speech = [(j%2, 2, v) for j,v in enumerate(codes)]
    return (2*i, 2*i+1, i%2, [2, 0, 1], [1, 3, 2], [3, 5, 4], [4, 3, 5], speech)


@skipIf(np is None, "requires numpy")
class ConversationTests(TestCase):
    def test_reference_matches_all_prefixes(self):
        rng = np.random.default_rng(22)
        codes = [0,0,1,1,1,3,2,4] + list(rng.integers(0, 1024, size=16))
        for mode in ("direct", "fixed", "full"):
            source = State("p")
            for j, value in enumerate(codes):
                cues = [str(b) for b in range(10) if value & (1 << b)]
                episode = Episode("p", f"{j:02}", j, j, cues or [f"empty-{j}"], 0)
                source = source.observe([episode], Rule(mode=mode))
                x = c.encode([example(0, codes[:j+1])])
                actual = c.rewrite(x, mode=mode)
                np.testing.assert_allclose(actual[0], [t.strength for t in source.traces],
                                           rtol=0, atol=1e-12)

    def test_unrelated_tail_and_padding(self):
        x = c.encode([example(0, (1,1,1)), example(1, (0,)*6)])
        np.testing.assert_allclose(c.rewrite(x)[0, :3],
                                   c.rewrite(c.encode([example(0,(1,1,1,4,16))]))[0,:3])
        self.assertTrue((c.rewrite(x)[0,3:] == 0).all())
        self.assertTrue((c.rewrite(x)[1] == .6).all())
        np.testing.assert_array_equal(c.pool(x, c.rewrite(x))[1], np.zeros(20))

    def test_append_reproduces_matching_baseline(self):
        r = [example(0), example(1,(7, 1)), example(3,tuple())]
        for trim in [0, 1, 100]:
            x = c.encode(r, trim)
            expected = c.matrix(r, trim=trim)["last_and_older_mean"][:, -20:]
            w = c.rewrite(x, c.ZERO)
            for result in [c.pool(x,w), c.pool(x,w,True), c.clock_pool(x,c.ZERO)]:
                np.testing.assert_allclose(result, expected)

    def test_rotate_keeps_roles_separate(self):
        z = c.encode([example(0,(1, 0, 2, 4, 4, 8, 8, 16))])
        w = np.array([[.1,.2,.3,.4,.5,.6,.7,.8]])
        x = c.pool(z, w, True)
        np.testing.assert_allclose(x[0,:3], np.array([.5,.1,.3])/.9)
        np.testing.assert_allclose(x[0,10:14], np.array([0,0,.2,.4])/1.2)
        self.assertEqual(x[0,3],0)
        self.assertEqual(x[0,14],0)

    def test_no_outcome_or_priority_in_memory(self):
        a = example(0)
        b = (*a[:2], 1, *a[3:5], [100]*3, [99]*3, a[-1])
        for x,y in zip(c.encode([a]), c.encode([b])):
            np.testing.assert_array_equal(x,y)

    def test_tuning_excludes_held_responses(self):
        r = [example(i, (1, 3, 7+i%9, i%14)) for i in range(130)]
        people = np.array([row[:2] for row in r])
        labels = np.array([row[2] for row in r], dtype=float)
        train, test = next(c.folds(people))
        forms = [(k,v) for k,v in c.matrix(r).items() if k in ("last","recent","mean")]
        i = c.choose(forms, people, labels, train, seed=11, penalty=20)
        labels[test] = np.nan
        self.assertEqual(i, c.choose(forms, people, labels, train, seed=11, penalty=20))

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            c.encode([example(1,(1024,))])
        with self.assertRaises(ValueError):
            c.encode([example(1)], -1)
        with self.assertRaises(ValueError):
            c.response(np.array([np.nan]))
        with self.assertRaises(ValueError):
            c.response(np.array([.2]), (.1,.2,2))
        with self.assertRaises(ValueError):
            c.rewrite(c.encode([example(0)]), mode="future")
        self.assertEqual(len(set(c.GRID)), 27)
        self.assertEqual(c.GRID[0], c.ZERO)
