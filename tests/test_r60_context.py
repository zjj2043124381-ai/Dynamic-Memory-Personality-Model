"""R60 synthetic prefix checks. No archive, fitted lock or private packets."""
from hashlib import sha256
import unittest
from unittest.mock import patch

from dmpm import roster_memory as m


# Known, externally supplied wave scales. Use a different mean at each wave.
SCALE = [(0., 1.)] + [(90. + t, 10.) for t in range(1, 10)]


def model():
    # Only the school channel has a nonzero coefficient. The first move is
    # compulsory even when the valuation tables supply no incentive to act.
    return dict(scale=SCALE, base=[0.] * 24 + [1., 0., 0., 0.], first={}, later={})


def focal(rows, other=None):
    school, _, seq = rows[0]
    return list(m.contexts(school, seq, SCALE, m.peers(rows, SCALE), other))


class SchoolContextTests(unittest.TestCase):
    def test_immediately_preceding_wave_not_previous_personal_visit(self):
        rows = [(1, "p", [(1, 101), (2, 112), (4, 84), (7, 97), (8, 98)]),
                (1, "a", [(1, 81), (2, 122), (3, 113), (6, 56)]),
                (1, "b", [(1, 206)]),  # singleton clipped to +3
                (2, "c", [(1, 111), (2, 102), (3, 83), (6, 106)])]
        seq = focal(rows)
        self.assertEqual([x[-1] for x in seq], [2/12, 2/11, -3/11, 0.])
        self.assertEqual([x[5] for x in seq], [.5, 1., 2., 1.])
        self.assertEqual([x[0] for x in seq], [1, 2, 3, 4])
        self.assertEqual([x[1] for x in seq], [1., 2., -1., 0.])
        self.assertEqual([x[3] for x in seq], [1., 1.5, .5, -.5])
        self.assertAlmostEqual(seq[2][4], .04)
        self.assertEqual(focal(rows, 1), seq)
        self.assertEqual([x[-1] for x in focal(rows, 2)], [2/11, -1/11, 1/11, 0.])

    def test_excluding_self_and_one_visit_peers(self):
        p = (1, "p", [(1, 111), (2, 92)])
        alt = (1, "p", [(1, 61), (2, 92)])
        singleton = (1, "a", [(1, 101)])
        self.assertEqual(focal([p])[0][-1], 0.)
        self.assertEqual(focal([p, singleton])[0][-1], 1/11)
        self.assertEqual(focal([alt, singleton])[0][-1], 1/11)
        extended = (1, "a", [(1, 101), (9, 0)])
        self.assertEqual(focal([p, singleton]), focal([p, extended]))
        scored = list(m.cases([p, singleton], model()))
        self.assertEqual(len(scored), 1)
        self.assertEqual(scored[0][3], [1])  # score equal to the wave mean

    def test_no_future_or_foreign_school_information(self):
        p = (4, "p", [(1, 91), (2, 82), (3, 103)])
        a = (4, "a", [(1, 101), (2, 112)])
        rows = [p, a, (9, "z", [(1, 206), (2, 206)])]
        alt = [p, a, (9, "z", [(1, 0), (2, 0), (3, 90)])]
        self.assertEqual(focal(rows), focal(alt))
        changed = [p, (4, "a", [(1, 101), (2, 72), (3, 0)])]
        self.assertEqual(focal(rows)[0], focal(changed)[0])
        self.assertEqual(focal(rows)[1][-1], 2/11)
        self.assertEqual(focal(changed)[1][-1], -2/11)
        self.assertEqual(m.losses(rows, model(), "base")[0],
                         m.losses(alt, model(), "base")[0])
        self.assertNotEqual(m.losses(rows, model(), "base")[0],
                            m.losses(changed, model(), "base")[0])

    def test_distinct_channels_and_disabled_context(self):
        p = (3, "x", [(2, 92), (3, 93)])
        peer = (3, "y", [(2, 112)])
        c = focal([p, peer])[0]
        zero = next(m.contexts(3, p[2], SCALE, None))
        self.assertEqual(c[:-1], zero[:-1])
        self.assertEqual(zero[-1], 0.)
        for arm in ("base", "logit", "student"):
            self.assertNotEqual(m.features(c, arm), m.features(zero, arm))
        with patch.object(m, "peers", side_effect=AssertionError("unused peer scan")):
            for arm in ("solo", "ema", "window"):
                self.assertEqual(m.features(c, arm), m.features(zero, arm))
                _, _, ctx, _, _ = next(m.cases([p, peer], model(), arm))
                self.assertEqual(next(ctx), zero)

    def test_invalid_sequence_rejected(self):
        for seq in ([(1, 80), (1, 90)], [(5, 70), (2, 90)], [(0, 0)],
                    [(10, 1)], [(1, -1)], [(1, 207)]):
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                list(m.contexts(7, seq, SCALE, None))


class AdmissionTests(unittest.TestCase):
    def test_floor_by_target_wave_across_schools(self):
        rows = [(1, "0" * 64, [(1, 100)])]
        expected = set()
        for wave, count in ((2, 3), (3, 5), (5, 7), (9, 8)):
            keys = [sha256(f"order60|{wave:04d}{i:04d}".encode()).hexdigest()
                    for i in range(count)]
            expected.update(sorted(keys)[:count//4])
            for i, key in enumerate(keys):
                rows.append((1 + i%2, key, [(1 + i%(wave-1), 91), (wave, 100)]))
        self.assertEqual(len(expected), 4)
        self.assertEqual(m.roster(rows), expected)
        self.assertEqual(m.roster(rows[::-1]), expected)
        for mode in ("adaptive", "one_step", "single_return"):
            selected = set()
            for (_, key, _), (_, _, cs, ys, member) in zip(
                    rows[1:], m.cases(rows, model()), strict=True):
                p, action, _, fee = next(m.walk(cs, ys, model(), member, mode))
                if member:
                    selected.add(key)
                    self.assertEqual(action.label, "first")
                    self.assertLess(action.net, 0.)
                    self.assertAlmostEqual(abs(action.p-p), .002)
                    self.assertEqual(fee, .000030)
                else:
                    self.assertEqual((action.label, action.p, fee), ("outside", p, 0.))
            self.assertEqual(selected, expected)

    def test_first_choice_cannot_see_duration_or_current_outcome(self):
        def initial(rows):
            out = []
            for _, _, cs, ys, member in m.cases(rows, model(), "adaptive"):
                p, a, _, fee = next(m.walk(cs, ys, model(), member))
                out.append((member, p, a, fee))
            return out

        short = [(1, str(i), [(1, 91+i), (2, 20)]) for i in range(8)]
        long = [(s, key, [seq[0], (2, 200), (4, 70), (8, 100)])
                for s, key, seq in short]
        mixed = short[:2] + long[2:]
        self.assertEqual(initial(short), initial(long))
        self.assertEqual(initial(mixed), initial(long))
        self.assertEqual([i for i, r in enumerate(initial(mixed)) if r[0]], [0, 1])
