"""Independent synthetic checks of the R60 fit and selection assumptions."""
from hashlib import sha256
from statistics import fmean, pstdev
import unittest
from unittest.mock import patch

from dmpm import roster_memory as m
from dmpm.activation_cost import encode
from research.round60 import source, replay


def stage(s):
    h = sha256(b"R60|" + str(s).zfill(4).encode()).digest()
    return ("fit", "fit", ("first", "later")[h[1] % 2], "test", "test")[h[0] % 5]


def fixture():
    """Unbalanced trajectories, three fit schools and independent calibration schools."""
    dev, holdout = [], []
    for cohort in ("fit", "first", "later", "test"):
        for s in [i for i in range(1, 101) if stage(i) == cohort][:3]:
            rows = holdout if stage(s) == "test" else dev
            for j, n in enumerate((1, 2, 3, 5, 7, 9, 9)):
                seq = [(t, 45 + 7*t + (31*j + 17*s + 11*t*j) % 61) for t in range(1, n+1)]
                rows.append((s, f"anon-{s:02}-{j}", seq))
    return dev, holdout


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev, cls.test_rows = fixture()
        cls.model = m.fit(cls.dev)

    def test_every_school_and_every_arm_excludes_test(self):
        for s in range(1, 9000):
            cohort = stage(s)
            self.assertEqual(m.fold(s), cohort)
            self.assertEqual(source.split(s), "cal" if cohort in ("first", "later") else cohort)
        self.assertEqual({stage(s) for s, _, _ in self.dev}, {"fit", "first", "later"})
        self.assertTrue(self.model["first"] and self.model["later"])
        for arm in (None, *m.ARMS, "solo", "student"):
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, "outside development"):
                m.fit(self.dev + self.test_rows[:1], arm)

    def test_fresh_refit_matches_all_slices_and_outputs(self):
        for arm in (*m.ARMS, "student", "solo"):
            with self.subTest(arm=arm):
                compact = m.subset(self.model, arm)
                fresh = m.fit(self.dev, arm)
                self.assertEqual(encode(compact), encode(fresh))
                self.assertEqual(m.losses(self.test_rows, self.model, arm),
                                 m.losses(self.test_rows, fresh, arm))
        self.assertEqual(set(m.subset(self.model, "student")), {"scale", "student"})
        self.assertEqual(set(m.subset(self.model, "adaptive")), {"scale", "base", "first", "later"})

    def test_singletons_can_change_peers_but_never_threshold_or_labels(self):
        no_single = [row for row in self.dev if len(row[2]) >= 2]
        alternative = m.fit(no_single)
        for t in range(1, 10):
            x = [x for s, _, seq in no_single if stage(s) == "fit" for u, x in seq if u == t]
            self.assertEqual(self.model["scale"][t], [fmean(x), pstdev(x)])
        for k in ("scale", "solo", "window", "ema"):
            self.assertEqual(self.model[k], alternative[k])
        self.assertNotEqual(self.model["base"], alternative["base"])
        for _, seq, _, ys, _ in m.cases(self.test_rows, self.model):
            self.assertEqual(ys, [int(x >= alternative["scale"][t][0]) for t, x in seq[1:]])

    def test_student_uses_teacher_probs_not_outcomes(self):
        train = [r for r in self.dev if stage(r[0]) == "fit"]
        samples = [(c, y, 1/len(ys)) for _, _, cs, ys, _ in m.cases(train, self.model)
                   for c, y in zip(cs, ys, strict=True)]
        soft = [(c, m.predict(c, self.model, "base"), w) for c, _, w in samples]
        flipped = [(c, 1-y, w) for c, y, w in samples]
        self.assertEqual(self.model["student"], m.regress(soft, "student"))
        self.assertEqual(self.model["student"], m.regress(flipped, "student", self.model))
        self.assertNotEqual(self.model["student"], m.regress(samples, "student"))
        with patch.object(m, "regress", wraps=m.regress) as spy:
            m.fit(self.dev, "student")
            self.assertEqual([c.args[1] for c in spy.call_args_list], ["base", "student"])

    def test_equal_and_q_controls_use_their_own_heads_and_past_only(self):
        for _, _, cs, ys, _ in m.cases(self.test_rows, self.model):
            states = list(cs)
            forecasts = [[m.predict(c, self.model, k) for k in m.HEADS] for c in states]
            self.assertEqual(list(m.static(states, ys, self.model, "equal")),
                             [(v[1]+v[2])/2 for v in forecasts])
            # Common future-value terms cancel when ranking the experts.
            discounted = [0.]*4
            expected = []
            for ps, y in zip(forecasts, ys, strict=True):
                expected.append(ps[discounted.index(min(discounted))])
                discounted = [.65*v+(p-y)**2 for v, p in zip(discounted, ps, strict=True)]
            self.assertEqual(list(m.static(states, ys, self.model, "dynamic_q")), expected)


class ProjectionTests(unittest.TestCase):
    def test_two_decoders_agree_including_partition_first_filter(self):
        lines = []
        for i in range(1, 160):
            s = f"{i:04}".encode()
            key = f"{i:08}".encode()
            sites = (b"9999" if i % 2 else s) + s*7 + b"9000"
            flags = b" 1"*7 + b" 0 1"
            scores = b"00090000"*3 + b" 11.9876"*4 + b" INVALID"*2
            lines.append(key + sites + flags + scores)
        for tag in ("dev", "test"):
            rows = source.parse(lines, tag)
            self.assertEqual(rows, replay.parse(lines, tag))
            self.assertEqual([s for s, _, _ in rows],
                             [s for s in range(1, 160) if (stage(s) == "test") == (tag == "test")])
            for s, _, seq in rows:
                self.assertEqual(seq, [[u, 9. if u < 4 else 11.9876] for u in range(1+s%2, 8)])
            for parser in (source.parse, replay.parse):
                with self.assertRaises(ValueError):
                    parser(lines + lines[:1], tag)

    def test_nonstandard_numeric_encoding_never_reaches_packet(self):
        s = next(i for i in range(1, 100) if stage(i) == "fit")
        # Python int/float are more permissive than fixed-width numeric fields.
        for token in (b"  10_000", b"   1.0e1"):
            line = b"anon0001" + f"{s:04}".encode()*9 + b" 1" + b" 0"*8 + token + b" "*64
            with patch.object(source, "packet") as sink:
                with self.assertRaises(ValueError):
                    source.build([line], None, "dev")
                sink.assert_not_called()
            for parser in (source.parse, replay.parse):
                self.assertEqual(parser([line], "test"), [])


class CalibrationCounterexampleTests(unittest.TestCase):
    def test_identical_shadow_table_opposite_recovery_results(self):
        # Forty trajectories, thirty positive final outcomes. Only the first
        # ten receive a first action and have a positive last residual.
        school = next(s for s in range(1, 100) if stage(s) == "later")
        model = dict(base=[0.]*28, scale=[[50., 1.]]*10, first={})
        observed = []
        for offset in (0, 10):
            rows = [(school, f"{j:02}", [(1, 50), (2, 51), (3, 51 if j < 10 else 49),
                     (4, 51 if offset <= j < offset+30 else 49)]) for j in range(40)]
            model["later"] = m.calibrate(rows, model, "later")
            self.assertEqual(model["later"], {"3:0:0": [10/75, 40]})
            # Replicate the frequency table on a disjoint synthetic school.
            external = next(i for i in range(1, 100) if stage(i) == "test")
            targets = [(external, "held-"+key, list(seq)) for _, key, seq in rows]
            outcomes = [list(m.walk(cs, ys, model, member))[-1]
                        for _, _, cs, ys, member in m.cases(targets, model) if member]
            self.assertEqual(len(outcomes), 10)
            for p, action, y, fee in outcomes:
                self.assertEqual(action.label, "recover")
                self.assertAlmostEqual(action.risk, .5-10/75)
                self.assertGreater(action.net, 0)
            observed.append(fmean((p-y)**2-(a.p-y)**2-fee for p, a, y, fee in outcomes))
        self.assertAlmostEqual(observed[0], .000969)
        self.assertAlmostEqual(observed[1], -.001031)
