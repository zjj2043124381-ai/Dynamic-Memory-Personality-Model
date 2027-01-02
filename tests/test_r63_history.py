"""R63 opportunity and feedback fences. Synthetic data only."""
from math import fsum
from unittest import TestCase

from dmpm import transfer_memory as m
from research.round61 import risk
from research.round63 import replay


ITEMS = m.indexed([[0, 0, 0, 0], [0, 1, 1, 0], [1, 2, 2, 1]])
HISTORY = [[1, 1], [2, 0]]


def synthetic(frozen=False):
    model = dict(mean=[.42, .51, .58], frozen=frozen)
    state = m.State(ITEMS, model["mean"], [])
    for j, head in enumerate(m.HEADS):
        size = len(state.features(0, head))
        model[head] = [[-.2+j*.1, .1, .2], [.25]*size]
    if not frozen:
        table = {str(i): [100, 50., 85] for i in range(3)}
        model.update(first=table, returns=table, capacity={})
    return model


def path(ys, arm, frozen=False, selected=True):
    row = [88, "key", "test", HISTORY, [[i % len(ITEMS), y] for i, y in enumerate(ys)]]
    return list(m.predict_path(row, ITEMS, synthetic(frozen), arm, selected))


class Sealed:
    """A current label that raises if evaluated before the forecast is yielded."""
    def _fail(self, *args):
        raise AssertionError("label was read too early")

    __bool__ = __float__ = __int__ = __eq__ = __sub__ = __rsub__ = _fail


class OneAtATime:
    def __len__(self):
        raise AssertionError("future length requested")

    def __iter__(self):
        yield 0, Sealed()
        raise AssertionError("next item requested before first forecast")


class HistoryTests(TestCase):
    def test_no_peek_at_label_or_length(self):
        for frozen in (True, False):
            for name in m.STATIC if frozen else m.ARMS:
                with self.subTest(frozen=frozen, name=name):
                    row = [10, "chosen", "test", [], OneAtATime()]
                    pred = next(m.predict_path(row, ITEMS, synthetic(frozen), name, True))
                    self.assertGreater(pred.probability, 0.)
                    self.assertLess(pred.probability, 1.)

    def test_frozen_never_uses_any_test_feedback(self):
        for name in m.STATIC:
            frozen = path([0]*7, name, True)
            self.assertEqual(frozen, path([1]*7, name, True))
            self.assertEqual(frozen, path([Sealed()]*7, name, True))
            self.assertEqual(frozen[0], frozen[3])
        for name in set(m.ARMS)-set(m.STATIC):
            with self.assertRaises(ValueError):
                path([1], name, True)

    def test_every_prefix_including_changed_current_label(self):
        seq = [1, 0, 1, 0, 0, 1, 0, 1, 1]
        for name in m.ARMS:
            full = path(seq, name)
            for t, y in enumerate(seq):
                with self.subTest(arm=name, prefix=t):
                    self.assertEqual(path(seq[:t]+[1-y], name), full[:t+1])
        self.assertNotEqual(path([1, 0], "base")[1], path([0, 0], "base")[1])

    def test_dynamic_reward_update_waits_for_feedback(self):
        initial = [path([1], name)[0].probability for name in m.HEADS]
        self.assertAlmostEqual(path([0], "dynamic_q")[0].probability, fsum(initial)/len(initial))
        self.assertNotEqual(path([1, 0], "dynamic_q")[1], path([0, 0], "dynamic_q")[1])

    def test_training_uses_person_weights_without_changing_features(self):
        rows = [[1, "a", "fit", HISTORY, [[0, 0]]],
                [1, "b", "fit", HISTORY, [[0, 1], [1, 0], [0, 1]]]]
        for frozen in (False, True):
            d = list(m.design(rows, ITEMS, [.5]*3, "base", frozen))
            self.assertEqual(d[0][:2], d[1][:2])
            self.assertAlmostEqual(d[0][-1], fsum(row[-1] for row in d[1:]))
        self.assertEqual(m.prior(rows[:1], 3), m.prior(rows[1:], 3))
        with self.assertRaises(ValueError):
            m.fit(dict(rows=[[1, "a", "test", [], [[0, 1]]]], items=ITEMS))

    def test_unavailable_not_reached_and_invalid_codes_never_tick_the_clock(self):
        keys = [(f"before{i}", f"after{i}", 1) for i in range(7)]
        outcomes = (1, 6, 96, 9, 99, None, 2)
        table = dict(IDSCHOOL=[7], IDSTUD=[10])
        for i, (old, new, _) in enumerate(keys):
            table[old], table[new] = [6], [outcomes[i]]
        row, = replay._project(table, keys, "SWE")
        self.assertEqual(row[3:], [[], [[0, 1], [6, 0]]])
        items = m.indexed([[0, 0, 0, 0]]*7)
        model = synthetic()
        model["mean"] = [.5]*7
        model["base"][0] = [0.]*7
        out = list(m.predict_path(row, items, model, "adaptive", True))
        self.assertEqual([d.reason for d in out], ["first", "off"])
        self.assertEqual(out[1].fee, 0.)

    def test_fixed_seats_and_arms_share_first_action(self):
        rows = [[i, str(i), "test", [], [[0, i % 2]]*(i+1)] for i in reversed(range(9))]
        seats = m.roster(rows)
        self.assertEqual(seats, {"0", "1"})
        altered = [[99, k, "test", HISTORY, [[2, 0]]] for _, k, *_ in reversed(rows)]
        self.assertEqual(m.roster(altered), seats)
        for row in rows:
            chosen = row[1] in seats
            runs = {name: list(m.predict_path(row, ITEMS, synthetic(), name, chosen))
                    for name in ("adaptive", "first_stop", "base")}
            self.assertEqual(runs["adaptive"][0], runs["first_stop"][0])
            self.assertEqual(bool(runs["adaptive"][0].fee), chosen)
            self.assertEqual(runs["first_stop"][1:], runs["base"][1:])
            if not chosen:
                self.assertEqual(runs["adaptive"], runs["base"])

    def test_reported_direction_and_loss_match_actual_movement(self):
        # Near-zero residuals can reverse the penalty-adjusted ranking by dose.
        # The quote for an imposed dose must describe the movement actually made.
        model, p = synthetic(), .6
        model["first"] = {str(m.band(p)): [70, 41.6, 41]}
        for dose in (m.FIRST, m.SMALL):
            a, _, quote, _ = m.action(model, p, 1, 0, 0., 0., dose)
            self.assertGreater((a-p)*quote.sign, 0.)
            paid = [(a-y)**2+m.FEE-(p-y)**2 for y in (0, 1)]
            self.assertAlmostEqual(quote.worst, max(paid))
            self.assertAlmostEqual(quote.gain, -(.406*paid[0]+.594*paid[1]))
            self.assertAlmostEqual(quote.risk, .406 if a > p else .594)

    def test_harm_denominator_is_people_not_actions_or_forecasts(self):
        p = .5
        def pupil(selected, y, n):
            a, f = (p+.0004, m.FEE) if selected else (p, 0.)
            first = (p, a, p, p, a, y, f, f)
            follow = (p, p, p, p, p, 1, 0., 0.)
            return [first]+[follow]*(n-1)
        audited = risk.audit([pupil(True, 0, 1), pupil(True, 1, 7),
                              pupil(False, 0, 2), pupil(False, 0, 4)])
        panels = audited["panels"]
        self.assertEqual(panels["all"]["forecasts"], 14)
        for name, denom in (("all", 4), ("moved", 2), ("short_moved", 1)):
            stats = panels[name]["risks"]["adaptive_minus_base"]
            self.assertEqual(stats["harmed"], 1)
            self.assertEqual(stats["harm_rate"], 1/denom)
        # No repairs, including the learner without any follow-up opportunity.
        self.assertEqual(panels["moved"]["risks"]["adaptive_minus_first_stop"]["tied"], 2)
        self.assertFalse(audited["protection"])

    def test_calibration_counts_short_harmed_learners_without_followup(self):
        model = synthetic()
        # A one-observation shadow case has no repair opportunity. It still
        # contributes to the denominator if its first move incurred harm.
        p = m.predict(model, m.State(ITEMS, model["mean"], []), 0)
        moved, _, _, _ = m.action(model, p, 1, 0, 0., 0., m.FIRST)
        wrong = int(moved < p)
        harmed = [5, "a", "recover", [], [[0, wrong]]]
        untouched = [5, "b", "recover", [], [[0, 1-wrong]]]
        short = [5, "c", "recover", [], [[0, wrong], [2, 1]]]
        observed = m.shadow([harmed, untouched, short], ITEMS, model)
        self.assertEqual(sum(v[0] for v in observed.values()), 2)
        self.assertEqual(sum(v[1] for v in observed.values()), 0)
        self.assertEqual(m.calibration([short], ITEMS, model, False), {})

    def test_initial_calibration_never_reads_followup_labels(self):
        row = [7, "x", "first", [], [[0, 0]]]
        extra = [*row[:4], row[4]+[[1, Sealed()]]]
        prior = synthetic()
        self.assertEqual(m.calibration([extra], ITEMS, prior, True),
                         m.calibration([row], ITEMS, prior, True))
