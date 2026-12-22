"""Cross-check panel recursion against the independent immutable event engine."""
from itertools import product
from unittest import TestCase, skipIf

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import self_report as s
    from dmpm.plasticity import Episode, State, Rule


@skipIf(np is None, "requires numpy")
class ReportTests(TestCase):
    def test_weekly_decay_favors_recent_answers(self):
        # All probes match both calendar cues. The first two masses are 1:2.
        rows = [(0., 0.), (7., 1.), (14., 1.), (21., 0.)]
        for frozen in (False, True):
            first, second = s.trajectory(rows, 10, freeze=frozen)[0]
            for key in ("decay", "read_decay"):
                self.assertAlmostEqual(first[1][key], 2/3)
                self.assertAlmostEqual(second[1][key], 2/3 if frozen else 6/7)
            self.assertAlmostEqual(first[1]["read"], .5)

    def test_decay_can_compete_with_context_match(self):
        # A perfect calendar match 14 days ago vs a slot-only match 1 day ago.
        rows = [(0., 0.), (13., 1.), (14., .9)]
        future = s.trajectory(rows, 14)[0][0][1]
        recent = 2 ** (-1/7)
        self.assertAlmostEqual(future["decay"], recent/(.25+recent))
        self.assertAlmostEqual(future["read_decay"], .625*recent/(.25+.625*recent))
        distant = [(0., 0.), (8000., 1.), (8001., .4)]
        with np.errstate(over="raise", invalid="raise"):
            f = s.trajectory(distant, 8001)[0][0][1]
        self.assertEqual(f["decay"], 1.)
        self.assertEqual(f["read_decay"], 1.)

    def test_plan_keeps_fallbacks_and_unanswered_prompts(self):
        rows = [(0, .2, .8, True, None), (0, 0., 1., False, None),
                (1, .25, .75, True, 1.)]
        plan = s.planned_gain(rows, claims=3)
        self.assertEqual((plan["planned"], plan["active"], plan["missing_active"]), (3, 2, 1))
        self.assertAlmostEqual(plan["gain_min"], (-.6+.5)/3)
        self.assertAlmostEqual(plan["gain_max"], (.6+.5)/3)
        self.assertAlmostEqual(plan["radius"]**2, 2*np.log(60)*5/9)
        for y in np.linspace(0., 1., 101):
            actual = s.planned_gain([(0, .2, .8, True, y), *rows[1:]], claims=3)
            self.assertLessEqual(plan["gain_min"], actual["gain_min"])
            self.assertGreaterEqual(plan["gain_max"], actual["gain_max"])

    def test_shared_shock_does_not_create_independent_evidence(self):
        demo = s.benefit_demo()
        self.assertAlmostEqual(demo["eight"]["radius"], 1.242355, places=5)
        self.assertAlmostEqual(demo["separate"]["lower_if_independent"], .560761, places=5)
        self.assertLess(demo["shared"]["lower_if_independent"], 0)
        self.assertEqual(demo["shared"]["gain_min"], demo["separate"]["gain_min"])
        self.assertAlmostEqual(demo["shared"]["radius"], 8*demo["separate"]["radius"])

    def test_reject_invalid_claims_and_slots(self):
        for claims, rows in [(1, []), (0, [(0, 0., 1., True, 1.)]),
                             (True, [(0, 0., 1., True, 1.)]),
                             (1, [(1, 0., 1., 0, .5)]),
                             (1, [(0, 1.1, 0., False, None)]),
                             (1, [(0, 0., 1., True, float("nan"))])]:
            with self.assertRaises(ValueError):
                s.planned_gain(rows, claims=claims)

    rows = [(0.,0.),(.1,1.),(.5,.25),(2.,.75),(7.,.8),(7.5,.5),(8.,.4)]

    def test_independent_replay_for_each_intervention(self):
        for k, mode in enumerate(s.RULES[:4]):
            model = State("anonymous")
            for i, (day,y) in enumerate(self.rows):
                cues = (f"d{int(day)%7}", f"h{int(day*6)%6}")
                event = Episode("anonymous", str(i), day, day, cues, 2*y-1)
                model = model.observe([event], Rule(mode=mode))
                if i:
                    _, w = s.trajectory(self.rows[:i+1], day)
                    np.testing.assert_allclose(w[k], [t.strength for t in model.traces],
                                               rtol=0, atol=1e-12)

    def test_rating_scale_can_reverse_the_update_comparison(self):
        def evaluate(scores):
            # Freeze before the third score so the weights are those at prediction.
            row = list(zip((0, 1, 9), scores))
            forecasts, weights = s.trajectory(row, 7, freeze=True)
            [(index, predictions)] = forecasts
            loss = {name: (value - scores[index])**2 for name, value in predictions.items()}
            return (weights[0, 0], loss["full"] - loss["read"],
                    loss["constant_gain"] - loss["read"])

        y = (.10, .90, .548)
        raw = evaluate(y)
        narrow = evaluate([.25 + .5*v for v in y])
        np.testing.assert_allclose(raw[:2], [.35184, .000864162731], atol=1e-12, rtol=0)
        np.testing.assert_allclose(narrow[:2], [.38352, -.000175140583], atol=1e-12, rtol=0)
        self.assertGreater(raw[2], 0)
        self.assertAlmostEqual(narrow[2], raw[2]/4)
        np.testing.assert_allclose(evaluate([1-v for v in y]), raw, atol=1e-14, rtol=0)

    def test_rolling_and_frozen_scores_can_rank_both_ways(self):
        # All ternary histories for two small calendars, including a 04:00 boundary.
        calendars = ((0, 1, 2, 3, 7, 7.1, 7.2),
                     (0, 1, 2, 3+1/6, 7, 8+14399/86400, 9+14400/86400))
        worse_then_better = better_then_worse = 0
        eps = 1e-12
        for ticks in calendars:
            for scores in product((0., .5, 1.), repeat=7):
                rows = list(zip(ticks, scores))
                gaps = []
                for freeze in (False, True):
                    forecasts, _ = s.trajectory(rows, 7, freeze=freeze)
                    self.assertEqual([i for i, _ in forecasts], [4, 5, 6])
                    gaps.append(sum((p["full"]-scores[i])**2 - (p["read"]-scores[i])**2
                                    for i, p in forecasts) / len(forecasts))
                rolling, frozen = gaps
                worse_then_better += int(rolling > eps and frozen < -eps)
                better_then_worse += int(rolling < -eps and frozen > eps)
        self.assertEqual((worse_then_better, better_then_worse), (608, 150))

    def test_frozen_never_writes_post_lock(self):
        r = self.rows[:4] + [(t,1-y) for t,y in self.rows[4:]]
        a, _ = s.trajectory(self.rows, 7, True)
        b, _ = s.trajectory(r, 7, True)
        self.assertEqual(a,b)
        x, _ = s.trajectory(self.rows, 7)
        z, _ = s.trajectory(r, 7)
        self.assertEqual(x[0], z[0])
        self.assertNotEqual(x[1], z[1])
        self.assertTrue(all(0 <= v <= 1 for _, p in x for v in p.values()))

    def test_prefixes_without_future_observations(self):
        full, _ = s.trajectory(self.rows, 7)
        for i, point in full:
            limited, _ = s.trajectory(self.rows[:i+1], 7)
            self.assertEqual(point, limited[-1][1])

    def test_missing_and_invalid(self):
        for seq in [[], list(reversed(self.rows)), self.rows + [(8.,.5)],
                    self.rows + [(9.,float("nan"))]]:
            with self.assertRaises(ValueError):
                s.trajectory(seq, 7)
        with self.assertRaises(ValueError):
            s.report([self.rows], 7)
        x = s.report([self.rows, self.rows[:5], self.rows[:4]], 7, draws=20)
        self.assertEqual((x["people"],x["reports"]),(2,4))
        self.assertAlmostEqual(x["versus_full"]["read"]["gain"],
                               x["mse"]["read"]-x["mse"]["full"])
