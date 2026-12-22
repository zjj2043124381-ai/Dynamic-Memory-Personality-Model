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
    def test_same_recorded_second_cannot_cross_the_holdout(self):
        eps = .24 / 86400
        for a, b in ((7-eps, 7+eps), (1-eps, 1+eps), (8-eps, 8+eps)):
            with self.assertRaisesRegex(ValueError, "same recorded second"):
                s.trajectory([(0., .5), (a, 0.), (b, .9), (9., .4)], 7.)
        with self.assertRaisesRegex(ValueError, "split"):
            s.trajectory([(0., .5), (7-eps, 0.), (8., .9)], 7.)

    def test_second_precision_calendar_agrees_across_midnight(self):
        eps = .24 / 86400
        base = [(0., 1.), (1., 0.)]
        a = s.trajectory(base+[(7-eps, .3)], 6.)[0][0][1]
        b = s.trajectory(base+[(7., .3)], 6.)[0][0][1]
        self.assertEqual(a, b)
        # An actual full second before the boundary is still usable.
        c = s.trajectory(base+[(7-1/86400, 0.), (7., .3)], 7.)[0]
        self.assertEqual([i for i, _ in c], [3])

    def test_intercept_only_update(self):
        rows = [(0., 1.), (7., 0.), (14., .25)]
        for freeze in (True, False):
            a, b = s.trajectory(rows, 7., freeze=freeze)[0]
            self.assertEqual(a[1]["neutral"], .5)
            self.assertAlmostEqual(a[1]["delta_flat"], .625)
            self.assertAlmostEqual(b[1]["delta_flat"], .625 if freeze else .46875)

    def test_calendar_keys_have_same_read_access(self):
        keys = s._calendar_keys(np.repeat(np.arange(7), 6), np.tile(np.arange(6), 7))
        for i in range(42):
            for j in range(42):
                access = .25 + .375*(i//6 == j//6) + .375*(i%6 == j%6)
                self.assertAlmostEqual(keys[i] @ keys[j], access)

    def test_orthogonal_event_moves_global_but_not_paused_coordinate(self):
        keys = np.array([[1., 0.], [0., 1.], [1., 0.]])
        pred = s._associative_path(keys, [1., .5], 2)
        np.testing.assert_allclose(pred[:2], .5)
        final = dict(zip(s.ASSOCIATIVE, pred[2]))
        self.assertAlmostEqual(final["delta"], .625)
        self.assertAlmostEqual(final["delta_momentum"], .6875)
        self.assertAlmostEqual(final["delta_forget"], .6225)
        self.assertAlmostEqual(final["delta_both"], .685)
        self.assertAlmostEqual(final["delta_local"], .625)

    def test_impulse_kernel_agrees_with_online_updates(self):
        # Independent scalar replay by summing all past residuals. Calendar
        # overlap is computed directly, without constructing feature vectors.
        rows = [(0., 1.), (.25, .3), (1., .6), (7., .9), (8., .2),
                (14., .7), (15.25, .1), (35., .95), (35.5, .4)]
        for freeze in (False, True):
            result = dict(s.trajectory(rows, 7., freeze)[0])
            for name, (beta, alpha, local) in s.ASSOCIATIVE.items():
                if local:
                    continue
                residuals = []
                for t, (day, y) in enumerate(rows):
                    z = .5
                    for k, err in enumerate(residuals):
                        past = rows[k][0]
                        n = len(residuals)-1-k
                        impulse = sum(beta**j * (1-alpha)**(n-j) for j in range(n+1))
                        overlap = .25 + .375*(int(day)%7 == int(past)%7)
                        overlap += .375*(int(day*6)%6 == int(past*6)%6)
                        z += .25 * err * impulse * overlap
                    if day >= 7:
                        self.assertAlmostEqual(result[t][name], min(1., max(0., z)))
                    if day < 7 or not freeze:
                        residuals.append(y-z)

    def test_gradient_uses_unclipped_prediction(self):
        keys = np.ones((7, 1))
        y = [1., 1., 1., 1., 1., 0.]
        predicted = s._associative_path(keys, y, 6)
        j = list(s.ASSOCIATIVE).index("delta_momentum")
        v, w = 0., 0.
        for t, answer in enumerate(y):
            raw = .5 + w
            if t == 5:
                self.assertGreater(raw, 1.)
            v = .5*v + .25*(answer-raw)
            w += v
        self.assertAlmostEqual(predicted[6, j], .5+w)
        self.assertLess(predicted[6, j], 1.)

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

    def test_shrinkage_formula_uses_each_participant_once(self):
        series = [[(0., 0.), (7., 1.)], [(0., 1.), (7., 1.), (8., 1.), (9., 0.)]]
        for freeze in (False, True):
            r = s.report(series, 7., freeze=freeze, draws=19)
            stats = r["shrinkage"]
            def direct(lam):
                values = []
                for rows in series:
                    errors = []
                    for k in range(1, len(rows)):
                        past = [y for _, y in rows[:1 if freeze else k]]
                        pred = .5 + lam*(sum(past)/len(past)-.5)
                        errors.append((pred-rows[k][1])**2)
                    values.append(sum(errors)/len(errors))
                return sum(values)/len(values)
            mse = r["mse"]
            self.assertAlmostEqual(stats["mean_answer"], 5/6)
            self.assertAlmostEqual(mse["shrink_third"], direct(1/3))
            for lam in (0., .123, .5, .75, 1., stats["hindsight_fraction"]):
                risk = ((1-lam)*mse["neutral"] + lam*mse["mean"]
                        - lam*(1-lam)*stats["mean_offset_sq"])
                self.assertAlmostEqual(risk, direct(lam))
                self.assertLessEqual(stats["hindsight_mse"], risk + 1e-14)
        # Constant pre-lock means make every slope equivalent.
        flat = s.report([[(0., .5), (7., y)] for y in (1., .5)], 7., draws=19)
        self.assertEqual(flat["shrinkage"]["mean_offset_sq"], 0.)
        self.assertEqual(flat["shrinkage"]["hindsight_mse"], flat["mse"]["neutral"])

    def test_shrinkage_hindsight_is_not_a_future_input(self):
        rows = [[(0., 1.), (7., y)] for y in (.6, .8)]
        result = s.report(rows, 7., draws=19)
        self.assertAlmostEqual(result["shrinkage"]["hindsight_fraction"], .4)
        self.assertAlmostEqual(result["shrinkage"]["hindsight_mse"], .01)
        for row in rows:
            self.assertAlmostEqual(s.trajectory(row, 7.)[0][0][1]["shrink_third"], 2/3)

    def test_machine_precision_ties_do_not_count_as_losses(self):
        history = [(0., .1), (7., 0.), (14., .276)]
        comp = s.report([history, history], 14., draws=19)["delta_minus_both"]
        self.assertAlmostEqual(comp["gain"], 0.)
        self.assertEqual((comp["worse"], comp["tied"]), (0, 2))

    def test_recovery_audit_counts_only_writes_before_a_prediction(self):
        import json
        rows = [(0., 1.), (1., .1), (2., .2), (7., .5), (14., .5), (21., .8),
                (28., .9), (35., .1), (42., .3)]
        report = s.report([rows, rows], 7., draws=9)
        json.dumps(report, allow_nan=False)
        frozen = s.report([rows, rows], 7., freeze=True, draws=9)
        self.assertEqual(frozen["recovery"]["strengthened"], 0)
        self.assertEqual(frozen["recovery"]["changed"], 0)
        self.assertGreater(report["recovery"]["changed"], 0)
        # No outcome after the last forecast can affect the audit counts.
        _, _, a = s._trajectory(rows, 7., False)
        _, _, b = s._trajectory(rows[:-1]+[(42., 1.)], 7., False)
        self.assertEqual(a, b)
        self.assertGreater(a["crossed"], 0)

    def test_recovery_calendar_matches_independent_source_engine(self):
        rows = [(float(d), y) for d,y in zip((0,1,2,7,14,21,28,35),
                                              (1., .1, .2, .5, .5, .8, .9, .1))]
        _, weights = s.trajectory(rows, 7.)
        for mode in ("recovery", "no_rebound"):
            state = State("p")
            for k, (t,y) in enumerate(rows):
                event = Episode("p", str(k), t, t, (f"d{int(t)%7}", "slot"), 2*y-1)
                state = state.observe([event], Rule(mode=mode))
            np.testing.assert_allclose(weights[s.RULES.index(mode)],
                                       [z.strength for z in state.traces], atol=1e-13, rtol=0.)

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
