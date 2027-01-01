"""R55 synthetic counterexamples. All integer scores are in micro-Brier.

Forecasts and event probabilities in the exact calculations are thousandths.
No outcomes from the external cohort are read or inferred here.
"""
from fractions import Fraction as F
from importlib.util import find_spec
from math import log
from unittest import TestCase, skipUnless

from dmpm import reset_memory as ref, virtual_memory as vm
from research.round54.exit_audit import win_interval


def gain(anchor, p, q):
    """Expected net gain from an active adjustment. The anchor is free."""
    # Integrate both binary outcomes independently of the signed-step formula.
    return sum(F(w, 1000)*((anchor-y)**2-(p-y)**2)
               for y, w in ((0, 1000-q), (1000, q))) - 25


def risk(b, h, p):
    return -min(gain(a, p, y) for a in (b, h) for y in (0, 1000))


class SignedPolicyCounterexamples(TestCase):
    """Mechanism examples with the 25-unit action price before the R55 probe bill."""

    def test_small_doses_buy_safety_but_raise_the_break_even_threshold(self):
        self.assertEqual((ref.DOSE, ref.FEE, ref.CAP), (.004, .000025, .008))
        # With nonzero fee f, the threshold is t(d)=(d+f/d)/2. A smaller
        # dose strictly increases it for 0<d<=4 since 4**2<25, in these units.
        cuts = [(d + F(25, d))/2 for d in (1, 2, 3, 4)]
        self.assertEqual(cuts, [13, F(29, 4), F(17, 3), F(41, 8)])
        for d, cutoff in enumerate(cuts, 1):
            self.assertEqual(gain(500, 500+d, 500+cutoff), 0)
        # The smaller dose can unlock a profitable otherwise forbidden action.
        b, h, q = 494, 489, 520
        self.assertEqual([risk(b, h, b+d) for d in (4, 3)], [8908, 7913])
        self.assertEqual(gain(b, b+3, q), 122)
        self.assertGreater(gain(h, b+3, q), 0)
        self.assertFalse(ref.safe(b/1000, h/1000, 1))

    def test_virtual_start_fee_and_personal_harm_are_different_questions(self):
        # Four simulated first steps (500 -> 510) do not change any score.
        # Only the first two people act later, with three paid actions in total.
        active = [gain(500, F('500.2'), 1000)-25, gain(500, F('500.05'), 0), 0, 0]
        self.assertEqual(sum(active), F('74.9575'))
        for who, cutoff, total in [((0, 1, 2, 3), '18.739375', '-25.0425'),
                                   ((2, 3), '37.47875', '24.9575')]:
            self.assertEqual(sum(active)/len(who), F(cutoff))
            charged = [g-25*(i in who) for i, g in enumerate(active)]
            self.assertEqual(sum(charged), F(total))
            self.assertEqual(sum(x < 0 for x in charged), 3)

    def test_safe_and_profitable_regions_can_be_disjoint(self):
        self.assertEqual(risk(500, 505, 507), 7074)
        self.assertEqual([gain(a, 507, 520) for a in (500, 505)], [206, 31])
        lo, hi = win_interval(.507, .500, .505)
        self.assertTrue(lo < .520 < hi)
        # At q=.530, to beat the .510 anchor after paying, p must exceed
        # .510. But every such p violates the .500 anchor's loss cap at y=0.
        self.assertLess(risk(500, 510, 505), 8000)
        self.assertGreater(min(gain(a, 530, 530) for a in (500, 510)), 0)
        self.assertGreater(risk(500, 510, 510), 8000)
        self.assertGreater(min(gain(a, 507, 507) for a in (500, 520)), 0)
        self.assertEqual(risk(500, 520, 507), 12674)

    def test_same_absolute_dose_is_not_a_matched_per_action_ceiling(self):
        for steps, l2, value in [((4, -4), 16, -1), ((7, -1), 25, 8)]:
            self.assertEqual(sum(map(abs, steps)), 8)
            self.assertEqual(sum(d*d for d in steps)/2, l2)
            self.assertEqual(sum(gain(500, 500+d, q) for d, q in
                                 zip(steps, (508, 498), strict=True))/2, value)
            self.assertTrue(all(risk(500, 500, 500+d) < 8000 for d in steps))
        # Exhaustive integer pairs. With both doses capped and sum fixed at
        # 2*cap, equality forces both to saturate even for real-valued doses.
        self.assertEqual([(a, b) for a in range(5) for b in range(5) if a+b == 8],
                         [(4, 4)])

    def test_joint_error_severity_reverses_choice_even_at_a_safe_dose(self):
        # Equal latent sign error and equal marginal error magnitudes, but the
        # larger deviation lies on opposite sides. Label errors differ.
        self.assertGreater(risk(500, 500, 510), 8000)
        self.assertLess(risk(500, 500, 504), 8000)
        for counts, wrong, large, small in [((193, 201), 406, -275, -101),
                                             ((207, 199), 394, 25, 19)]:
            rates = [F(c*1000, 400) for c in counts]
            self.assertEqual(sum(q < 500 for q in rates), 1)
            self.assertEqual(sorted(abs(q-500) for q in rates), [F('2.5'), F('17.5')])
            self.assertEqual(800-sum(counts), wrong)
            for d, expected in [(10, large), (4, small)]:
                self.assertEqual(sum(gain(500, 500+d, q) for q in rates)/2, expected)

    def test_delayed_feedback_can_reverse_the_disagreement_ranking(self):
        # Relative to the preceding event only reports arriving by +10 are
        # known. Do not backfill a later report, even when the sign is known.
        fast = [600, 400, 550, 400, 600, 400, 600, 400]
        slow = [400, 600, 650, 400, 400, 600, None, None]
        lag = [6, 6, 6, 6, 11, 12, None, None]
        y = [1000*int(t) for t in '10100101']
        seen = [i for i, delta in enumerate(lag) if delta is not None and delta <= 10]
        pairs = [i for i in seen if (fast[i]-500)*(slow[i]-500) < 0]
        self.assertEqual((len(seen), pairs), (4, [0, 1]))
        self.assertEqual([sum((p[i]-y[i])**2 for i in pairs)/2 for p in (fast, slow)],
                         [160000, 360000])
        for p, support, expected in [(fast, range(8), '265337.5'), (slow, seen, '250325'),
                                     (fast, pairs, '227506.25')]:
            cost = sum((p[i]-v)**2+25 if i in support else (500-v)**2
                       for i, v in enumerate(y))
            self.assertEqual(F(cost, 8), F(expected))

    def test_pending_risk_must_be_reserved_against_the_same_budget(self):
        self.assertEqual(risk(795, 795, 800), 8000)
        for p, worst in [(505, 5050), (504, 4041)]:
            self.assertEqual(risk(500, 500, p), worst)
            self.assertLess(worst, 8000)
            self.assertGreater(2*worst, 8000)
            # With the same binary outcome for both legs of each pair, the
            # all-zero trajectory realizes the full cumulative reservation.
            self.assertEqual(-2*gain(500, p, 0), 2*worst)


class ShadowDecisionExamples(TestCase):
    """R55 tariff: 5 for each shadow, another 25 for an actual adjustment."""

    def test_profitable_vs_center_can_hurt_a_real_anchor(self):
        # At a +/-4 correction from the minimax center, both directions
        # pass the hard cap. The nearer anchor still wins in expectation.
        for s in (-1, 1):
            near, far = 500+3*s, 500-3*s
            p, q = 500+4*s, 500+7*s
            self.assertEqual(risk(near, far, p)+5, 7037)
            effects = [gain(a, p, q)-5 for a in (500, far, near)]
            self.assertEqual(effects, [10, 61, -23])
            # A center that already paid the probe is a different contrast.
            self.assertEqual(gain(500, p, q), 15)
            self.assertEqual(gain(500, p, 500+F(23, 4)*s)-5, 0)

    def test_simulation_cost_can_make_even_a_fallback_infeasible(self):
        b = F('894.482')
        self.assertEqual(risk(890, 944, b)-25, F('7998.048324'))
        self.assertGreater(risk(890, 944, b)-25+5, 8000)
        # At these other anchors a move hitting one anchor is no certificate.
        self.assertEqual(risk(10, 90, 90)+5, 8030)
        self.assertEqual(risk(496, 504, 500)-25+5, 3989)
        self.assertEqual([risk(496, 504, p)+5 for p in (496, 504)], [8030, 8030])

    def test_prepaid_risk_is_per_person_not_an_average_or_a_shared_pool(self):
        # Counterfactual reservation on two offered upward steps in a row.
        # The per-action cap alone does not maintain this extra cumulative cap.
        first = 5  # shadow-only contact
        pending = risk(500, 500, 504)+5
        self.assertEqual(pending, 4046)
        self.assertLessEqual(first+pending, 8000)
        self.assertEqual(first+2*pending, 8097)
        self.assertLess((first+2*pending)/3, 8000)
        # Resolve one pending action exactly once before pricing the next one.
        settled = [-gain(500, 504, y)+5 for y in (0, 1000)]
        self.assertEqual(settled, [4046, -3954])
        self.assertEqual([first+s+pending for s in settled], [8097, 97])
        self.assertEqual([first+max(0, s)+pending for s in settled], [8097, 4051])

    def test_integer_grid_against_both_labels_and_both_anchor_orders(self):
        # For l,h in thousandths the center is an integer on this finer grid.
        scale = 2_000_000
        micro = scale*scale//1_000_000
        counts = [0, 0, 0, 0, 0]
        for l in range(0, 1001, 10):
            for h in range(l, 1001):
                z, w = 2000*l, 2000*h
                b = 2000*h-h*h+l*l
                a, c = (l/1000, h/1000) if h % 2 else (h/1000, l/1000)
                p, radius = vm.minimax(a, c)
                self.assertAlmostEqual(p, b/scale, places=14)
                self.assertAlmostEqual(radius, (b*b-z*z)/scale**2, places=14)
                bits = 0
                for s, mask in ((0, 4), (1, 1), (-1, 2)):
                    u = b+s*8000
                    fee = 30 if s else 5
                    loss = max((u-y)**2-(x-y)**2 for y in (0, scale) for x in (z, w))
                    ok = 0 <= u <= scale and loss <= (8000-fee)*micro
                    checked = (vm.safe(p+s*vm.STEP, a, c) if s else
                               radius+vm.PROBE <= vm.CAP+vm.TOL)
                    self.assertEqual(checked, ok, (l, h, s))
                    bits += mask*int(ok)
                self.assertIn(bits, (0, 4, 5, 6, 7))
                counts[bits-3 if bits else 0] += 1
        # No safe fallback, fallback alone, up alone, down alone, both signs.
        self.assertEqual(counts, [47602, 576, 941, 900, 582])

    def test_inclusive_boundary_and_a_strictly_larger_risk(self):
        self.assertEqual((vm.FEE, vm.PROBE, vm.STEP, vm.CAP, vm.TOL),
                         (.000025, .000005, .004, .008, 1e-14))
        for a, s in [(.99425, 1), (.00575, -1)]:
            p = a+s*vm.STEP
            self.assertAlmostEqual(vm.risk(p, a, a, vm.PROBE+vm.FEE), .008, places=14)
            self.assertTrue(vm.safe(p, a, a))
            shift = s*1e-8
            self.assertFalse(vm.safe(p+shift, a+shift, a+shift))

    def test_positive_value_after_paying_does_not_justify_starting_the_probe(self):
        q = .5055
        good = vm.benefit(.5, 1, .004)
        bad = vm.benefit(.5, 0, .004)
        evidence = [(0., 1., .004), (q*good, 1-q, -bad)]
        s = vm.Shadow()
        self.assertEqual(s.decide(.5, .5, .5, evidence, 'virtual'), 0)
        s.mature(.5, 1)
        self.assertEqual(s.decide(.5, .5, .5, evidence, 'virtual'), 1)
        self.assertAlmostEqual(q*good+(1-q)*bad, .000003)
        self.assertEqual(gain(500, 504, F('505.5'))-5, -2)

    def test_delayed_pending_actions_can_breach_a_cumulative_cap(self):
        model = {k: [0.]*17 for k in ('short', 'long', 'joint')}
        model['table'] = {'all': [[0., 1., .004], [.004, 0., 0.]]}
        events = [(2, 0, 0), (3, 0, 1), (4, 0, 1),
                  (1440, 0, 0), (1450, 0, 0), (2880, 0, 1)]
        for late, counts, actions, total in [
                (False, [0, 1, 2, 3, 4], [0, 1, 1, 0, 0], 107),
                (True, [0, 0, 2, 2, 4], [0, 0, 1, 1, 0], 8107)]:
            tr = list(vm.run(events, model, 'virtual', delayed=late, trace=True))
            self.assertEqual([v[5][0] for v in tr], counts)
            self.assertEqual([v[4][4] for v in tr], actions)
            self.assertEqual([round(v[1]*1e6) for v in tr], [5+25*a for a in actions])
            self.assertAlmostEqual(sum(v[0]+v[1]-.25 for v in tr), total/1e6)
            self.assertTrue(all(vm.risk(v[2], .5, .5, v[1]) <= vm.CAP for v in tr))

    def test_day_embargo_hides_the_first_label_and_same_day_feedback(self):
        # Nonconstant heads make the first forecast sensitive to any leaked y.
        model = {k: [0.]*15+[1., 1.] for k in ('short', 'long', 'joint')}
        model['table'] = {'all': [[0., 1., .004], [.004, 0., 0.]]}
        times = [1437, 1438, 1439, 1440, 1441, 2879, 2880]

        def replay(day, late):
            e = [(t, 0, int(t//1440 == day)) for t in times]
            tr = vm.run(e, model, 'virtual', delayed=late, trace=True)
            return [(v[2], v[4], v[5]) for v in tr]

        self.assertNotEqual(replay(0, False)[0], replay(-1, False)[0])
        for day, stop in ((0, 2), (1, 5)):
            changed, reference = replay(day, True), replay(-1, True)
            self.assertEqual(changed[:stop], reference[:stop])
            self.assertNotEqual(changed[stop], reference[stop])

    @skipUnless(find_spec('numpy') and find_spec('psutil'), 'R55 evaluation dependencies')
    def test_unpaid_shadow_cannot_write_into_a_later_decision(self):
        from research.round55.reserve import spend
        model = {k: [0.]*17 for k in ('short', 'long', 'joint')}
        model['table'] = {'all': [[0., 1., .004], [.004, 0., 0.]]}
        cases = []
        for y in (0, 1):
            events = [(1, 0, 0), (2, 0, 1), (1440, 0, 1), (1441, 0, y), (2880, 0, 0)]
            open_path = list(vm.run(events, model, 'virtual', delayed=True, trace=True))
            self.assertEqual(open_path[-1][4][4], y)
            restricted = list(spend(events, model, 'virtual', .004053, True))
            self.assertEqual(list(spend(events, model, 'screened', .004053, True)),
                             restricted)
            # Only two micro-Brier remain at minute 1441. The label that
            # matures tomorrow may update the anchors, but no shadow was paid.
            self.assertEqual([v[1] for v in restricted], [0, 1, 0, 1])
            self.assertEqual([round(v[2]*1e6) for v in restricted], [5, 30, 0, 30])
            self.assertEqual([round(v[4]*1e6) for v in restricted], [4048, 2, 2, 3956])
            cases.append(restricted)
        self.assertEqual(*cases)

    @skipUnless(find_spec('numpy') and find_spec('psutil'), 'R55 evaluation dependencies')
    def test_screening_needs_a_safe_sign_with_a_positive_prior(self):
        from research.round55.reserve import spend
        events = [(1, 0, 0), (2, 1, 1), (3, 1, 1), (4, 1, 1)]
        model = {k: [0.]*17 for k in ('short', 'long', 'joint')}
        model['table'] = {'all': [[0., 1., .004], [.004, 0., 0.]],
                          '16': [[0., 0., 0.], [0., 0., 0.]]}
        # The subject switch has no profitable prior. Charge nothing, and
        # require a new paid observation before any subsequent forecast moves.
        rows = list(spend(events, model, 'screened', .008, False))
        self.assertEqual([v[1] for v in rows], [0, 0, 1])
        self.assertEqual([round(v[2]*1e6) for v in rows], [0, 5, 30])
        # At .995 the only profitable sign points up and violates the cap.
        # A safe *different* sign is insufficient to open the gate.
        self.assertTrue(vm.safe(.991, .995, .995))
        self.assertFalse(vm.safe(.999, .995, .995))
        for key in ('short', 'long', 'joint'):
            model[key][0] = log(199.)
        rows = list(spend(events, model, 'screened', .008, False))
        self.assertTrue(all((v[1], v[2], v[4]) == (0, 0., .008) for v in rows))
