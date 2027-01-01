"""Independent binary-world, tie, eligibility and no-label budgeting checks."""
from itertools import combinations
from math import nan
from unittest import TestCase

from unittest.mock import patch

from research.round50.reachable import audit, possible, prescreen, screen


class ReachableTests(TestCase):
    def test_full_capture_does_not_imply_discrimination(self):
        # 10 reachable offers with identical harmful direction and risk.
        # 12 other withheld offers cannot reach .008 under either label.
        b = [.5]*22
        p = [.509]*10+[.501]*12
        s = b[:2]+p[2:10]+b[10:]
        y = [0, 0]+[1]*8+[0]*12
        r = audit(b, p, s, b, y)
        self.assertEqual((r['offers'], r['reachable'], r['large']), (22, 10, 2))
        self.assertEqual(r['actual']['hits'], 2)
        self.assertEqual(r['actual']['withheld'], 14)
        self.assertEqual(set(r['auroc'].values()), {.5})
        self.assertEqual(r['calibration']['rich']['brier'], .25)
        for name, want in [('ten_percent', .2), ('reachable_withheld', .4), ('all_withheld', 2.)]:
            table = r['budgets'][name]
            self.assertEqual(table['covers_all'], name == 'all_withheld')
            for row in table['methods'].values():
                self.assertAlmostEqual(row['expected_hits'], want)

    def test_tied_auroc_and_cutoff_against_uniform_subset_enumeration(self):
        b = [.5]*10
        p = [.509]*10
        e = [.1]+[.3]*4+[.8]*5
        y = [0, 1, 0, 1, 0, 1, 1, 0, 1, 1]
        r = audit(b, p, b[:3]+p[3:], e, y)
        pairs = [(u, v) for u, i in zip(e, y) if not i for v, j in zip(e, y) if j]
        self.assertAlmostEqual(r['auroc']['rich'],
                               sum((u<v)+.5*(u==v) for u, v in pairs)/len(pairs))
        constrained = [q for q in combinations(range(10), 3) if 0 in q and max(q) <= 4]
        wanted = sum(sum(not y[i] for i in q) for q in constrained)/len(constrained)
        row = r['budgets']['all_withheld']['methods']['rich']
        self.assertEqual(row['expected_hits'], wanted)
        self.assertAlmostEqual(row['precision'], wanted/3)
        self.assertAlmostEqual(row['recall'], wanted/4)
        # The budget and ranking scores have no dependence on the outcome.
        alt = audit(b, p, b[:3]+p[3:], e, [1-i for i in y])
        for name, table in alt['budgets'].items():
            self.assertEqual(table['slots'], r['budgets'][name]['slots'])
            for k, value in table['methods'].items():
                other = r['budgets'][name]['methods'][k]
                self.assertAlmostEqual(value['expected_hits']+other['expected_hits'], table['slots'])

    def test_opposite_directions_calibration_and_order(self):
        b, p = [.9, .12, .3, .9], [.905, .115, .305, .9]
        s, e, y = [p[0], b[1], b[2], b[3]], [.6, .1, .5, .9], [0, 0, 0, 0]
        r = audit(b, p, s, e, y)
        self.assertEqual(r, audit(*(v[::-1] for v in (b, p, s, e, y))))
        self.assertEqual((r['offers'], r['reachable'], r['large']), (3, 2, 1))
        self.assertEqual(r['auroc'], dict(base=0., rich=1., max_harm=1.))
        self.assertAlmostEqual(r['calibration']['rich']['predicted'], .25)
        self.assertAlmostEqual(r['calibration']['rich']['bias'], -.25)
        self.assertAlmostEqual(r['calibration']['rich']['brier'], (.6**2+.1**2)/2)
        self.assertEqual(r['actual']['hits'], 0)
        self.assertEqual(r['budgets']['ten_percent']['slots'], 0)
        self.assertIsNone(r['budgets']['ten_percent']['methods']['rich']['precision'])

    def test_threshold_tolerance_and_no_evaluable_outcome_class(self):
        for extra, count in [(-5e-15, 1), (-2e-14, 0), (0., 1)]:
            p = (.25+.008+extra)**.5
            r = audit([.5], [p], [p], [.7], [1])
            self.assertEqual(r['reachable'], count)
            self.assertIsNone(r['auroc']['rich'])
            self.assertIsNone(r['actual']['recall'])
            if not count:
                self.assertIsNone(r['calibration']['base']['brier'])
        empty = audit([.5], [.5], [.5], [.3], [0])
        self.assertEqual(empty['offers'], 0)
        self.assertFalse(empty['budgets']['all_withheld']['covers_all'])
        self.assertEqual((empty['status'], empty['release']), ('PARTIAL', 'BLOCKED'))

    def test_reject_invalid_action_panel_and_forecasts(self):
        for args in [([],)*5, ([.4], [.5], [.4], [.4], []),
                     ([.4], [.5], [.45], [.5], [1]), ([.4], [.5], [.4], [nan], [1]),
                     ([.4], [.5], [.4], [1.1], [1]), ([.4], [.5], [.4], [.3], [2])]:
            with self.assertRaises(ValueError):
                audit(*args)


class PrescreenTests(TestCase):
    def test_both_signs_and_both_worlds(self):
        for j in range(1, 100):
            b = j/100
            for width in (0., .003, .005, .008):
                reference = max((b+d-y)**2-(b-y)**2
                                for d in (-width, width) for y in (0, 1))
                self.assertEqual(possible(b, width), reference >= .008-1e-14)
        # Either sign can be dangerous, even if the selected one is harmless.
        self.assertTrue(possible(.9, .005))
        self.assertTrue(possible(.1, .005))
        self.assertFalse(possible(.5, .005))
        # Near the threshold, include the policy's factored-excess convention.
        self.assertTrue(possible(.9545122419081762, .0041814630636269196))
        for b, w in ((nan,.1), (.1,.2), (.5,-.1), (.5, True)):
            with self.assertRaises(ValueError):
                possible(b, w)

    def test_pair_before_rich_and_fallback(self):
        def fake_expert(x, model, kind):
            log.append(kind)
            return x[{'long': 0, 'short': 1, 'rich': 2}[kind]]

        for xs, n, where in [([(.88,.90,.89),(.48,.50,.51)], 1, 'possible'),
                             ([(.48,.50,.51),(.48,.50,.49)], 0, 'excluded'),
                             ([(.48,.50,.51)], 0, None),
                             ([(.88,.90,.89),(.50,.50,.52)], 0, None)]:
            for choice in ('possible', 'excluded'):
                log = []
                with patch('dmpm.dose_policy.expert', side_effect=fake_expert):
                    base, pred, flags, calls = screen(xs, {'weight': 1.}, choice)
                self.assertEqual(sum(flags), n)
                self.assertEqual(calls, 2 if choice == where else 0)
                self.assertEqual(log, ['long']*len(xs)+['short']*len(xs)+['rich']*calls)
                if calls == 0:
                    self.assertEqual(pred, base)

    def test_blind_partition_and_non_reusable_iterator(self):
        import json
        from pathlib import Path
        model = json.loads((Path(__file__).resolve().parents[1]/'research/round50/lock.json')
                           .read_bytes())['models']['1']
        xs = [['AAA', 19, .5, [j]*12+[7-j]*2] for j in range(8)]
        def blocks(y):
            for k in range(0, len(xs), 2):
                yield 'A', [[xs[k], y, None], [xs[k+1], 1-y, None]]
        a, scores = prescreen(blocks(1), model)
        b, _ = prescreen(blocks(0), model)
        for arm in ('possible', 'excluded'):
            for key in ('active','rich_calls','possible_people','possible_pairs'):
                self.assertEqual(a[arm][key], b[arm][key])
        for p, q, ref, acted in zip(*(scores[k] for k in
                                     ('possible','excluded','global','selective')), strict=True):
            self.assertEqual(sorted((p, q)), sorted((ref, acted)))
        for bad in ([], [('fit', [])], [('A', [])]):
            with self.assertRaises(ValueError):
                prescreen(bad, model)
