"""Regression checks for R54's small, synthetic review cases."""
from unittest import TestCase

from research.round54 import probes


class ProbeTests(TestCase):
    def test_last_trigger_is_not_charged(self):
        for arm in ('fast', 'slow'):
            self.assertEqual(probes.path('10', arm), probes.path('10'))
            self.assertEqual(probes.path('11100011', arm)[1], [4, 7])
        self.assertEqual(probes.path('11110111', 'fast')[1], [5])
        self.assertEqual(probes.path('11110111', 'slow')[1], [5, 6])
        with self.assertRaises(ValueError):
            probes.path('10x')

    def test_all_binary_paths_and_worst_complements(self):
        sweep = probes.enumerate_resets()
        for arm, counts, worst, gap, avg in [
            ('fast', (144, 4, 108), ['01100011', '10011100'], .35876833511424, -.04035504431712),
            ('slow', (160, 4, 92), ['00001000', '11110111'], .17703600973824, -.01761998994432),
        ]:
            row = sweep[arm]
            self.assertEqual((row['wins'], row['ties'], row['losses']), counts)
            self.assertEqual(row['worst'], worst)
            self.assertAlmostEqual(row['max'], gap, places=13)
            self.assertAlmostEqual(row['mean'], avg, places=13)
            self.assertEqual(row['paid_but_unused'], 252)
            self.assertAlmostEqual(row['immediate_stop_excess'], 252*.003/256)

    def test_exit_clock_changes_exposure(self):
        for arm, extra in [('fast', .1342), ('slow', .0097)]:
            ref = probes.path('100')[0]
            self.assertAlmostEqual(float(probes.path('100', arm)[0]-ref), extra)
            paid, hits = probes.path('100', arm, exit_at='charge')
            self.assertEqual(hits, [2])
            self.assertAlmostEqual(float(paid-ref), .003)
            trial, hits = probes.path('100', arm, exit_at='settlement')
            self.assertEqual(hits, [2])
            self.assertAlmostEqual(float(trial-ref), extra)
        with self.assertRaises(ValueError):
            probes.path('100', 'fast', exit_at='other')

    def test_first_settlement_cuts_maximum_but_more_paths_lose(self):
        sweep = probes.enumerate_resets()
        for arm, counts, avg, peak in [
            ('fast', (98, 4, 154), -.01783839776544, .15977422444544),
            ('slow', (52, 4, 200), .0064115691688, .12032304538624),
        ]:
            raw = sweep[arm]
            row = raw['after_settlement']
            self.assertEqual((row['wins'], row['ties'], row['losses']), counts)
            self.assertAlmostEqual(row['mean'], avg, places=13)
            self.assertAlmostEqual(row['max'], peak, places=13)
            self.assertLess(row['max'], raw['max'])
            self.assertGreater(row['losses'], raw['losses'])

    def test_one_error_can_make_a_pair_lose(self):
        pairs = probes.directions()
        self.assertEqual([p['loss_independent'] for p in pairs.values()],
                         [.4624, .1904, .1904, .4816])
        self.assertEqual(pairs['34']['net_1e4'], [156, -44, -44, -244])
        self.assertEqual(pairs['34']['bounds'], [.28, .56])
        self.assertEqual(pairs['34']['loss_independent'], pairs['34']['any_wrong'])
        self.assertLess(pairs['12']['loss_independent'], pairs['12']['any_wrong'])
        self.assertLess(.28**2, pairs['34']['bounds'][0])

    def test_zero_weight_can_still_harm(self):
        scope = probes.dual()
        self.assertAlmostEqual(scope['reset_worst'], .3901)
        self.assertAlmostEqual(scope['critical'], .43175)
        self.assertAlmostEqual(scope['minimum'], .0427269025)
        self.assertIsNone(scope['intervals']['0.04'])
        for name in ('0.045', '0.05'):
            for weight in scope['intervals'][name]:
                p = .2+.6*weight
                peak = max((p-y)**2+.0001-(b-y)**2 for y in (0, 1) for b in (.41, .50))
                self.assertAlmostEqual(peak, float(name))

    def test_compare_every_bill_but_only_phase_median_cpu(self):
        phases = probes.rotations()
        service, cold = phases['service'], phases['cold']
        self.assertEqual(service['gaps_1e4'], [-225, 150, -150])
        self.assertEqual(cold['gaps_1e4'], [395, 770, 470])
        self.assertEqual((service['cpu_cs'], cold['cpu_cs']), ([70, 71], [78, 77]))
        self.assertEqual((service['bills_ok'], cold['bills_ok']), (2, 0))
        self.assertEqual(service['omit_write_ok'], 3)
        self.assertFalse(any(p['passed'] for p in phases.values()))

    def test_repetition_reverses_mean_and_tail_signs(self):
        result = probes.transfer()
        self.assertAlmostEqual(result['events'], -3.38/315)
        self.assertAlmostEqual(result['people'], .008/6)
        self.assertAlmostEqual(result['schools'], .004)
        self.assertAlmostEqual(result['event_tail20'], -.356/63)
        self.assertAlmostEqual(result['person_tail20'], .0224/1.2)
