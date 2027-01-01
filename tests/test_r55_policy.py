"""Regression tests use invented sequences and published aggregates only."""
import json
import math
from pathlib import Path
from unittest import TestCase, skipUnless
from importlib.util import find_spec

from dmpm import virtual_memory as m
from research.round55 import reserve, source

HERE = Path(__file__).resolve().parents[1]/'research'/'round55'


def constant():
    model = {k: [0.]*17 for k in ('short', 'long', 'joint')}
    model['table'] = {'all': [[0., .5, .006], [.004, .4, .001]]}
    return model


def stream(n=20):
    return [[30*i, (i//4) % 8, int(i % 4 != 0)] for i in range(n)]


class R55Policy(TestCase):
    def test_source_order_valid_denominators_and_tie(self):
        self.assertEqual(source.minute('2016/1/2 1:06'), 1506)
        self.assertIsNone(source.reduce_event(8, {2}, {}))
        self.assertEqual(source.reduce_event(8, {2, 4}, {'a': [.3, .5], 'b': [1.]}),
                         [8, 7, 1])
        schools = list('ABCDEF')
        index = source.assign(schools, {'p': 'D'}, {'p': set(range(10))})
        self.assertEqual(index['D'], 0)
        self.assertEqual(index, source.assign(schools[::-1], {'p': 'D'}, {'p': set(range(10))}))

    def test_future_is_not_visible_to_any_head_or_q(self):
        events = stream(16)
        model = json.loads((HERE/'lock.json').read_bytes())['models']['1']
        for arm in m.ARMS+m.ABLATIONS:
            full = list(m.run(events, model, arm, trace=True))
            for i in (1, 2, 9, 14):
                alt = events[:i] + [events[i][:2]+[1-events[i][2]]]
                row = list(m.run(alt, model, arm, trace=True))[-1]
                self.assertEqual(row[1:3]+row[4:], full[i-1][1:3]+full[i-1][4:], (arm, i))

    def test_last_five_respects_prefix(self):
        out = list(m.run(stream(8), {}, 'window', trace=True))
        self.assertEqual(out[0][2], .25)
        self.assertEqual(out[-1][2], (1+sum(t[2] for t in stream(8)[2:7]))/8)

    def test_q_applies_matured_reward_before_next_choice(self):
        q = m.DynamicQ()
        choices = [.3, .8, .15, .5, .4]
        self.assertEqual(q.predict('A', choices), .3)
        q.observe('A', choices, 1)
        self.assertEqual(q.q['A'], [0.]*5)
        self.assertEqual(q.predict('A', choices), .8)
        self.assertAlmostEqual(q.q['A'][1], .25*(.7**2-.2**2))
        self.assertEqual(q.predict('B', choices), .3)

    def test_same_anchor_shadow_independent_of_readout(self):
        states = []
        for arm in ('virtual', 'unconfirmed', 'slow', 'fast', 'blend'):
            out = list(m.run(stream(), constant(), arm, trace=True))
            states.append([x[5] for x in out])
            if arm != 'unconfirmed':
                self.assertEqual(out[0][1], m.PROBE)
                self.assertEqual(out[0][4][4], 0)
        self.assertTrue(all(s == states[0] for s in states))

    def test_opposed_additive_signs_and_hard_gate_veto(self):
        shadow = m.Shadow()
        shadow.n = 2
        shadow.fast = [.003, -.0031]
        shadow.slow = [-.0031, .003]
        ev = [[0., 1., .00015], [.000068, 0., 0.]]
        def act(name):
            return shadow.decide(.5, .5, .5, ev, name)
        self.assertEqual((act('fast'), act('slow')), (0, 1))
        self.assertEqual((act('blend_fast'), act('blend_slow'), act('consensus')), (-1, 1, 0))

    def test_direction_totals_and_harm_magnitude(self):
        bins = m.calibrate([[0, stream(35)], [1, stream(11)]], constant())
        for pair in bins.values():
            total = sum(pos-prob*harm for pos, prob, harm in pair)
            self.assertAlmostEqual(total, -2*(m.STEP**2+m.FEE))
            for pos, prob, harm in pair:
                self.assertGreaterEqual(min(pos, prob, harm, 1-prob), 0.)

    def test_repeated_reserves_never_spend_unsettled_profit(self):
        for late in (True, False):
            for mode in ('virtual', 'direct', 'screened', 'staged'):
                for cap in (0., .000005, .005, .008):
                    path = reserve.spend(stream(98), constant(), mode, cap, late)
                    running = 0.
                    for delta, sign, fee, _, available, _ in path:
                        running += delta
                        self.assertLessEqual(running, cap+m.TOL)
                        self.assertGreaterEqual(available, -m.TOL)
                        if sign:
                            self.assertEqual(fee, m.PROBE+m.FEE)

    def test_open_reserve_traces_reproduce_reference(self):
        events = stream(112)
        model = json.loads((HERE/'lock.json').read_bytes())['models']['1']
        for late in (False, True):
            for mode, arm in (('virtual', 'virtual'), ('direct', 'unconfirmed')):
                path = reserve.spend(events, model, mode, math.inf, late)
                ref = m.run(events, model, arm, trace=True, delayed=late)
                for actual, expected in zip(path, ref, strict=True):
                    self.assertEqual(actual[1:3], (expected[4][4], expected[1]))
                    self.assertAlmostEqual(actual[0]+actual[-1], expected[0]+expected[1])

    @skipUnless(find_spec('numpy'), 'requires NumPy')
    def test_reporting_cut_does_not_reinitialize_history(self):
        from research.round55 import evaluate
        panel = list(evaluate.simulate([[3, stream(9)], [7, stream(10)]], constant()))
        after = list(evaluate.subset(panel, 8))
        self.assertEqual(len(after), 1)
        self.assertEqual(after[0][1]['virtual'][0][5][0], 8)
        self.assertEqual(after[0][1]['virtual'], panel[1][1]['virtual'][-1:])

    def test_registry_and_negative_claims(self):
        def read(name):
            return json.loads((HERE/name).read_bytes())
        for name in ('lock', 'budget', 'results', 'audit', 'reserve', 'reserve_budget', 'compact_budget'):
            obj = read(name+'.json')
            self.assertEqual((obj['status'], obj['release']), ('PARTIAL', 'BLOCKED'))
        result = read('results.json')
        for name in ('all', 'long'):
            x = result[name]
            self.assertFalse(any(d['joint_pass'] for d in x['comparisons'].values()))
            self.assertEqual(x['diagnostic']['counts']['action_breach'], 0)
            self.assertGreater(x['diagnostic']['counts']['fallback_breach'], 0)
            self.assertEqual(x['diagnostic']['counts']['opposed'], 0)
            self.assertGreater(x['diagnostic']['counts']['blend_opposed'], 0)
        self.assertGreater(result['controls']['delayed']['virtual']['delta'], 0)
        self.assertLess(result['controls']['all']['virtual']['delta'], 0)
