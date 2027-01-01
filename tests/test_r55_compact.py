"""R55 compact decision parity. No private roster or outcome packets."""
from importlib.util import find_spec
from itertools import product
import json
from math import log
from pathlib import Path
from random import Random
from statistics import median
from unittest import TestCase, skipUnless

from dmpm import virtual_memory as ref
from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from research.round55 import compact


def constant(p, table):
    return dict.fromkeys(('short', 'long', 'joint'), [log(p/(1-p))]+[0.]*16) | {
        'table': {'all': table}
    }


def synthetic(bits):
    return [[1440*(i//4)+i, (i//2) % 8, int(y)] for i, y in enumerate(bits)]


class CompactParity(TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/'research'/'round55'/'lock.json'
        cls.locked = json.loads(path.read_bytes())['models']['1']

    def paired(self, events, model):
        source = list(ref.run(events, model, 'virtual', trace=True))
        actual = list(compact.decisions(events, model))
        self.assertEqual(len(actual), len(events)-1)
        for (p, sign), (score, fee, prob, y, info, _) in zip(actual, source, strict=True):
            self.assertEqual((p, sign), (prob, info[4]))
            self.assertEqual((p-y)**2, score)
            self.assertEqual(ref.PROBE+ref.FEE*abs(sign), fee)
        return actual

    def test_all_eight_bit_paths_and_both_signs(self):
        # Make both prior signs positive to stress the decision path. Only
        # a sign with confirming feedback can enter a real forecast.
        model = constant(.5, [[1., 0., 0.]]*2)
        signs = set()
        for path in product(range(2), repeat=8):
            trace = self.paired(synthetic(path), model)
            self.assertEqual(trace[0], (.5, 0))
            signs.update(s for _, s in trace)
        self.assertEqual(signs, {-1, 0, 1})

    def test_sparse_heads_and_serialized_scores_are_identical(self):
        rng = Random(55171)
        rows = []
        for i in range(40):
            t, events = 0, []
            for _ in range(2+3*i):
                t += rng.choice((1, 20, 1439, 1440, 3000))
                events.append([t, rng.randrange(8), rng.randrange(2)])
            self.paired(events, self.locked)
            rows.append([i, events])
        self.assertEqual(compact.ARMS, ('compact',)+ref.ARMS)
        for arm in compact.ARMS:
            source = 'virtual' if arm == 'compact' else arm
            expected = encode(ref.losses(rows, self.locked, source))
            params = compact.subset(self.locked, arm)
            self.assertEqual(encode(params), encode(ref.subset(self.locked, source)))
            self.assertEqual(encode(compact.losses(rows, params, arm)), expected)

    def test_no_action_retrain_or_leakage_from_current_outcome(self):
        events = synthetic('11011010101001000101')
        expected = self.paired(events, self.locked)
        for i in range(1, len(events)):
            other = events[:i]+[[*events[i][:2], 1-events[i][2]]]
            self.assertEqual(self.paired(other, self.locked), expected[:i])

    def test_guard_prior_zero_and_extreme_logits(self):
        for p in (.99425, .99425001, .00575, .00574999):
            path = synthetic([0, int(p > .5), 0])
            trace = self.paired(path, constant(p, [[1., 0., 0.]]*2))
            self.assertEqual(abs(trace[-1][1]), int(.00575 <= p <= .99425))
        model = constant(.5, [[.01, .5, .02]]*2)
        model['joint'] = [100.]+[0.]*16
        model['long'] = [-100.]+[0.]*16
        self.assertTrue(all(s == 0 for _, s in self.paired(synthetic('101010'), model)))

    def test_unknown_arm_and_bad_head_shape_are_rejected(self):
        with self.assertRaises(ValueError):
            compact.subset(self.locked, 'delayed')
        with self.assertRaises(ValueError):
            compact.losses([], self.locked, 'unconfirmed')
        with self.assertRaises(ValueError):
            compact.decisions(synthetic('101'), dict(self.locked, short=[0.]*18))

    @skipUnless(find_spec('numpy'), 'development fit requires NumPy')
    def test_full_fit_uses_identical_model(self):
        rows = [[i, synthetic(path)] for i, path in enumerate(product(range(2), repeat=5))]
        data = dict(fit=rows[::2], cal=rows[1::2])
        for arm in compact.ARMS:
            source = 'virtual' if arm == 'compact' else arm
            self.assertEqual(encode(compact.fit(data, arm)), encode(ref.fit(data, source)))

    @skipUnless(find_spec('numpy') and find_spec('psutil'), 'R55 ledger dependencies')
    def test_counter_tampering_is_rejected_even_if_the_tariff_does_not_change(self):
        from research.round54 import ledger
        from research.round55 import verify
        self.assertEqual(set(verify.RECEIPTS),
                         {'budget.json', 'compact_budget.json', 'reserve_budget.json'})
        for name, (_, engine, checksum) in verify.RECEIPTS.items():
            raw = (verify.HERE/name).read_bytes()
            self.assertEqual(digest(raw), checksum)
            bill = json.loads(raw)
            self.assertEqual(encode(bill)+b'\n', raw)
            arm = bill['serve']['arms'][engine.ARMS[0]]
            # Neither metered units nor median CPU detects this change.
            # The archive gate must reject it before looking for private inputs.
            max(arm['runs'], key=lambda r: r['cpu_ns'])['cpu_ns'] += 1
            self.assertEqual(median(r['cpu_ns'] for r in arm['runs']), arm['median_cpu_ns'])
            with self.assertRaisesRegex(ValueError, 'archived measurement drift'):
                ledger.check(bill, verify.HERE, self.locked, engine, checksum)
