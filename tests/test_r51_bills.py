"""R51 public-only ledger checks. No packet access or model imports.

The packed input lengths are archival facts for the locked release, independent
of timings. Per-account hashes can only be regenerated with the private input.
They serve here to link arms with identical outcomes, not as new evidence.
"""
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import median
from unittest import TestCase


ROOT = Path(__file__).resolve().parents[1]/'research/round51'
LOCK = 'c200c49e7ef93c2d2d99578ca7e82333e3eb8383'
INPUT = {'dev': 244425, 'test': 203021}
FIXED = ('joint', 'random', 'prob', 'severity', 'gain', 'net', 'wide')
EXPERTS = ('long', 'short', 'decay', 'compact', 'rich')
ARMS = (*FIXED, 'global', 'equal', 'fixed90', *EXPERTS, 'prior', 'all', 'optional')
CAPS = dict(elapsed_ns=120_000_000_000, peak_rss_bytes=512*2**20, write_bytes=64*2**20)


def params(model, arm):
    if arm in (*EXPERTS, 'prior'):
        keys = [arm]
    else:
        keys = ['long','short']
        if arm not in ('equal','fixed90'):
            keys.append('weight')
        if arm in (*FIXED,'all','optional'):
            keys.append('compact')
        if arm == 'wide':
            keys.append('rich')
    return json.dumps({k:model[k] for k in keys}, sort_keys=True,
                      separators=(',',':'), allow_nan=False).encode()


def passes(ref, other):
    """The CPU median and *every* paired bill must pass."""
    return (median(x[0] for x in ref) <= median(x[0] for x in other)
            and all(x[1] <= y[1] for x,y in zip(ref, other, strict=True)))


class PublishedBills(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock, cls.meter, cls.results = (
            json.loads((ROOT/(name+'.json')).read_bytes())
            for name in ('lock','budget','results'))
        cls.model = cls.lock['models']['1']

    def test_clocks_and_frozen_inputs(self):
        for report in (self.lock,self.meter,self.results):
            self.assertEqual((report['status'],report['release']), ('PARTIAL','BLOCKED'))
        self.assertEqual(self.meter['lock'], LOCK)
        self.assertEqual(self.results['lock'], LOCK)
        self.assertEqual(self.lock['development'], self.meter['dev'])
        self.assertEqual(self.results['test'], self.meter['test'])
        for stage, banks, days in [('dev',{'fit','cal'},5), ('test',{'A','B'},18)]:
            meta = self.meter[stage]
            counts = meta['counts']
            self.assertEqual(meta['stage'], stage)
            self.assertRegex(meta['sha256'], r'^[0-9a-f]{64}$')
            self.assertEqual(set(counts['partitions']), banks)
            self.assertEqual(sum(counts['partitions'].values()), counts['scored'])
            self.assertEqual(counts['blocks'], 2*days)
        self.assertEqual(self.results['days'], 18)
        self.assertEqual(self.results['assignment']['blocks'], 2*self.results['days'])
        self.assertEqual(self.results['assignment']['n'], self.meter['test']['counts']['scored'])
        self.assertNotEqual(self.meter['dev']['sha256'], self.meter['test']['sha256'])
        self.assertEqual((self.results['draws'],self.results['bootstrap_seed']), (2000,51001))

    def test_arm_specific_parameters(self):
        self.assertEqual(set(self.meter['models']), set(ARMS))
        self.assertEqual(set(self.meter['scores']), set(ARMS))
        self.assertEqual(set(self.lock['cal_brier']), set(ARMS))
        self.assertTrue(0 <= self.model['weight'] <= 1)
        for k, length in zip(EXPERTS, (4,4,4,9,45)):
            self.assertEqual(len(self.model[k]), length)
        for k in ARMS:
            self.assertEqual(sha256(params(self.model,k)).hexdigest(), self.meter['models'][k])
            self.assertRegex(self.meter['scores'][k], r'^[0-9a-f]{64}$')

    def test_reprice_process_rotations_and_both_phase_gate(self):
        both = dict.fromkeys(ARMS[1:], True)
        persisted = {}
        n = 0
        for phase in ('serve', 'full'):
            obj = self.meter[phase]
            self.assertEqual(obj['caps'], CAPS)
            self.assertEqual((obj['status'],obj['release'],obj['lifecycle']),
                             ('PARTIAL','BLOCKED','BLOCKED'))
            self.assertEqual(set(obj['arms']), set(ARMS))
            recomputed = {}
            valid = True
            for i,arm in enumerate(ARMS):
                billed = obj['arms'][arm]
                self.assertEqual(len(billed['runs']), 3)
                extra = len(params(self.model,arm)) if phase == 'serve' else INPUT['dev']
                rows = []
                for rotation, row in enumerate(billed['runs']):
                    n += 1
                    self.assertEqual((row['trial'],row['position']),
                                     (rotation,(i-4*rotation)%len(ARMS)))
                    self.assertEqual(row['payload_bytes'], INPUT['test']+extra)
                    self.assertTrue(0 <= row['fit_ns'] <= row['cpu_ns'])
                    key = self.meter['scores'][arm]
                    self.assertEqual(persisted.setdefault(key, row['persisted_bytes']),
                                     row['persisted_bytes'])
                    for field in (*CAPS,'persisted_bytes','payload_bytes','cpu_ns','read_bytes'):
                        self.assertIs(type(row[field]), int)
                        self.assertGreater(row[field], 0)
                    bad = {k for k, cap in CAPS.items() if row[k] > cap}
                    self.assertTrue(row['complete'])
                    self.assertEqual(set(row['violations']), bad)
                    valid &= not bad
                    bill = (row['elapsed_ns']/10**9*(1+row['peak_rss_bytes']/2**30)
                            + row['write_bytes']/2**30)
                    self.assertAlmostEqual(bill, row['units'], delta=1e-14)
                    rows.append((row['cpu_ns'],bill))
                self.assertEqual(median(v[0] for v in rows), billed['median_cpu_ns'])
                self.assertAlmostEqual(median(v[1] for v in rows), billed['median_units'], delta=1e-14)
                recomputed[arm] = rows
            self.assertIs(obj['within_caps'], valid)
            wins = {a: valid and passes(recomputed['joint'], recomputed[a]) for a in ARMS[1:]}
            self.assertEqual(wins, obj['paired_cost_pass'])
            self.assertIs(obj['strict_cost'], all(wins.values()))
            for arm in wins:
                both[arm] &= wins[arm]
        self.assertEqual(n, 108)
        self.assertEqual(self.results['paid'], sum(both.values()))
        for arm, paid in both.items():
            row = self.results['contrasts']['joint-'+arm]
            self.assertIs(row['cost_pass'], paid)
            self.assertIs(row['joint_pass'], paid and row['risk_pass'])

    def test_one_bad_rotation_or_cpu_fails_even_with_lower_median_bill(self):
        ref = [(2,1.), (3,1.), (2,1.)]
        self.assertTrue(passes(ref, [(2,2.),(2,2.),(2,2.)]))
        self.assertFalse(passes(ref, [(2,2.),(2,2.),(2,.99)]))
        self.assertFalse(passes(ref, [(1,2.),(1,2.),(3,2.)]))

    def test_duplicate_outputs_and_assignment_fees(self):
        results = self.results
        methods, hashes = results['methods'], self.meter['scores']
        self.assertEqual(set(methods), set(ARMS))
        n = results['assignment']['n']
        k = results['assignment']['quota']
        self.assertEqual(results['assignment']['action_fee'], .000025)
        self.assertEqual(results['assignment']['dose'], .005)
        self.assertEqual(set(results['contrasts']), {'joint-'+x for x in ARMS[1:]})
        banks = self.meter['test']['counts']['partitions']
        identities = {a for a in ARMS if hashes[a]==hashes['joint']}
        self.assertEqual(identities, {'joint','net','optional'})
        self.assertEqual(len(set(hashes.values())), len(ARMS)-len(identities)+1)
        for arm in ARMS:
            v = methods[arm]
            self.assertAlmostEqual(v['charged'], v['mean']+.000025*v['actions']/n, delta=1e-12)
            if arm in FIXED:
                self.assertEqual(v['actions'], k)
            if arm in identities:
                self.assertEqual(v, methods['joint'])
                self.assertEqual(results['overlap'][arm], k)
            if arm == 'joint':
                continue
            row = results['contrasts']['joint-'+arm]
            self.assertAlmostEqual(row['net_difference'], methods['joint']['charged']-v['charged'],
                                   delta=1e-12)
            mean = fsum(banks[k]*x for k,x in row['bank_means'].items())/n
            self.assertAlmostEqual(mean, row['mean']['estimate'], delta=1e-12)
            if arm in identities:
                self.assertFalse(row['risk_pass'] or row['joint_pass'])
                for metric in ('mean','tail','paired','incidence'):
                    self.assertEqual(row[metric], dict(estimate=0.,upper=1.))
