"""R54 synthetic meter. No private packets or original OS counters required."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from dmpm.account_holdout import digest, metering
from dmpm.activation_cost import encode
from research.round54 import ledger


class PacketEvidence(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        base = Path(root.name)
        self.test = base/'test'
        module = self.module = SimpleNamespace(ARMS=('a', 'b', 'c'), subset=lambda m, a: m[a])
        weights = {'a': [.1], 'b': [.2, .3], 'c': [.4, .4, .4]}
        params = {k: encode(v) for k, v in weights.items()}
        b = self.bill = dict(status='PARTIAL', release='BLOCKED', python='3.12.15',
                             platform='win32', psutil='7.2.2',
                             models={k: digest(v) for k, v in params.items()})
        for stage, payload in [('dev', b'{"fit":[],"cal":[]}'), ('test', b'[]')]:
            (base/stage).mkdir()
            b[stage] = dict(stage=stage, sha256=digest(payload))
            (base/stage/'blocks').write_bytes(payload)
            (base/stage/'manifest').write_bytes(encode(b[stage]))
        self.lock = dict(development=deepcopy(b['dev']), models={'1': weights})
        for phase in ('serve', 'full'):
            arms = b[phase] = {'arms': {}}
            for i, k in enumerate(module.ARMS):
                payload = 2+(len(params[k]) if phase == 'serve' else 19)
                runs = []
                for t in range(3):
                    row = dict(trial=t, position=(i-4*t) % 3, elapsed_ns=1_000_000,
                               cpu_ns=600000, fit_ns=0, peak_rss_bytes=2**24,
                               read_bytes=8192, write_bytes=4096, persisted_bytes=9,
                               payload_bytes=payload)
                    runs.append(dict(row, **metering(row)))
                arms['arms'][k] = dict(runs=runs)
        self.sha = digest(encode(b)+b'\n')

    def check(self, report, sha=None):
        ledger.check(report, self.test, self.lock, self.module, sha)

    def test_archive_pins_a_single_run_even_if_repriced(self):
        self.check(self.bill, self.sha)
        for sha in ('', '0'*64, digest(encode(self.bill))):
            with self.assertRaises(ValueError):
                self.check(self.bill, sha)
        row = self.bill['full']['arms']['b']['runs'][1]
        row['elapsed_ns'] += 10
        row.update(metering(row))
        self.check(self.bill)
        with self.assertRaises(ValueError):
            self.check(self.bill, self.sha)

    def test_uniform_payload_drift_and_wrong_parameters(self):
        for phase in ('serve', 'full'):
            b = deepcopy(self.bill)
            for arm in b[phase]['arms'].values():
                for row in arm['runs']:
                    row['payload_bytes'] += 1
            with self.assertRaises(ValueError):
                self.check(b)
        self.lock['models']['1']['a'] = [.9]  # same encoded length
        with self.assertRaises(ValueError):
            self.check(self.bill)

    def test_missing_or_changed_input(self):
        (self.test/'blocks').write_bytes(b'{}')
        with self.assertRaises(ValueError):
            self.check(self.bill)
        (self.test/'blocks').write_bytes(b'[]')
        (self.test.parent/'dev'/'manifest').unlink()
        with self.assertRaises(ValueError):
            self.check(self.bill)

    def test_provenance_and_complete_measurements(self):
        for key, bad in [('python', None), ('platform', ''), ('psutil', 0), ('python', 'n/a')]:
            b = deepcopy(self.bill)
            if bad is None:
                del b[key]
            else:
                b[key] = bad
            with self.assertRaises(ValueError):
                self.check(b)
        for k, val in [('trial', False), ('position', 2), ('read_bytes', 0), ('fit_ns', 600001),
                       ('persisted_bytes', 7), ('extra', 1), ('complete', 1), ('units', .4)]:
            b = deepcopy(self.bill)
            b['serve']['arms']['a']['runs'][0][k] = val
            with self.assertRaises(ValueError):
                self.check(b)
        for arm_set in (True, False):
            b = deepcopy(self.bill)
            group = b['full']['arms']
            if arm_set:
                del group['c']
            else:
                group['a']['runs'].pop()
            with self.assertRaises(ValueError):
                self.check(b)

    def test_public_archive_digest(self):
        for name, sha in [('budget.json', ledger.REGISTERED_SHA),
                          ('stream_budget.json', ledger.STREAM_SHA)]:
            path = Path(ledger.__file__).with_name(name)
            self.assertEqual(digest(encode(json.loads(path.read_bytes()))+b'\n'), sha)
