"""R54 packet and provenance checks in addition to the R50 score and tariff replay.

The digest pins a particular archived run. A fresh measurement has its own
timings and cannot authenticate the original machine or the original run.
"""
import json
from pathlib import Path
import re

from dmpm.account_holdout import digest, metering
from dmpm.activation_cost import encode


REGISTERED_SHA = 'a7ef449aefabe7207692357ea5f3f09b8efa494f705018b5314c16ef485872b7'
STREAM_SHA = 'c95695c6c0256374a959f9fc4355979ec421d9673a79c146c01026efd6699733'
_COUNTERS = {'elapsed_ns', 'cpu_ns', 'trial', 'position', 'fit_ns', 'read_bytes',
             'write_bytes', 'persisted_bytes', 'payload_bytes', 'peak_rss_bytes'}
_DERIVED = {'complete', 'violations', 'units'}


def _size(folder, stage, manifest):
    actual = json.loads((folder/'manifest').read_bytes())
    packet = (folder/'blocks').read_bytes()
    if (not packet or actual['stage'] != stage or actual['sha256'] != digest(packet)
            or encode(actual) != encode(manifest)):
        raise ValueError(f'wrong {stage} input')
    return len(packet)


def _check(bill, test_path, lock, module, archived_digest):
    if archived_digest is not None and digest(encode(bill)+b'\n') != archived_digest:
        raise ValueError('archived measurement drift')
    if bill['status'] != 'PARTIAL' or bill['release'] != 'BLOCKED':
        raise ValueError('incorrect release state')
    if (bill['platform'] not in ('win32', 'linux')
            or any(not re.fullmatch(r'\d+\.\d+\.\d+[\w.+-]*', bill[k])
                   for k in ('python', 'psutil'))):
        raise ValueError('invalid meter environment')
    test = Path(test_path)
    service_bytes = _size(test, 'test', bill['test'])
    training_bytes = _size(test.parent/'dev', 'dev', bill['dev'])
    if encode(bill['dev']) != encode(lock['development']):
        raise ValueError('wrong development packet')

    arms = module.ARMS
    outputs = {}
    params = {k: encode(module.subset(lock['models']['1'], k)) for k in arms}
    if bill['models'] != {k: digest(v) for k, v in params.items()}:
        raise ValueError('incorrect parameter payload')
    for phase in ('serve', 'full'):
        group = bill[phase]['arms']
        if set(group) != set(arms):
            raise ValueError('incomplete arm set')
        for index, arm in enumerate(arms):
            runs = group[arm]['runs']
            size = service_bytes + (training_bytes if phase == 'full' else len(params[arm]))
            if type(runs) is not list or len(runs) != 3:
                raise ValueError('incomplete rotations')
            for t, row in enumerate(runs):
                if (set(row) != _COUNTERS | _DERIVED
                        or any(type(row[k]) is not int or row[k] < 0 for k in _COUNTERS)
                        or row['trial'] != t or row['position'] != (index-4*t) % len(arms)
                        or row['fit_ns'] > row['cpu_ns']):
                    raise ValueError('invalid counter or rotation')
                if (row['payload_bytes'] != size or
                        outputs.setdefault(arm, row['persisted_bytes']) != row['persisted_bytes']):
                    raise ValueError('wrong packet or score length')
                expected = metering(row)
                if not expected['complete'] or encode({k: row[k] for k in _DERIVED}) != encode(expected):
                    raise ValueError('unavailable or altered measurements')


def check(bill, test_path, lock, module, archived_digest=None):
    """Validate input bytes, receipts and optional archive identity, never grant a pass.

    The R50 verifier must still check score vectors, overall caps, paired
    costs and the lock ID. A truthful over-cap run remains a failed comparison.
    """
    try:
        _check(bill, test_path, lock, module, archived_digest)
    except (KeyError, TypeError, OSError, OverflowError) as exc:
        raise ValueError('missing or malformed meter evidence') from exc
