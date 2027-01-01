"""R50. Meter isolated fresh fits and frozen service, never export person rows."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.dose_policy import ARMS, fit, forecast, needed
from research.round41.cost import summarize
from research.round48.cost import run_one
from .source import read

LOCK = '7419902b27183b3e755bce2239bf05e323501e45'
PARAMS = Path(__file__).with_name('lock.json')


def subset(model, arm):
    return {k: model[k] for k in needed(arm)}


def worker(root, phase, arm, output, *, trainer=fit, predictor=forecast):
    import psutil
    proc = psutil.Process()
    dev, test = Path(root).parent/'dev', Path(root)
    packet = (test/'blocks').read_bytes()
    start = time.process_time_ns()
    raw = (dev/'blocks' if phase == 'full' else Path(output).with_name('params')).read_bytes()
    model = trainer(json.loads(raw), arm=arm) if phase == 'full' else json.loads(raw)
    fit_ns = time.process_time_ns()-start
    scores = []
    for _, group in json.loads(packet):
        values = predictor([row[0] for row in group], model, arm)
        scores.extend((p-row[1])**2 for p, row in zip(values, group, strict=True))
    body = encode(scores)
    with open(output, 'xb') as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    peak = getattr(proc.memory_info(), 'peak_wset', None)
    if peak is None and sys.platform.startswith('linux'):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = proc.io_counters() if hasattr(proc, 'io_counters') else None
    print(json.dumps(dict(source=digest(packet), model=digest(encode(model)), outcome=digest(body),
                          cpu_ns=time.process_time_ns(), fit_ns=fit_ns, peak_rss_bytes=peak,
                          read_bytes=getattr(io, 'read_bytes', None),
                          write_bytes=getattr(io, 'write_bytes', None),
                          payload_bytes=len(packet)+len(raw), persisted_bytes=len(body))))


def measure(test, output, *, arms=ARMS, module='research.round50.cost',
            parameters=subset, diagnostics=None, params_file=PARAMS, lock_id=LOCK):
    import psutil
    if Path(output).exists():
        raise FileExistsError(output)
    root = Path(test)
    dev, _ = read(root.parent/'dev', 'dev')
    meta, groups = read(root, 'test')
    lock = json.loads(params_file.read_bytes())
    if dev != lock['development']:
        raise ValueError('training data mismatch')
    params = {arm: encode(parameters(lock['models']['1'], arm)) for arm in arms}
    report = dict(status='PARTIAL', release='BLOCKED', lock=lock_id, python=sys.version.split()[0],
                  platform=sys.platform, psutil=psutil.__version__, dev=dev, test=meta,
                  models={k: digest(v) for k, v in params.items()}, scores={})
    with TemporaryDirectory(dir=root.parent) as td:
        for phase in ('serve', 'full'):
            rows = {a: [] for a in arms}
            for trial in range(3):
                i = 4*trial % len(arms)
                for pos, arm in enumerate(arms[i:]+arms[:i]):
                    if phase == 'serve':
                        (Path(td)/'params').write_bytes(params[arm])
                    row = run_one(module, root, phase, arm, Path(td)/'scores',
                                  {'hashes': {'test': meta['sha256']}}, report['models'][arm],
                                  report['scores'])
                    rows[arm].append(dict(row, trial=trial, position=pos))
                print(phase, trial, flush=True)
            report[phase] = summarize(rows, arms, arms[1:])
    if read(root, 'test')[0] != meta or read(root.parent/'dev', 'dev')[0] != dev:
        raise ValueError('input drift')
    if diagnostics is not None:
        detail, losses = diagnostics(groups, lock['models']['1'])
        _verify(report, losses, meta, lock, arms=arms, parameters=parameters, lock_id=lock_id)
        report['diagnostics'] = detail
    with open(output, 'xb') as f:
        f.write(encode(report)+b'\n')


def verify(report, scores, test, lock):
    try:
        return _verify(report, scores, test, lock)
    except (KeyError, TypeError, OverflowError) as e:
        raise ValueError('invalid ledger') from e


def _verify(report, scores, test, lock, *, arms=ARMS, parameters=subset, lock_id=LOCK):
    """Reconstruct all derivatives from the raw process counters."""
    if (report['lock'] != lock_id or report['test'] != test or report['dev'] != lock['development']
            or report['status'] != 'PARTIAL' or report['release'] != 'BLOCKED'):
        raise ValueError('meter identity')
    n = test['counts']['scored']
    if type(n) is not int or n <= 0 or any(len(scores[k]) != n or any(
            type(x) not in (int, float) or not 0 <= x <= 1 for x in scores[k]) for k in arms):
        raise ValueError('unaligned or unbounded scores')
    models = {k: encode(parameters(lock['models']['1'], k)) for k in arms}
    expected = {k: digest(v) for k, v in models.items()}
    blobs = {k: encode(scores[k]) for k in arms}
    if report['models'] != expected or report['scores'] != {k: digest(v) for k, v in blobs.items()}:
        raise ValueError('model or outcome mismatch')
    passed = {k: True for k in arms[1:]}
    for phase in ('serve', 'full'):
        rows, packets = {}, set()
        raw = {'elapsed_ns','cpu_ns','trial','position','fit_ns','read_bytes','write_bytes',
               'persisted_bytes','payload_bytes','peak_rss_bytes'}
        for arm in arms:
            rows[arm] = []
            for row in report[phase]['arms'][arm]['runs']:
                if (set(row) != raw | {'complete','violations','units'} or any(
                        type(row[k]) is not int or row[k] < 0 for k in raw)):
                    raise ValueError('invalid counter fields')
                packets.add(row['payload_bytes']-(len(models[arm]) if phase == 'serve' else 0))
                if (row['persisted_bytes'] != len(blobs[arm]) or
                        not 0 <= row['fit_ns'] <= row['cpu_ns']):
                    raise ValueError('counter mismatch')
                rows[arm].append({k: v for k, v in row.items() if k not in ('units', 'complete', 'violations')})
        if len(packets) != 1 or min(packets) <= 0:
            raise ValueError('unequal input sizes')
        rebuilt = summarize(rows, arms, arms[1:])
        if encode(rebuilt) != encode(report[phase]):
            raise ValueError('reprice failure')
        for k in arms[1:]:
            passed[k] &= rebuilt['paired_cost_pass'][k]
    return passed


if __name__ == '__main__':
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:])
