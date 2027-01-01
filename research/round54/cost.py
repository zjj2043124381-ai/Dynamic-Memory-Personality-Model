"""Fit on the development panel and reuse the previous two-phase process meter."""
import json
from pathlib import Path
import sys

from dmpm import reset_memory as m
from dmpm.activation_cost import encode
from research.round50 import cost
from research.round50.source import read
from . import source

HERE = Path(__file__).parent
REG = '92778e7d99a8aa2e815a562cadc87ce45c9ac7c3'


def train(csv, directory):
    meta = source.development(csv, directory)
    data = read(directory, 'dev')[1]
    return dict(development=meta, models={'1': m.fit(data)}, status='PARTIAL',
                release='BLOCKED', protocol=REG)


def measure(test, output):
    cost.measure(test, output, arms=m.ARMS, module=__name__ if __name__ != '__main__'
                 else 'research.round54.cost', parameters=m.subset,
                 params_file=HERE/'lock.json', lock_id=REG)


def verify(bill, scores, meta, lock):
    return cost._verify(bill, scores, meta, lock, arms=m.ARMS,
                        parameters=m.subset, lock_id=REG)


def worker(test, phase, arm, output, *, engine=m):
    # R50 expects aligned group inputs; R54 scores repeated observations per person.
    import os
    import psutil
    import time
    from dmpm.account_holdout import digest
    if phase not in ('full', 'serve') or arm not in engine.ARMS:
        raise ValueError('unknown phase or arm')
    proc = psutil.Process()
    root = Path(test)
    packet = (root/'blocks').read_bytes()
    start = time.process_time_ns()
    params = root.parent/'dev'/'blocks' if phase == 'full' else Path(output).with_name('params')
    raw = params.read_bytes()
    model = engine.fit(json.loads(raw), arm) if phase == 'full' else json.loads(raw)
    fit_ns = time.process_time_ns()-start
    body = encode(engine.losses(json.loads(packet), model, arm))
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


if __name__ == '__main__':
    worker(*sys.argv[1:])
