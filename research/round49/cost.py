"""Meter all arms in fresh processes, without publishing account-level outputs."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.matched_memory import ARMS, lookup, members, priors, run
from research.round41.cost import summarize
from research.round48.cost import run_one
from .source import validate

LOCK = "2704b6356814c37a6fa2a8a06d33edebd1431736"
LOCKFILE = Path(__file__).with_name('lock.json')


def worker(folder, phase, arm, output):
    import psutil
    root = Path(folder)
    proc = psutil.Process()
    payload = (root/'blocks').read_bytes()
    start = time.process_time_ns()
    raw = (root/'counts' if phase == 'full' else Path(output).with_name('params')).read_bytes()
    table = LOCKFILE.read_bytes()
    policy = json.loads(table)['policy']
    model = priors(json.loads(raw)) if phase == 'full' else json.loads(raw)
    fit = lookup(model)
    fit_ns = time.process_time_ns()-start
    result = [run(h, arm, fit, policy, w) for line in payload.splitlines()
              for h, w in members(json.loads(line)[1], arm)]
    buf = encode(result)
    with open(output, 'xb') as out:
        out.write(buf)
        out.flush()
        os.fsync(out.fileno())
    source, frozen, outcome = digest(payload), digest(encode([model, policy])), digest(buf)
    peak = getattr(proc.memory_info(), 'peak_wset', None)
    if peak is None and sys.platform.startswith('linux'):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = proc.io_counters() if hasattr(proc, 'io_counters') else None
    print(json.dumps(dict(cpu_ns=time.process_time_ns(), elapsed_fit_ns=fit_ns,
                          peak_rss_bytes=peak, payload_bytes=len(payload)+len(raw)+len(table),
                          persisted_bytes=len(buf), source=source, model=frozen, outcome=outcome,
                          read_bytes=getattr(io, 'read_bytes', None),
                          write_bytes=getattr(io, 'write_bytes', None))))


def measure(folder, output):
    import psutil
    root = Path(folder)
    if Path(output).exists():
        raise FileExistsError(output)
    info = validate(root, 'final')
    params = priors(json.loads((root/'counts').read_bytes()))
    model = digest(encode([params, json.loads(LOCKFILE.read_bytes())['policy']]))
    meta = {'hashes': {'test': info['hashes']['blocks']}}
    report = dict(status='PARTIAL', release='BLOCKED', lock=LOCK, python=sys.version.split()[0],
                  psutil=psutil.__version__, platform=sys.platform, model=model, manifest=info)
    scores = {}
    with TemporaryDirectory(dir=root.parent) as where:
        (Path(where)/'params').write_bytes(encode(params))
        for phase in ('serve', 'full'):
            rows = {a: [] for a in ARMS}
            for trial in range(3):
                cut = 4*trial
                for pos, arm in enumerate(ARMS[cut:]+ARMS[:cut]):
                    out = Path(where)/f'{phase}-{trial}-{pos}'
                    row = run_one('research.round49.cost', root, phase, arm, out, meta, model, scores)
                    rows[arm].append(dict(row, trial=trial, position=pos))
                print(phase, trial, flush=True)
            report[phase] = summarize(rows, ARMS, ARMS[1:])
    if validate(root, 'final') != info:
        raise ValueError('changed packet')
    report['scores'] = scores
    with open(output, 'xb') as f:
        f.write(encode(report)+b'\n')


if __name__ == '__main__':
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:])
