"""R53 private per-account four-week scores under the R50 process tariff."""
import json
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode


ROOT = Path(__file__).parent
PARAMS = ROOT/'lock.json'
LOCK = '93b57aac9a94eea811d0e6bf557f13ea694b38e1'


def _model():
    from dmpm import course_memory as m
    return m


def score(groups, model, arm):
    """Only prefixes leave the scorer. Reset all adaptive state between courses."""
    m = _model()
    losses = []
    for _, rows in groups:
        if not rows:
            raise ValueError('empty course')
        state = m.Forecaster(model, arm)
        per_person = [[] for _ in rows]
        for t in range(4):
            end = 21+7*t
            predictions = state.predict([bits[:end] for bits,_ in rows])
            for p, (_,labels), out in zip(predictions, rows, per_person, strict=True):
                if not 0 <= p <= 1 or len(labels)!=4 or labels[t] not in (0,1):
                    raise ValueError('invalid probability or outcome')
                out.append((p-labels[t])**2)
        losses.extend(fmean(one) for one in per_person)
    if not losses:
        raise ValueError('no scores')
    return losses


def worker(root, phase, arm, output):
    import psutil
    m = _model()
    if phase not in ('serve','full') or arm not in m.ARMS:
        raise ValueError('unknown phase or method')
    proc = psutil.Process()
    root = Path(root)
    packet = (root/'blocks').read_bytes()
    start = time.process_time_ns()
    params = root.parent/'dev'/'blocks' if phase=='full' else Path(output).with_name('params')
    raw = params.read_bytes()
    model = m.fit(json.loads(raw),arm) if phase=='full' else json.loads(raw)
    fit_ns = time.process_time_ns()-start
    body = encode(score(json.loads(packet),model,arm))
    with open(output,'xb') as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    peak = getattr(proc.memory_info(),'peak_wset',None)
    if peak is None and sys.platform.startswith('linux'):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = proc.io_counters() if hasattr(proc,'io_counters') else None
    print(json.dumps(dict(source=digest(packet),model=digest(encode(model)),outcome=digest(body),
                          cpu_ns=time.process_time_ns(), fit_ns=fit_ns, peak_rss_bytes=peak,
                          read_bytes=getattr(io,'read_bytes',None),write_bytes=getattr(io,'write_bytes',None),
                          payload_bytes=len(packet)+len(raw),persisted_bytes=len(body))))


def verify(report,scores,meta,lock):
    from research.round50 import cost
    m = _model()
    return cost._verify(report,scores,meta,lock,arms=m.ARMS,parameters=m.subset,lock_id=LOCK)


def measure(test, output):
    from research.round50 import cost
    m = _model()
    cost.measure(test,output,arms=m.ARMS,module='research.round53.cost',
                 parameters=m.subset,params_file=PARAMS,lock_id=LOCK)


if __name__=='__main__':
    if len(sys.argv)==3:
        measure(*sys.argv[1:])
    elif len(sys.argv)==5:
        worker(*sys.argv[1:])
    else:
        raise SystemExit('usage: python -B -m research.round53.cost TEST OUTPUT')
