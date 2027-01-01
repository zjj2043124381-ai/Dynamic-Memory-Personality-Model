"""Exploratory sign audit on the locked R51 panel. No policy or refit changes."""
from collections import defaultdict
from math import fsum
from statistics import fmean
import json
import sys

from dmpm import quota_memory as qm
from . import source


def summarize(rows):
    """Each row gives day, bank, forecast error probability, forecast and realized net, error."""
    days = sorted({r[0] for r in rows})
    if len(days) < 2:
        raise ValueError('need at least two days for a deletion diagnostic')
    loo = [fmean(r[4] for r in rows if r[0] != d) for d in days]
    banks = {b: fmean(r[4] for r in rows if r[1] == b) for b in sorted({r[1] for r in rows})}
    return dict(n=len(rows), expected_errors=fsum(r[2] for r in rows),
                errors=sum(r[5] for r in rows), expected_net=fmean(r[3] for r in rows),
                observed_net=fmean(r[4] for r in rows), by_bank=banks,
                leave_one_day=[min(loo),max(loo)])


def partition(groups, model):
    if [b for b,_ in groups] != ['A','B']*18:
        raise ValueError('expected 18 pairs of daily banks')
    cells = defaultdict(list)
    for j,(bank,rows) in enumerate(groups):
        xs = [x for x,_ in rows]
        base = qm.forecast(xs,model,'global')
        offers = qm.forecast(xs,model,'all')
        values = []
        selected = qm.forecast(xs,model,'joint',values)
        for (_,y),b,p,z,v in zip(rows,base,offers,selected,values,strict=True):
            if abs(abs(p-b)-qm.STEP) > qm.EPS or z not in (b,p):
                raise ValueError('mismatched action')
            key = ('selected' if z == p else 'withheld') + ('_up' if p > b else '_down')
            raw = (b-y)**2-(p-y)**2
            # Hypothetical fee even for a declined proposal. No severe-risk premium here.
            cells[key].append((j//2, bank, v[1], v[0]-v[3]-qm.PRICE,
                               raw-qm.PRICE, int(raw < -qm.EPS)))
    return {k:summarize(rows) for k,rows in sorted(cells.items())}


def audit(root):
    from . import cost
    meta, groups = source.read(root,'test')
    published = json.loads((cost.ROOT/'results.json').read_bytes())
    if meta != published['test']:
        raise ValueError('different holdout')
    model = json.loads(cost.PARAMS.read_bytes())['models']['1']
    cells = partition(groups,model)
    for choice in ('selected','withheld'):
        reference = published['calibration'][choice]
        sides = [cells[choice+'_'+s] for s in ('up','down')]
        for field in ('n','errors','expected_errors'):
            if abs(fsum(v[field] for v in sides)-reference[field]) > 1e-9:
                raise ValueError('error totals differ')
        for prefix,field in [('', 'observed_net'), ('expected_', 'expected_net')]:
            gross = reference[prefix+'gain']-reference[prefix+'harm']
            if abs(fsum(v['n']*(v[field]+qm.PRICE) for v in sides)-gross) > 1e-9:
                raise ValueError('value totals differ')
    return dict(status='PARTIAL', release='BLOCKED', scope='post hoc on R51', groups=cells)


if __name__ == '__main__':
    print(json.dumps(audit(sys.argv[1]), allow_nan=False, indent=2))
