"""Hindsight reachability with a shared movement budget and individual harm caps."""
from math import fsum, isfinite, sqrt
from collections import defaultdict

from .randomization import DOSE, FEE


CAP = DOSE*(2*.98+DOSE)


def radius(v):
    """Correct sign is known only to the oracle. The adverse residual is 1-v."""
    if not 0 <= v <= 1 or not isfinite(v):
        raise ValueError("invalid absolute residual")
    z = 1-v
    return min(v, CAP/(sqrt(z*z+CAP)+z))


def solve(values):
    """Return (optimal squared-error reduction, movement, active seats).

    At most floor(n/4) slots and .005 times that quota in L1 movement.
    Action fees are excluded from the objective. No access to future labels
    would be available at the time of a real decision.
    """
    if not values or not all(0 <= v <= 1 for v in values):
        raise ValueError('invalid residuals')
    k = len(values)//4
    largest = sorted(values,reverse=True)[:k]
    limits = list(map(radius, largest))
    allowance = DOSE*k
    if fsum(limits) <= allowance:
        shifts = limits
    else:
        lo, hi = 0., 1.
        for _ in range(60):
            mid = (lo+hi)/2
            if fsum(min(u,max(0.,v-mid)) for u,v in zip(limits,largest)) > allowance:
                lo = mid
            else:
                hi = mid
        shifts = [min(u,max(0.,v-hi)) for u,v in zip(limits,largest)]
    return (fsum(s*(2*v-s) for v,s in zip(largest,shifts)), fsum(shifts),
            sum(s > 0 for s in shifts))


def audit(base, outcomes, blocks, oracle, benchmarks):
    """Compare frozen fixed-step oracle to a variable-step relaxation."""
    groups = defaultdict(list)
    for b,y,block in zip(base,outcomes,blocks,strict=True):
        if y not in (0,1) or not .02-1e-14 <= b <= .98+1e-14:
            raise ValueError('bad prediction or target')
        groups[block].append(abs(y-b))
    n, k, global_loss = len(base), oracle['quota'], oracle['base_mean']
    if not k or k != sum(len(v)//4 for v in groups.values()):
        raise ValueError('quota mismatch')
    rows = [solve(v) for v in groups.values()]
    total = fsum(fsum(sorted(v,reverse=True)[:len(v)//4]) for v in groups.values())
    expected = global_loss-(2*DOSE*total-k*DOSE**2)/n
    if abs(expected-oracle['free']['mean']) > 1e-12:
        raise ValueError('oracle mismatch')
    mean = global_loss-fsum(r[0] for r in rows)/n
    active = sum(r[2] for r in rows)
    needed = {}
    for name,target in benchmarks.items():
        # Minimum common step for the best k accounts with both signs available.
        c = n*(global_loss-target)+k*FEE
        discr = total**2-k*c
        step = None if discr < 0 else max(0., c/(total+sqrt(discr)))
        needed[name] = dict(step=step, domain_cap=step*(1.96+step) if step is not None else None)
    return dict(scope='Post hoc, labels known. Relaxed seats, fixed batch L1 and individual cap.',
                deployable=False, cap=CAP, allowance=k*DOSE, used=fsum(r[1] for r in rows),
                active=active, mean=mean, charged_at_raw_optimum=mean+FEE*active/n,
                minimum_common_step=needed)
