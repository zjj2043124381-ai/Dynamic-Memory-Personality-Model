"""Post-lock R58 speed diagnostic. No deployment or cost-pass claim.

Compile the frozen valuation cells once per batch, and lazily tabulate the
Bernoulli base on (prefix length, hits, venue). Neither cache survives a
losses call. Only the rolling counts and risk account are person-specific.
"""
from statistics import fmean

from dmpm import recoverable as ref

ARMS = ("lean", "adaptive", "window", "logit", "base")


def _policy(arm):
    if arm not in ARMS:
        raise ValueError("unknown lean comparison")
    return "adaptive" if arm == "lean" else arm


def fit(data, arm="lean"):
    return ref.fit(data, _policy(arm))


def subset(model, arm):
    return ref.subset(model, _policy(arm))


def _prepare(model):
    # A negative exit value vetoes the entire block even if another branch wins.
    menus = {}
    for code, (winner, gains) in ref.compile_menu(model["table"]).items():
        sign, level, cell = code.split("/")
        by_cell = menus.setdefault((int(sign), int(level)), {})
        by_cell[-1 if cell == "pool" else int(cell)] = winner if gains[0] > 0 else None
    return model["prior"], menus, {}


def _batch(seq, prepared, trace=False):
    prior, menus, cache = prepared
    limit = ref.LIMIT + ref.EPS
    query_move = ref.PROBE + ref.MOVE
    doses = ref.DOSES
    out = []
    hits = recent = seq[0][1]
    balance = 0.
    branch = None
    for n in range(1, len(seq)):
        home, y = seq[n]
        key = n, hits, home
        state = cache.get(key)
        if state is None:
            base = ref.posterior(prior, n, hits, home)
            # Cell digit for large disagreement is filled only on entry.
            cell = 1000*(n >= 9) + 100*int(4*base) + home
            state = cache[key] = (base, (base**2, (base-1)**2), cell)
        p, baseline, code = state
        first = n % 3 == 0
        if first:
            branch = None
            gap = recent/3 - p
            sign = (1 if gap > 0 else -1) if abs(gap) >= .1 else 0
            level = 0
        elif branch == "hold":
            sign = initial
        elif branch == "reselect":
            gap = recent/3 - p
            sign = (gap > 0) - (gap < 0)
        else:
            sign = 0

        fee = delta = 0.
        if sign:
            adverse = p if sign > 0 else 1-p
            price = query_move if first else ref.MOVE
            # Keep exactly the reference order of rounding in admission.
            for j in range(level, len(doses)):
                step = doses[j]
                worst = 2*step*adverse + step*step + price
                if balance + worst <= limit:
                    if first:
                        menu = menus[sign, j]
                        branch = menu.get(code + 10*(abs(gap) >= .3), menu[-1])
                        initial, level = sign, j
                    if branch is None:
                        fee = ref.PROBE
                    else:
                        delta, fee = sign*step, price
                    break
            else:
                branch = None
        else:
            branch = None

        # No knowledge of the current result is used before this point.
        q = p + delta
        loss = baseline[y]
        if fee:
            if delta:
                loss = (q-y)**2
            balance += loss + fee - baseline[y]
            if balance > limit or not 0 <= q <= 1:
                raise ValueError("lean risk or probability violation")
        out.append((q, delta, fee) if trace else loss)
        hits += y
        recent += y
        if n >= 3:
            recent -= seq[n-3][1]
    return out


def losses(rows, model, arm):
    if arm != "lean":
        return ref.losses(rows, model, _policy(arm))
    prepared = _prepare(model)
    return [fmean(_batch(seq, prepared)) for _, seq in rows]


def check(rows, model):
    """Compare every action locally and export counts only."""
    prepared = _prepare(model)
    menu, cache = ref.compile_menu(model["table"]), {}
    count = 0
    for _, seq in rows:
        original = ref.corrections(seq, model, "adaptive", cache, menu)
        for (p, step, fee), event in zip(_batch(seq, prepared, True), original, strict=True):
            if (p.hex(), step.hex(), fee.hex()) != (
                    event.p.hex(), event.signed.hex(), event.fee.hex()):
                raise ValueError("lean decision mismatch")
            count += 1
    a, b = losses(rows, model, "lean"), losses(rows, model, "adaptive")
    if any(x.hex() != y.hex() for x, y in zip(a, b, strict=True)):
        raise ValueError("lean raw mean mismatch")
    return dict(people=len(rows), predictions=count, exact=True)


def measure(test, output):
    from research.round50 import cost
    from .cost import HERE, REG
    cost.measure(test, output, arms=ARMS, module="research.round58.lean",
                 parameters=subset, params_file=HERE/"lock.json", lock_id=REG)


def verify(bill, scores, meta, lock):
    from research.round50 import cost
    from .cost import REG
    return cost._verify(bill, scores, meta, lock, arms=ARMS, parameters=subset, lock_id=REG)


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:], engine=sys.modules[__name__])
