"""R60 synthetic path guarantees. No imports from the production model.

Use exact integer probabilities in millionths. Internal losses are in
10^-12 Brier. A fee in micro-Brier is multiplied by SCALE before booking.
The signed ledger allows only settled gains to finance a later forecast.
"""
from itertools import product

SCALE = 1_000_000
LIMIT = 8_000
PRICE = 30


def _prob(x):
    if type(x) is not int or not 0 <= x <= SCALE:
        raise ValueError("integer probability in millionths required")
    return x


def _loss(p, y):
    return (p-SCALE*y)**2


def worst(base, proposed, price):
    """Exact cost of protecting one move before seeing its binary label."""
    if type(price) is not int or price < 0:
        raise ValueError("nonnegative micro-Brier fee required")
    delta = _prob(proposed)-_prob(base)
    return delta**2+2*max(delta*base,delta*(base-SCALE))+price*SCALE


def trace(events, limit=LIMIT):
    """Replay synthetic (base, reference, proposal, y) with immediate feedback.

    A zero adjustment is free. If the fixed proposal is denied, fall back to
    base without charge. The reference does not alter acceptance. No timing,
    shrinkage or policy performance is inferred by this minimal ledger.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("negative or fractional budget")
    budget = limit*SCALE
    control = inherited = total = 0
    for base,ref,q,y in events:
        _prob(ref)
        requested = q != base
        required = control+worst(base,q,PRICE if requested else 0)
        moved = requested and required <= budget
        pred = q if moved else base
        fee = PRICE*SCALE if moved else 0
        for z in (0,1):
            proposed = _loss(pred,z)+fee
            next_control = control+proposed-_loss(base,z)
            next_inherited = inherited+_loss(base,z)-_loss(ref,z)
            next_total = total+proposed-_loss(ref,z)
            if next_control > budget or next_total != next_control+next_inherited:
                raise ValueError("prefix accounting failure")
            if next_total > budget+next_inherited or max(0,next_total) > budget+max(0,next_inherited):
                raise ValueError("incorrect reference bound")
        if y not in (0,1):
            raise ValueError("binary label required")
        charge = _loss(pred,y)+fee
        control += charge-_loss(base,y)
        inherited += _loss(base,y)-_loss(ref,y)
        total += charge-_loss(ref,y)
        yield dict(moved=moved, denied=requested and not moved,
                   controllable=control, inherited=inherited, total=total,
                   required=required, allowance=budget+max(0,inherited))


def panel(rows, limit=LIMIT):
    """Count each artificial path once, including those with no moves."""
    people = moved = denied = ref_breach = harmed_base = harmed_ref = 0
    peak = inherited_peak = ref_peak = 0
    attempts = forecasts = 0
    for events in rows:
        path = list(trace(events,limit))
        if not path:
            raise ValueError("empty history")
        people += 1
        forecasts += len(path)
        moves = sum(p["moved"] for p in path)
        rejected = sum(p["denied"] for p in path)
        attempts += moves+rejected
        moved += int(moves>0)
        denied += rejected
        ref_breach += int(any(p["total"] > limit*SCALE for p in path))
        harmed_base += int(path[-1]["controllable"]>0)
        harmed_ref += int(path[-1]["total"]>0)
        peak = max(peak,max(p["controllable"] for p in path))
        inherited_peak = max(inherited_peak,max(p["inherited"] for p in path))
        ref_peak = max(ref_peak,max(p["total"] for p in path))
    if not people:
        raise ValueError("empty panel")
    return dict(people=people, forecasts=forecasts, checked_outcome_branches=2*forecasts,
                attempted=attempts, rejected=denied, moves=attempts-denied,
                recipients=moved, coverage=moved/people,
                harmed_vs_base=harmed_base, harmed_vs_reference=harmed_ref,
                ever_over_absolute_reference_cap=ref_breach,
                peak_control=peak/SCALE, peak_inherited=inherited_peak/SCALE,
                peak_vs_reference=ref_peak/SCALE)


def fixed_slots():
    """Same two people, same time, dose and fees. Only labels differ."""
    result = {}
    for name,labels in (("aligned",(1,1,0,0)), ("opposed",(0,0,1,1))):
        rows = [[(500000,500000,502000 if i<2 else 500000,y)]
                for i,y in enumerate(labels)]
        stats = panel(rows)
        result[name] = dict(coverage=stats["coverage"], harmed=stats["harmed_vs_base"],
                            mean_gain=-sum(next(trace(r))["total"] for r in rows)/(4*SCALE))
    result["random_two_mean_gain"] = (result["aligned"]["mean_gain"]+result["opposed"]["mean_gain"])/2
    return result


def report():
    # The grid crosses anchor, comparator and direction, and enumerates every
    # five-step binary history. Grid proportions are not population estimates.
    grid = ([ (b,r,b+d,y) for y in bits ]
            for b,r,d,bits in product((100000,500000,900000), (0,490000,510000,SCALE),
                                       (-4000,0,4000), product((0,1),repeat=5)))
    over = list(trace([(500000,490000,502000,0),(500000,490000,500000,1)]))
    waived = next(trace([(500000,490000,504000,0)],limit=3000))
    def parts(x):
        return {k:x[k]/SCALE for k in ("inherited","controllable","total","allowance")}
    return dict(
        status="PARTIAL", release="BLOCKED", fee=PRICE, cap=LIMIT,
        scope="Synthetic binary labels only. No prevalence, causal, deployment or runtime implication.",
        units="Micro-Brier. Positive cumulative gaps mean more loss. Coverage means any move.",
        accounting="Every prefix: total A-R = inherited B-R + controlled A-B including A fees. B and R are free.",
        bound="Controlled <= cap at both outcomes implies (A-R)+ <= cap + (B-R)+. This is not an absolute cap vs R.",
        experiment="B in .1,.5,.9. R in 0,.49,.51,1. Repeated proposal B + (-.004,0,.004). All 32 label paths.",
        grid=panel(grid), fixed_slots=fixed_slots(),
        examples=dict(
            two_steps="B=.5 R=.49. First +.002 on y=0 then no move on y=1. The first overrun is not erased.",
            first=parts(over[0]), second=parts(over[1]),
            fallback="B=.5 R=.49 y=0. With only 3000 room, +.004 rejected. Base still breaches the reference limit.",
            no_move=parts(waived)))


if __name__ == "__main__":
    import json
    print(json.dumps(report(),sort_keys=True,allow_nan=False))
