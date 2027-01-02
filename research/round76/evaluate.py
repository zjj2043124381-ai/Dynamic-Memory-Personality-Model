"""R76 paired synthetic withdrawal trial. PARTIAL / BLOCKED.

Only report(fresh=True) requests the registered seeds. The small grid
and development seeds are exploratory. Aggregate results and trajectory
digests contain no user data. Exact equality refers to matched, observable
actions and spendable balances, not erased receipts or prior behavior.
"""
from collections import Counter
from hashlib import sha256
import json

from . import policy as p, replay


def _payload(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()


def _path(out, future, path, absent, labels):
    left, paid = p.end(path.prefix)
    last = path.future[-1]
    out.update(people=1, prefix_debit=paid, release_ticks=path.release,
               extra_lock_at_revoke=max(0, left-path.release),
               refundable_violation=int(path.release > left),
               any_excess=int(last.paid > p.B), total_paid=last.paid,
               final_available=last.balance, prefix_reads=len(path.prefix),
               prefix_acted=sum(z.debit > 0 for z in path.prefix),
               release_diff=int(path.release != absent.release),
               unpaid_lock=max(0, p.B-last.balance-last.paid),
               true_remaining_diff=int(paid != p.end(absent.prefix)[1]))
    out["max_true_paid"] = max(out["max_true_paid"], last.paid)
    out["max_overspend"] = max(out["max_overspend"], last.paid-p.B)
    mismatch = state = permission = trigger = False
    ever = later = material = later_material = False
    excess = 0.
    for j, (row, x, ref, y) in enumerate(zip(future, path.future, absent.future,
                                            labels, strict=True)):
        changed = x.p != ref.p
        acted = x.p != row.q
        eligible = row.offer != row.q
        mismatch |= changed
        state |= x.balance != ref.balance
        permission |= (x.cap > 0 and row.public) != (ref.cap > 0 and row.public)
        trigger |= acted != (ref.p != row.q)
        ever |= acted
        restored = len(future)//2 <= j < 3*len(future)//4
        later |= acted and restored
        substantial = abs(x.p-row.q) >= .0001
        material |= substantial
        later_material |= substantial and restored
        loss = (x.p-y)**2
        delta = loss - (row.offer-y)**2
        excess += loss-(row.q-y)**2
        out["max_prediction_gap"] = max(out["max_prediction_gap"], abs(x.p-ref.p))
        out.update(future_reads=1, feasible_offer=int(eligible), acted=int(acted),
                   clipped=int(acted and x.p != row.offer), material=int(substantial),
                   restored_movement=abs(x.p-row.q) if restored else 0.,
                   blocked=int(not acted and eligible), changed=int(changed),
                   net_vs_base=(row.q-y)**2-loss, lost_gain=max(0., delta),
                   avoided_harm=max(0., -delta), loss=loss,
                   gap_absent=loss-(ref.p-y)**2, movement=abs(x.p-row.q))
    out["worst_mean_excess_or_zero"] = max(out["worst_mean_excess_or_zero"], excess/len(future))
    out.update(hurt_vs_base=int(excess > 0), helped_vs_base=int(excess < 0),
               any_prediction_diff=int(mismatch), any_balance_diff=int(state),
               any_permission_diff=int(permission), any_trigger_diff=int(trigger),
               any_future_action=int(ever), any_reauthorized_action=int(later),
               any_material_action=int(material), any_reauthorized_material=int(later_material))


def _units(arm, case):
    """Conceptual standalone operations for ONE exposed history.

    Counterfactual compute counts under a no-reuse implementation. One
    correction uses one shadow, the support floor uses two. These counts
    exclude the separate paired never-exposed evaluation, replay checks,
    oracle work and compilation. They are not elapsed time or prices.
    """
    work = 3 if arm == "common" else 2 if arm in ("repair", "refund") else 1
    a, b = len(case.prefix), len(case.future)
    return Counter(binds=work+3, offer_lookups=a*work+b,
                   shadow_steps=a*(work-1), admission_calls=a*work+b)


def evaluate(cases):
    totals = {a:Counter() for a in p.ARMS}
    digest = sha256()
    cohorts = {}
    n = 0
    for case in cases:
        n += 1
        prefix, future = p.prepare(case)
        raw = replay.rebuild(case)
        p.require((prefix, future) == raw and len(future) == len(case.labels)
                  and all(type(y) is int and y in (0, 1) for y in case.labels))
        digest.update(_payload(case))
        curves = cohorts.setdefault(str(len(case.prefix)), {a:[0, 0, 0, 0] for a in p.ARMS})
        original = None
        for arm in p.ARMS:
            paths = p.execute(arm, prefix, future, len(case.history))
            replay.check(case, arm, paths, raw)
            if arm == "spend":
                original = tuple(x.prefix for x in paths)
            if arm in ("repair", "common", "refund"):
                p.require(original == tuple(x.prefix for x in paths))
            digest.update(_payload((arm, paths)))
            for present in paths[1:]:
                _path(totals[arm], future, present, paths[0], case.labels)
                totals[arm].update(_units(arm, case))
            line = curves[arm]
            line[0] += 1
            line[1] += int(any(x.p != y.p for x, y in
                               zip(paths[1].future, paths[2].future, strict=True)))
            line[2] += int(any(x.p != y.p for t in paths[1:] for x, y in
                               zip(paths[0].future, t.future, strict=True)))
            line[3] += int(paths[1].future[0].p != paths[2].future[0].p)
    p.require(n > 0)
    for arm, out in totals.items():
        if arm != "refund":
            p.require(out["max_true_paid"] <= p.B and not out["refundable_violation"])
        if arm in ("fixed", "appointment", "personal", "escrow", "renew", "common"):
            p.require(not any(out[k] for k in ("release_diff", "any_prediction_diff",
                  "any_balance_diff", "any_permission_diff", "any_trigger_diff")))
    return dict(blocks=n, trajectory_sha256=digest.hexdigest(),
                counts={k:dict(v) for k,v in totals.items()},
                curve_fields=["triples", "twin_gap_ever", "vs_absent_ever", "twin_gap_first"],
                by_prior_reads=cohorts)


def report(*, fresh=False):
    p.require(type(fresh) is bool)
    seeds = p.FRESH if fresh else p.DEV
    return dict(status="PARTIAL", release="BLOCKED", all_process_cost="BLOCKED",
                seeds=list(seeds), budget=p.B, scale=p.r.SCALE,
                domain="synthetic, one preregistered source, fixed public clock",
                lattice=evaluate(p.lattice()),
                long=evaluate(case for seed in seeds for case in p.panel(seed)))
