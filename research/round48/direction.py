"""R48 post-hoc direction audit. No refit or change to the registered ranking.

python -B -m research.round48.direction ../sealed --replay

Net Brier gain = average over available target days (up to four) minus one fee.
All contributions divide by every eligible account, even for rejected proposals.
Truth masks and outcome floors are retrospective comparisons only.
"""
import json
from math import fsum, sqrt
from pathlib import Path

import numpy as np

from dmpm.activation_cost import encode
from dmpm.safe_strength import State
from . import correction, cost, repair, severity
from .source import checksum


def effects(row):
    days, fee = row["losses"], row["fee"]
    gross = severity._gross(row)
    first = days[0][0]-days[0][3]
    net = gross-fee
    return dict(first=first-fee, prefix=first/len(days)-fee,
                suffix=fsum(b-z for b, _, _, z in days[1:])/len(days), gain=net,
                burden=max(-net, 0.), hurt=int(net < 0), gross_hurt=int(gross < 0),
                first_only=int(len(days) == 1), new_hurt=int(net < 0 <= first-fee),
                avoided_hurt=int(first-fee < 0 <= net))


def summarize(ids, w, records, n):
    data = [(w[i], records[i]) for i in ids if w.get(i, 0)]
    means = ("first", "prefix", "suffix", "gain", "burden")
    counts = ("hurt", "gross_hurt", "first_only", "new_hurt", "avoided_hurt")
    out = dict(accepted=fsum(v for v, _ in data))
    for k in means+counts:
        out[k] = fsum(v*r[k] for v, r in data)/(n if k in means else 1)
    if abs(out["prefix"]+out["suffix"]-out["gain"]) > 1e-13:
        raise ArithmeticError("incomplete day partition")
    return out


def audit(rows):
    weights, cells, slots, _ = repair._allocate(rows)
    ranked, uniform = weights["ranked"], weights["uniform"]
    n = len(rows)
    if not n:
        raise ValueError("empty cohort")
    records = {r["ticket"]: effects(r) for r in rows}
    genuine = {r["ticket"] for r in rows if r["genuine"]}
    corrupt = records.keys()-genuine
    # Re-randomize within the selected true / false counts in each stratum.
    # Truth-first keeps score order within truth classes. It sees no outcomes.
    conditioned, truth_first = {}, {}
    shortage = floor = any_floor = gross_floor = any_gross_floor = 0
    for cell in cells.values():
        k = len(cell)//4
        order = [t for _, t in sorted(cell, key=lambda z: (-z[0], z[1]))]
        yes = [i for i in order if i in genuine]
        no = [i for i in order if i in corrupt]
        truth_first.update({i: 1 for i in (yes+no)[:k]})
        shortage += max(0, k-len(yes))
        # Hindsight lower bounds on count harmed at exactly k. Restricting
        # to as many genuine proposals as possible can only increase this.
        any_floor += max(0, k-sum(records[i]["gain"] >= 0 for i in order))
        any_gross_floor += max(0, k-sum(not records[i]["gross_hurt"] for i in order))
        for group, required in ((yes, min(k, len(yes))), (no, max(0, k-len(yes)))):
            if group:
                q = sum(i in ranked for i in group)/len(group)
                conditioned.update({i: q for i in group})
                floor += max(0, required-sum(records[i]["gain"] >= 0 for i in group))
                gross_floor += max(0, required-sum(not records[i]["gross_hurt"] for i in group))
    flat = dict.fromkeys(records, slots/n)
    def summary(w):
        return summarize(records, w, records, n)
    base, level, mix, chosen = map(summary, (flat, uniform, conditioned, ranked))
    parts = {}
    for field in ("gain", "hurt", "burden"):
        parts[field] = dict(volume=base[field], strata=level[field]-base[field],
                            direction_mix=mix[field]-level[field],
                            within_direction=chosen[field]-mix[field], realized=chosen[field])
    # The two synthetic directions exchange the stored and proposed histories.
    # A fixed independent uniform quota is insensitive to that exchange.
    # The ranked list is not. Never reverse labels on its selected sample.
    signed = [(uniform[r["ticket"]], severity._gross(r)*(1 if r["genuine"] else -1), r["fee"])
              for r in rows]
    def coin(p):
        # Average over allocations first. This SD varies the synthetic coins only.
        sd = sqrt(4*p*(1-p)*fsum((w*g)**2 for w, g, _ in signed))/n
        return dict(gain=fsum(w*((2*p-1)*g-c) for w, g, c in signed)/n, coin_sd=sd,
                    hurt=fsum(w*(p*(g < c)+(1-p)*(-g < c)) for w, g, c in signed),
                    burden=fsum(w*(p*max(c-g, 0)+(1-p)*max(c+g, 0)) for w, g, c in signed)/n)
    return dict(n=n, slots=slots, ranked=chosen, uniform=level, decomposition=parts,
                fixed_true=summarize(genuine, ranked, records, n),
                fixed_false=summarize(corrupt, ranked, records, n),
                truth_first=summary(truth_first), forced_false=shortage,
                hindsight_min_hurt=dict(unrestricted=any_floor, truth_first=floor),
                hindsight_min_gross_hurt=dict(unrestricted=any_gross_floor, truth_first=gross_floor),
                uniform_resimulated=dict(p75=coin(.75), p100=coin(1.)))


def rerank(rows, flips, directions):
    """Pair every draw with its own analytic uniform comparator and exact same quotas."""
    weights, cells, _, _ = repair._allocate(rows)
    strata = {t: j for j, cell in enumerate(cells.values()) for _, t in cell}
    tickets = np.array([r["ticket"] for r in rows])
    group = np.array([strata[t] for t in tickets])
    size = np.bincount(group)
    quota = size//4
    position = np.arange(len(rows))-np.repeat(size.cumsum()-size, size)
    take = position < np.repeat(quota, size)
    uniform = (quota/size)[group]
    original = np.array([r["genuine"] for r in rows])
    chosen = np.array([t in weights["ranked"] for t in tickets])
    scores, profits = [], []
    error = 0.
    for r, flip in zip(rows, flips, strict=True):
        if (r["genuine"] == flip["genuine"] or any(r[k] != flip[k]
                for k in ("day", "bank", "ticket", "support", "fee"))):
            raise ValueError("different account pair")
        # Reversing histories swaps neither/both and content/intensity.
        if any(a != b[::-1] for a, b in zip(r["losses"], flip["losses"], strict=True)):
            raise ArithmeticError("non-reversing intervention")
        error = max(error, abs(r["score"]+flip["score"]+2*r["fee"]))
        pair = (flip, r) if r["genuine"] else (r, flip)
        scores.append([v["score"] for v in pair])
        profits.append([severity._gross(v)-v["fee"] for v in pair])
    if error > 1e-13:
        raise ArithmeticError("reversed score mismatch")
    # Use the actual two scores rather than negating the net score. The
    # order of floating-point subtractions can also matter for tie breaks.
    neg, pos = np.array(scores).T
    bad, good = np.array(profits).T

    def once(bits):
        score = np.where(bits, pos, neg)
        selected = np.zeros(len(group), dtype=bool)
        selected[np.lexsort((tickets, -score, group))[take]] = True
        if np.array_equal(bits, original) and not np.array_equal(selected, chosen):
            raise ArithmeticError("original ranking drift")
        if not np.array_equal(np.bincount(group[selected], minlength=len(size)), quota):
            raise ArithmeticError("changed quota")
        # Hold realized counts of each synthetic direction fixed within stratum.
        tagged = group*2+bits
        mix = np.bincount(tagged, weights=selected)[tagged]/np.bincount(tagged)[tagged]
        net = np.where(bits, good, bad)
        def avg(w):
            return float(np.mean(net*w))
        full, same, base = map(avg, (selected, mix, uniform))
        return dict(ranked=full, uniform=base, gap=full-base, direction_mix=same-base,
                    within_direction=full-same, changed_slots=int(np.count_nonzero(chosen & ~selected)),
                    hurt_gap=float(np.sum((net < 0)*(selected-uniform))),
                    burden_gap=float(np.mean(np.maximum(-net, 0.)*(selected-uniform))))
    return once(original), [once(bits) for bits in directions], error


def describe_draws(original, draws):
    out = {}
    for name, observed in original.items():
        x = np.array([r[name] for r in draws])
        out[name] = dict(mean=float(x.mean()), mcse=float(x.std(ddof=1)/sqrt(len(x))),
                         q05_50_95=np.quantile(x, [.05, .5, .95]).tolist(),
                         original=observed, below_original=int(sum(x < observed)),
                         equal_original=int(sum(x == observed)))
    wins = sum(r["gap"] > 0 for r in draws)
    p = wins/len(draws)
    tradeoff = sum(r["hurt_gap"] < 0 < r["burden_gap"] for r in draws)
    return dict(wins=wins, ties=sum(r["gap"] == 0 for r in draws), win_rate=p,
                fewer_hurt_higher_burden=tradeoff,
                win_mcse=sqrt(p*(1-p)/(len(draws)-1)), metrics=out)


def paired(rows, sealed):
    model = cost.fit(sealed)
    flips = [correction.trial(h, model, r["bank"], r["day"], r["ticket"], not r["genuine"])
             for h, r in zip(cost.histories(sealed), rows, strict=True)]
    rng = np.random.Generator(np.random.PCG64(48006))
    bits = rng.random((256, len(rows))) < .75
    panels = {}
    worst = 0.
    for name in ("all", "A", "B"):
        idx = [j for j, r in enumerate(rows) if name == "all" or name == r["bank"]]
        original, draws, error = rerank([rows[j] for j in idx], [flips[j] for j in idx], bits[:, idx])
        worst = max(worst, error)
        panels[name] = describe_draws(original, draws)
    return dict(draws=256, seed=48006, tickets=48003, original=48002, probability_true=.75,
                max_score_reversal_error=worst, crossed_loss_reversal_exact=True,
                scope="Fixed histories. MC uncertainty over synthetic directions only.",
                gap="Ranked net gain minus its same-draw uniform expectation, per account.",
                panels=panels)


def changed_forecast(history, model):
    """Compare forecasts, not day-mean losses, in the same two histories."""
    left, right = State(), State()
    first, days = True, 0
    for ts, cs in history:
        if ts:
            if any(abs(left.forecast(k, model)-right.forecast(k, model)) > 1e-14
                   for k, _ in ts):
                return True
            days += 1
            if days == 4:
                break
        left.update(cs, model)
        if cs and first:
            src, k, y = cs[0]
            cs = [(src, k, 1-y), *cs[1:]]
            first = False
        right.update(cs, model)
    return False


def fixed_summary(rows, changed):
    """Truth-conditioned diagnostic. No replacement after a perfect veto."""
    n = len(rows)
    take = repair._allocate(rows)[0]["ranked"]
    chosen = [r for r in rows if r["ticket"] in take]
    active = sum(changed[r["ticket"]] for r in chosen)
    gains = [[effects(r)["gain"] for r in chosen if r["genuine"] == v] for v in (True, False)]
    yes, no = gains
    t, f = [fsum(g)/len(g) if g else None for g in gains]
    root = -f/(t-f) if yes and no and t != f else None
    # One top 5% of all accounts. Rejected rows contribute zero. Give every
    # tie at the threshold the same inclusion weight, even for n % 20 != 0.
    harm = [max(0., -v) for g in gains for v in g]+[0.]*(n-len(chosen))
    cutoff = sorted(harm, reverse=True)[(n-1)//20]
    share = (n-20*sum(v > cutoff for v in harm))/(20*harm.count(cutoff))
    def contribution(group):
        return fsum(-v*(1 if -v > cutoff else share) for v in group if -v >= cutoff)*20/n
    a, b = contribution(yes), contribution(no)
    return dict(changed=active, fee_only=len(chosen)-active,
                panel_tail=dict(mass=n/20, genuine=a, corrupt=b, total=a+b),
                veto=dict(checked=len(chosen), remaining=len(yes),
                          vs_decline=fsum(yes)/len(chosen) if chosen else None,
                          vs_original=-fsum(no)/len(chosen) if chosen else None),
                fixed_means=dict(genuine=t, corrupt=f, algebraic_root=root,
                                 feasible_root=root is not None and 0 <= root <= 1,
                                 higher_share_helps=t > f if yes and no else None))


def fixed_roster(rows, sealed):
    take = repair._allocate(rows)[0]["ranked"]
    model = cost.fit(sealed)
    changed = {r["ticket"]: changed_forecast(h, model)
               for r, h in zip(rows, cost.histories(sealed), strict=True) if r["ticket"] in take}
    panels = {k: fixed_summary([r for r in rows if k == "all" or r["bank"] == k], changed)
              for k in ("all", "A", "B")}
    return dict(panels=panels, epsilon=1e-14,
                scope="Fixed 48002/48003 roster. Fee only means no forecast moved above epsilon.",
                veto="Perfect veto, no refill. Signed net headroom per check. Negative fails at zero price.",
                root="Hold both chosen subgroup means fixed. No extrapolation to new directions or rosters.")


def run(sealed):
    rows = list(severity._rows(sealed, False))
    output = {"all": audit(rows), **{k: audit([r for r in rows if r["bank"] == k]) for k in "AB"}}
    original = json.loads(Path(__file__).with_name("results.json").read_bytes())["correction"]
    for name in ("ranked", "uniform"):
        actual = output["all"][name]
        locked = original["policies"][name]
        if (abs(actual["gain"]-locked["horizon"]["gain"]) > 1e-13
                or abs(actual["hurt"]-locked["horizon"]["hurt"]) > 1e-8
                or abs(actual["first"]-locked["first"]["gain"]) > 1e-13):
            raise ArithmeticError("original results differ")
    return dict(status="PARTIAL", release="BLOCKED", post_hoc=True, synthetic=True,
                refit=False, seeds=[48002, 48003], manifest=severity.cost.MANIFEST,
                unit="Net Brier per eligible account. Hurt counts include a fee once.",
                timing="Full-day offline roster. Prefix = day 1 / observed days minus fee.",
                decomposition="Volume is flat random acceptance at the realized overall rate.",
                scope="Truth masks and outcome floors are infeasible online. Uniform coins change the simulation only.",
                panels=output, paired=paired(rows, sealed), fixed_roster=fixed_roster(rows, sealed))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("sealed")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_suffix(".json")
    body = encode(run(args.sealed))+b"\n"
    if args.replay:
        if path.read_bytes() != body:
            raise ValueError("direction mismatch")
    else:
        with path.open("xb") as f:
            f.write(body)
    print("verified" if args.replay else "created", checksum(path))
