"""Check a negotiation baseline in a second bargaining domain."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.special import expit

from .negotiation import encode, folds, read_release
from .turns import ridge_fit


FILES = ("34033ff87565b9fc9eb0efe867e9d3e32456dbe1528cd1683f94a84b09f66ace",
         "03b35dc18bd90d87dac46893ac4db8ab3eed51786d192975be68d3bab38e306e",
         "c802f15f80ea3066d429375393319d7234daacbd6a26a6ad5afd0ad78a2f7736")
SPLITS = ("train", "validation", "test")
SEED = 641028


def item_key(s):
    title = " ".join(str(s["Title"]).casefold().split())
    category = str(s["Category"]).strip().casefold()
    if not title or not category:
        raise ValueError("need item title and category")
    return hashlib.sha256((category+"\n"+title).encode()).hexdigest()[:24]


def extract_one(chat):
    kbs = chat["scenario"]["kbs"]
    key = item_key(kbs[0]["item"])
    events = chat["events"]
    j = next((j for j, event in enumerate(events) if event["action"] == "offer"), None)
    if j is None:
        return key, "no_offer"
    if j+1 >= len(events):
        return key, "missing_reply"
    offer, reply = events[j:j+2]
    source = int(offer["agent"])
    if source not in (0, 1) or reply["action"] not in ("reject", "accept", "quit"):
        return key, "other_followup"
    target = 1-source
    if int(reply["agent"]) != target:
        return key, "same_agent"
    own = kbs[target]
    seller = str(own["personal"]["Role"]).lower()
    if seller not in ("buyer", "seller") or item_key(own["item"]) != key:
        return key, "bad_role_or_item"
    try:
        ask = float(own["item"]["Price"])
        data = offer["data"]
        price = float(data["price"] if isinstance(data, dict) else data)
    except (KeyError, TypeError, ValueError):
        return key, "price_missing"
    if not (math.isfinite(price) and math.isfinite(ask) and price >= 0 and ask > 0):
        return key, "price_invalid"
    speech = []
    for event in events[:j]:
        if event["action"] == "message":
            if not isinstance(event["data"], str) or event["agent"] not in (0, 1):
                return key, "bad_message"
            size, flags = encode(event["data"])
            speech.append((int(event["agent"] == target), size, flags))
    return key, (int(seller == "seller"), price/ask, reply["action"], speech)


def extract(chats):
    records = []
    excluded = Counter()
    items = set()
    for chat in chats:
        key, result = extract_one(chat)
        items.add(key)
        if isinstance(result, str):
            excluded[result] += 1
        else:
            records.append((key, *result))
    return dict(items=sorted(items), excluded=dict(excluded), records=records)


def release(paths):
    if len(paths) != 3:
        raise ValueError("expected train, validation and test")
    parts = []
    for path, name, fingerprint in zip(paths, SPLITS, FILES):
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != fingerprint:
            raise ValueError(f"expected original {name} bytes")
        parts.append(extract(json.loads(data)))
    return parts


def isolate(parts, clean=False):
    """Reserve the test items first. Block by normalized category and title across splits."""
    if len(parts) != 3:
        raise ValueError("expected all splits")
    data, counts, blocked = {}, {}, set()
    for name, part in reversed(list(zip(SPLITS, parts))):
        raw = part["records"]
        allowed = [r for r in raw if r[0] not in blocked]
        keep = [r for r in allowed if not clean or 0 < r[2] <= 2]
        if not keep:
            raise ValueError(f"no eligible items in {name}")
        blocked.update(part["items"])
        data[name] = keep
        counts[name] = dict(eligible=len(raw), overlap=len(raw)-len(allowed), kept=len(keep),
                            excluded=part["excluded"], invalid=sum(not 0 < r[2] <= 2 for r in allowed),
                            items=len({r[0] for r in keep}), responses=dict(Counter(r[3] for r in keep)))
    return [data[k] for k in SPLITS], counts


def profile(speech, role, mode):
    flags = [v for who, size, v in speech if who == role]
    if not flags:
        return np.zeros(10)
    x = ((np.array(flags[::-1])[:, None] >> np.arange(10)) & 1).astype(float)
    if mode == "last":
        return x[0]
    if mode == "mean":
        return x.mean(axis=0)
    age = np.arange(len(x), dtype=float)
    if mode == "recent":
        w = np.exp2(-age/2)
    elif mode == "neutral":
        w = (np.exp2(-age)+np.exp2(-age/6))/2
    else:
        raise ValueError("unknown profile")
    return w@x/w.sum()


def features(row):
    _, seller, ratio, reply, speech = row
    # Positive relative price is better for a selling responder. A lower offer benefits a buyer.
    c = [1., seller, (2*seller-1)*(min(ratio, 2.)-1)]
    out = dict(base=c)
    for key in ("neutral", "recent", "mean", "last", "trim_two"):
        x = (profile(speech[:-2], 1, "neutral") if key == "trim_two"
             else profile(speech, 1, key))
        out[key] = [*c, x[1]-x[2]]
        if key == "neutral":
            out["all"] = [*c, *profile(speech, 0, "neutral"), *x]
    return out


def design(rows):
    x = [features(row) for row in rows]
    data = {k: np.array([r[k] for r in x], float) for k in x[0]}
    y = np.array([r[3] == "accept" for r in rows], float)
    _, group = np.unique([r[0] for r in rows], return_inverse=True)
    return data, y, group


def estimate(train, tests):
    x, y, _ = train
    params = {k: ridge_fit(v, y[:, None])[:, 0] for k, v in x.items()}
    result = []
    for features_, labels, group in tests:
        z = {k: features_[k]@w for k, w in params.items()}
        z["constant"] = np.full(len(labels), math.log(y.mean()/(1-y.mean())))
        loss = {k: np.logaddexp(0, (1-2*labels)*v) for k, v in z.items()}
        gain = loss["all"]-loss["neutral"]
        by_item = np.bincount(group, weights=gain)/np.bincount(group)
        role = features_["base"][:, 1]

        def subgroup(mask):
            return float(gain[mask].mean()) if mask.any() else None

        result.append(dict(loss={k: float(v.mean()) for k, v in loss.items()},
                           brier={k: float(np.mean((expit(v)-labels)**2)) for k, v in z.items()},
                           gain=float(gain.mean()), item_equal=float(by_item.mean()),
                           positive_items=int((by_item > 0).sum()),
                           accepted=subgroup(labels == 1),
                           other=subgroup(labels == 0),
                           seller=subgroup(role == 1), buyer=subgroup(role == 0)))
    return result


def cluster_draw(group, rng):
    size = int(group.max())+1
    weight = np.bincount(rng.integers(size, size=size), minlength=size)
    return np.repeat(np.arange(len(group)), weight[group])


def resample(train, tests, draws):
    """Draw whole normalized listings, independently per split. Refit before scoring."""
    rng = np.random.default_rng(SEED)
    x, y, group = train
    keys = ("neutral", "all", "base", "mean", "recent", "trim_two")
    values = []
    for _ in range(draws):
        tr = cluster_draw(group, rng)
        beta = {k: ridge_fit(x[k][tr], y[tr, None])[:, 0] for k in keys}
        pair = []
        for a, b, item in tests:
            ix = cluster_draw(item, rng)
            loss = {k: np.logaddexp(0, (1-2*b[ix])*(a[k][ix]@beta[k])).mean() for k in keys}
            pair.append([loss[k]-loss["neutral"] for k in keys[1:]])
        values.append(pair)
    bounds = np.quantile(values, [.025, .975], axis=0)
    return [{name: bounds[:, i, j].tolist() for j, name in enumerate(keys[1:])}
            for i in range(len(tests))]


def variants(rows):
    """Secondary controls visible at the offer, without using the reply text."""
    out = []
    for row in rows:
        speech = row[-1]
        base = features(row)["base"]
        half = [profile(speech, role, "neutral") for role in (0, 1)]
        h = np.concatenate(half)
        x = {"proposer": [*base, *half[0]], "responder": [*base, *half[1]],
             "both_polarities": [*base, *[p[1]-p[2] for p in half]],
             "disentangle": [*base, half[1][1], half[1][2]]}
        for name, window, mode in (("all_mean", speech, "mean"), ("all_recent", speech, "recent"),
                                   ("all_last", speech, "last"),
                                   ("all_trim_two", speech[:-2], "neutral")):
            x[name] = [*base, *profile(window, 0, mode), *profile(window, 1, mode)]
        for j, feature in enumerate(("question", "agree", "negative", "condition", "food",
                                      "water", "wood", "quantity", "need", "trade")):
            x["omit_"+feature] = [*base, *np.delete(h, [j, j+10])]
        out.append(x)
    return {k: np.array([v[k] for v in out]) for k in out[0]}


def diagnostics(split, draws=199):
    """Hold validation and test fixed. Nested subsets draw entire training items only."""
    if type(draws) is not int or draws < 2:
        raise ValueError("at least two samples required")
    tr, val, te = map(design, split)
    a, b, c = map(variants, split)
    beta = {k: ridge_fit(x, tr[1][:, None])[:, 0] for k, x in a.items()}
    ablations = {}
    for name, x, y in (("validation", b, val[1]), ("test", c, te[1])):
        ablations[name] = {k: float(np.logaddexp(0, (1-2*y)*(x[k]@w)).mean())
                           for k, w in beta.items()}
    group = tr[2]
    n = int(group.max())+1
    seeds = np.random.default_rng(338021)
    settings = [m for m in (128, 200, 340, 512) if m < n]
    subsets = {m: [] for m in settings}
    for _ in range(draws):
        order = seeds.permutation(n)
        for size in settings:
            use = np.isin(group, order[:size])
            pars = {k: ridge_fit(tr[0][k][use], tr[1][use, None])[:, 0] for k in ("neutral", "all")}
            scores = [int(use.sum())]
            for test in (val, te):
                risk = {k: np.logaddexp(0, (1-2*test[1])*(test[0][k]@w)).mean()
                        for k, w in pars.items()}
                scores.append(risk["all"]-risk["neutral"])
            subsets[size].append(scores)
    table = {}
    for m, x in subsets.items():
        z = np.array(x)
        table[str(m)] = dict(draws=draws, dialogues=float(z[:, 0].mean()),
                             gain=z[:, 1:].mean(axis=0).tolist(),
                             positive=(z[:, 1:] > 0).sum(axis=0).tolist(),
                             span=np.quantile(z[:, 1:], [.025, .975], axis=0).T.tolist())
    return dict(ablation=ablations, subsampling=table)


def study(parts, draws=0, checks=False):
    if type(draws) is not int or draws < 0 or draws == 1:
        raise ValueError("bootstrap count must be zero or an integer above one")
    result = {}
    for name, clean in (("primary", False), ("bounded", True)):
        split, counts = isolate(parts, clean)
        train, *tests = map(design, split)
        result[name] = {"counts": counts, **dict(zip(SPLITS[1:], estimate(train, tests)))}
        if checks and not clean:
            result["diagnostics"] = diagnostics(split)
        if draws and not clean:
            for target, bounds in zip(SPLITS[1:], resample(train, tests, draws)):
                result[name][target].update(intervals=bounds, rounds=draws)
    return result


def language(rows, mode="neutral"):
    """Both domains use (proposer, responder) role order. Quantities are never transferred."""
    result = []
    for row in rows:
        h = [profile(row[-1], role, "neutral" if mode == "polarity" else mode)
             for role in (0, 1)]
        if mode == "polarity":
            result.append([v[1]-v[2] for v in h])
        else:
            result.append(np.concatenate(h))
    return np.asarray(result)


def domains(casino, split, mode):
    market = [*split[0], *split[2]]
    ca = np.array([[1., sum(r[4])-4.5] for r in casino])
    ma = np.array([[1., role, (min(rel, 2.)-1)*(2*role-1)] for _, role, rel, _, _ in market])
    cy = np.array([r[2] for r in casino], float)
    my = np.array([r[3] == "accept" for r in market], float)
    speakers = np.asarray([r[:2] for r in casino])
    _, speaker = np.unique(speakers.ravel(), return_inverse=True)
    _, item = np.unique([r[0] for r in market], return_inverse=True)
    fit = np.arange(len(market)) < len(split[0])
    if np.intersect1d(item[fit], item[~fit]).size:
        raise ValueError("listing in both market splits")
    ca_data = ca, language(casino, mode), cy, list(folds(speakers))
    ma_data = ma, language(market, mode), my, [(fit, ~fit)]
    return ca_data, ma_data, speaker.reshape(speakers.shape), item


def bridge(source, target, source_weight, target_weight, groups=None):
    """Freeze the learned language vector. Re-estimate target offer terms on training rows only."""
    sx, sh, sy, cuts = source
    x, h, y, split = target
    source_train = np.logical_or.reduce([i for i, _ in cuts])
    fit = ridge_fit(np.column_stack((sx, sh))[source_train], sy[source_train, None],
                    weight=source_weight[source_train])
    beta = fit[sx.shape[1]:, 0]
    offset = np.column_stack((np.zeros(len(x)), h@beta, np.roll(h, h.shape[1]//2, axis=1)@beta))
    output = np.full((len(y), 4), np.nan)
    wide = np.column_stack((x, h))
    for tr, te in split:
        if np.isfinite(output[te]).any() or np.any(tr & te):
            raise ValueError("test reuse")
        coeff = ridge_fit(x[tr], np.repeat(y[tr, None], 3, axis=1),
                         weight=target_weight[tr], offset=offset[tr])
        output[te, :3] = x[te]@coeff+offset[te]
        local = ridge_fit(wide[tr], y[tr, None], weight=target_weight[tr])
        output[te, 3] = (wide[te]@local).ravel()
    test = np.logical_or.reduce([j for _, j in split])
    v = output[test]
    label = y[test, None]
    if not np.isfinite(v).all():
        raise RuntimeError("missing target prediction")
    losses = np.logaddexp(0, v*(1-2*label))

    def metrics(values):
        return np.average(values, weights=target_weight[test], axis=0)

    m = metrics(losses)
    summary = dict(n=int(test.sum()), losses=m.tolist(),
                   brier=metrics((expit(v)-label)**2).tolist(),
                   gains=(m[[0, 2, 3]]-m[1]).tolist())
    if groups is not None:
        summary["strata"] = {}
        for name, keep in groups.items():
            mask = keep[test]
            if mask.any():
                loss = np.average(losses[mask], weights=target_weight[test][mask], axis=0)
                summary["strata"][name] = dict(n=int(mask.sum()), accepted=int(label[mask].sum()),
                                               losses=loss.tolist())
    return summary


def speaker_order(rows):
    """Only messages strictly before the offer. A missing history gets its own indicator."""
    summaries = []
    for row in rows:
        speech = row[-1]
        a = sum(turn[0] == 0 for turn in speech)
        b = len(speech)-a
        last = speech[-1][0] if speech else -1
        summaries.append([last, a, b])
    return np.asarray(summaries)


def align(data, order, how):
    """Keep the same target controls. Change only the indexing of the two profiles."""
    x, h, y, cuts = data
    last, a, b = order.T
    if how == "recency":
        h = np.where((last == 1)[:, None], np.roll(h, h.shape[1]//2, axis=1), h)
    elif how == "symmetric":
        # Equal role coefficients, with the same L2 penalty in the symmetric subspace.
        h = (h+np.roll(h, h.shape[1]//2, axis=1))/2
    elif how != "role":
        raise ValueError("unknown role mapping")
    controls = np.column_stack((x, last == 1, last == -1, np.log1p(a), np.log1p(b)))
    return controls, h, y, cuts


def mappings(ca, ma, casino, market):
    a, b = speaker_order(casino), speaker_order(market)
    return {name: (align(ca, a, name), align(ma, b, name))
            for name in ("role", "recency", "symmetric")}


def order_gain(mapped, cw, mw, reverse=False):
    """Same importance draws and same train/test controls for every alignment."""
    losses = {}
    for key, (ca, ma) in mapped.items():
        score = bridge(ma, ca, mw, cw) if reverse else bridge(ca, ma, cw, mw)
        losses[key] = score["losses"]
    b = losses["recency"]
    baselines = [b[0], losses["role"][1], losses["role"][2], losses["symmetric"][1]]
    return np.asarray(baselines)-b[1]


def role_check(ca, ma, casino, market, reverse=False):
    if reverse:
        ca, ma = ma, ca
        casino, market = market, casino
    sw, tw = np.ones(len(casino)), np.ones(len(market))
    last, p, r = speaker_order(market).T
    groups = dict(proposer=last == 0, responder=last == 1, silent=last == -1,
                  both=(p > 0) & (r > 0), one=(p > 0) ^ (r > 0))
    raw = bridge(ca, ma, sw, tw, groups)
    audit = dict(strata=raw["strata"], unadjusted=raw["losses"])
    for key, (s, t) in mappings(ca, ma, casino, market).items():
        aligned = bridge(s, t, sw, tw, groups)
        audit[key] = aligned["losses"]
        if key == "recency":
            audit["by_last"] = aligned["strata"]
    return audit


def perturb(values):
    v = np.asarray(values)
    return dict(draws=len(v), positive=(v > 0).sum(axis=0).tolist(),
                span=np.quantile(v, [.025, .975], axis=0).T.tolist())


def transfer(casino, split, draws=0):
    """Keep CaSiNo people apart. Keep market train, validation and test listings apart."""
    if type(draws) is not int or draws < 0 or draws == 1:
        raise ValueError("reweight count must be zero or an integer above one")
    results = {"models": ["offer", "transfer", "roles_swapped", "local"],
               "gains": ["over_offer", "over_swapped", "over_local"],
               "order_gains": ["over_controls", "over_roles", "over_swapped", "over_average"]}
    ca, ma, who, item = domains(casino, split, "neutral")
    for mode in ("polarity", "last", "neutral"):
        s, t = (ca, ma) if mode == "neutral" else domains(casino, split, mode)[:2]
        cw, mw = np.ones(len(who)), np.ones(len(item))
        results[mode] = {"to_market": bridge(s, t, cw, mw), "to_casino": bridge(t, s, mw, cw)}

    market = [*split[0], *split[2]]
    roles = dict(to_market=role_check(ca, ma, casino, market),
                 to_casino=role_check(ca, ma, casino, market, True))
    results["roles"] = roles
    if split[1]:
        val = domains(casino, (split[0], [], split[1]), "neutral")[1]
        results["validation"] = role_check(ca, val, casino, [*split[0], *split[1]])
    if draws:
        mapped = mappings(ca, ma, casino, market)
        rng = np.random.default_rng(641804)
        gains, checks = [], []
        for _ in range(draws):
            cw = rng.exponential(size=int(who.max())+1)[who].prod(axis=1)
            mw = rng.exponential(size=int(item.max())+1)[item]
            gains.append([bridge(ca, ma, cw, mw)["gains"], bridge(ma, ca, mw, cw)["gains"]])
            checks.append([order_gain(mapped, cw, mw, r) for r in (False, True)])
        for j, name in enumerate(("to_market", "to_casino")):
            results["neutral"][name].update(perturb(np.asarray(gains)[:, j]))
            roles[name]["order_check"] = perturb(np.asarray(checks)[:, j])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--bootstrap", type=int, default=0)
    parser.add_argument("--checks", action="store_true", help="run exploratory controls")
    parser.add_argument("--transfer", type=Path, help="also read ConvoKit casino-corpus.zip")
    parser.add_argument("--reweight", type=int, help="person and item perturbations for transfer")
    args = parser.parse_args()
    if args.transfer and (args.checks or args.bootstrap):
        parser.error("use --reweight with transfer and run other checks separately")
    if not args.transfer and args.reweight is not None:
        parser.error("--reweight requires --transfer")
    try:
        inputs = release((args.train, args.validation, args.test))
        if args.transfer:
            casino = read_release(args.transfer.read_bytes())
            result = transfer(casino, isolate(inputs)[0], args.reweight or 0)
        else:
            result = study(inputs, args.bootstrap, args.checks)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
