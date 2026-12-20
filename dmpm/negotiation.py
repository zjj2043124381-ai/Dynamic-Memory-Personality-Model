"""Does the order of pre-offer speech help predict acceptance in CaSiNo?"""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import re
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, BadZipFile

import numpy as np


DIGEST = "71448281f192ffcecfa05877e0aecb0b2f7c68db763b8cf8dc5f9d1010ece387"
ISSUES = ("food", "water", "firewood")
TAGS = (
    "yes yeah yep ok okay deal great good fine agree agreed perfect works fair sounds sure acceptable definitely",
    "no not never cannot cant don doesn won wouldn unfair disagree sorry",
    "would could if perhaps maybe unless how what instead but",
    "food foods meal meals eat eating", "water drink drinks thirsty drinking", "wood firewood fire logs fuel",
    "all one two three none both", "need needs want prefer priority important require must",
    "give take trade split willing offer share swap keep exchange",
)
GROUPS = tuple(set(s.split()) for s in TAGS)
SEED = 20261220


def encode(text):
    """Message length and ten binary lexical flags. No vocabulary is fit to the test data."""
    words = re.findall("[a-z0-9]+", text.lower())
    terms = set(words)
    flags = ["?" in text] + [not terms.isdisjoint(group) for group in GROUPS]
    flags[7] |= any(w.isdecimal() for w in terms)
    return len(words), sum(1 << j for j, present in enumerate(flags) if present)


def _event(msg):
    return re.sub(r"[-_\s]+", "-", msg["text"].strip().lower())


def example(messages, info, speakers):
    """Build the first decision only. Lock roles before inspecting the response."""
    j = next((i for i, m in enumerate(messages) if _event(m) == "submit-deal"), None)
    if j is None:
        return None
    offer = messages[j]
    proposer = offer["speaker"]
    parties = {m["speaker"]: m["meta"]["speaker_internal_id"] for m in messages[:j+1]}
    if len(parties) != 2 or j+1 >= len(messages):
        raise ValueError("need two speakers and a response")
    responder, = set(parties) - {proposer}

    def quantities(field):
        amounts = {k.lower(): int(v) for k, v in offer["meta"][field].items()}
        return [amounts[k] for k in ISSUES]

    def values(speaker):
        priorities = info[parties[speaker]]["value2issue"]
        value = {v.lower(): {"high": 5, "medium": 4, "low": 3}[k.lower()] for k, v in priorities.items()}
        return [value[k] for k in ISSUES]

    own, other = quantities("issue2youget"), quantities("issue2theyget")
    if any(x+y != 3 or min(x, y) < 0 for x, y in zip(own, other)):
        raise ValueError("nonconserving offer")
    history = [(int(m["speaker"] == responder), *encode(m["text"])) for m in messages[:j]]
    response = messages[j+1]
    if response["speaker"] != responder or str(response["reply-to"]) != str(offer["id"]):
        raise ValueError("response is not linked to the proposal")
    if _event(response) not in ("accept-deal", "reject-deal", "walk-away"):
        raise ValueError("unrecognized response")
    y = int(_event(response) == "accept-deal")
    return speakers[proposer], speakers[responder], y, own, other, values(proposer), values(responder), history


def read_release(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("expected the ConvoKit casino-corpus.zip release")
    with ZipFile(io.BytesIO(raw)) as z:
        paths = {PurePosixPath(n).name: n for n in z.namelist() if not n.startswith("__")}
        conv = json.loads(z.read(paths["conversations.json"]))
        messages, speakers = defaultdict(list), {}
        for line in z.read(paths["utterances.jsonl"]).splitlines():
            item = json.loads(line)
            speakers.setdefault(item["speaker"], len(speakers))
            messages[str(item["conversation_id"])].append(item)
    examples = []
    for key, logs in messages.items():
        row = example(logs, conv[key]["meta"]["participant_info"], speakers)
        if row is not None:
            examples.append(row)
    if (len(speakers), len(messages), len(examples)) != (846, 1030, 1016):
        raise ValueError("unexpected release dimensions")
    return examples


def folds(people, seed=SEED):
    """Group both endpoints. Each unordered pair of groups is evaluated once."""
    def assign(i):
        return int.from_bytes(hashlib.sha256(f"{seed}/{i}".encode()).digest()[:8], "big") % 5
    group = {u: assign(u) for u in np.unique(people)}
    keys = np.sort([[group[a], group[b]] for a, b in people], axis=1)
    for held in np.unique(keys, axis=0):
        test = np.all(keys == held, axis=1)
        train = ~np.isin(keys, held).any(axis=1)
        if not train.any() or np.intersect1d(people[train], people[test]).size:
            raise ValueError("empty training set or speaker overlap")
        yield train, test


def aggregate(history, role, view):
    """Per-speaker means. Decay ages count only that speaker's later messages."""
    utterances = [flags for who, length, flags in history if who == role]
    if not utterances:
        return np.zeros(10)
    x = (np.asarray(utterances)[:, None] >> np.arange(10)) & 1
    if view == "last":
        return x[-1]
    if view == "mean":
        return x.mean(axis=0)
    if view not in ("recent", "reverse"):
        raise ValueError("unknown ordering")
    decay = np.exp2(-np.arange(len(x))/2)
    return np.average(x, axis=0, weights=decay[::-1] if view == "recent" else decay)


def matrix(rows, trim=0):
    """Visible offer and message controls. Priority-derived points only in oracle arms."""
    features = defaultdict(list)
    for _, _, _, own, other, pval, rval, speech in rows:
        hist = speech[:-trim] if trim else speech
        base = [*other, abs(2*sum(other)-9), min(other), max(other)]
        for role in (0, 1):
            lengths = [size for who, size, flags in hist if who == role]
            base.extend((math.log1p(len(lengths)), math.log1p(sum(lengths))))
        base.append(hist[-1][0] if hist else 0)
        oracle = [np.dot(own, pval), np.dot(other, rval)]
        features["controls"].append(base)
        features["priority"].append([*base, *oracle])
        for mode in ("mean", "recent", "reverse", "last"):
            proposer, responder = [aggregate(hist, j, mode) for j in (0, 1)]
            row = [*base, *proposer, *responder]
            features[mode].append(row)
            if mode in ("mean", "recent"):
                features["priority_"+mode].append([*row, *oracle])
            if mode == "recent":
                features["proposer"].append([*base, *proposer])
                features["responder"].append([*base, *responder])
        # Keep the most recent turn per speaker fixed. Compare only older turns.
        for mode in ("mean", "recent"):
            full = features[mode][-1]
            flags = full[len(base):]
            features["masked_"+mode].append([*base, *(v for j, v in enumerate(flags)
                                                      if j % 10 not in (1, 2))])
            older = []
            for role in (0, 1):
                past = [msg for msg in hist if msg[0] == role]
                older.extend(aggregate(past[:-1], role, mode))
            features["last_and_older_"+mode].append([*features["last"][-1], *older])
    return {k: np.asarray(v, dtype=float) for k, v in features.items()}


def predict(x, y, train, test, penalty, weights=None):
    """Standardize only on the training rows. Leave the intercept unpenalized."""
    weight = np.ones(int(train.sum())) if weights is None else weights[train].astype(float)
    if not np.isfinite(weight).all() or (weight <= 0).any():
        raise ValueError("expected positive weights")
    weight = weight / weight.mean()
    center = np.average(x[train], axis=0, weights=weight)
    scale = np.sqrt(np.average((x[train]-center)**2, axis=0, weights=weight))
    design = np.column_stack((np.ones(len(x)), (x-center)/np.where(scale > 1e-12, scale, 1.)))
    data, target = design[train], y[train]
    if target.max() == target.min() or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("need a positive penalty and both outcomes")
    w = np.zeros(data.shape[1])
    rate = np.average(target, weights=weight)
    w[0] = math.log(rate/(1-rate))
    ridge = np.diag([0.] + [penalty]*(len(w)-1))

    def objective(b):
        return weight @ np.logaddexp(0, (1-2*target)*(data@b)) + b@ridge@b/2

    for _ in range(60):
        p = .5 + .5*np.tanh((data@w)/2)
        grad = data.T@(weight*(p-target)) + ridge@w
        if np.max(np.abs(grad)) < 1e-8:
            return design[test] @ w
        hess = data.T@((weight*p*(1-p))[:, None]*data) + ridge
        step = np.linalg.solve(hess, grad)
        loss = objective(w)
        for j in range(30):
            trial = w - step * .5**j
            if objective(trial) <= loss - .0001*(.5**j)*(grad@step) + 1e-11:
                w = trial
                break
        else:
            raise RuntimeError("line search failed")
    raise RuntimeError("fit did not converge")


def crossfit(x, y, people, seed=SEED, penalty=20):
    out = np.full(len(y), np.nan)
    for train, test in folds(people, seed):
        if np.isfinite(out[test]).any():
            raise RuntimeError("repeated test row")
        out[test] = predict(x, y, train, test, penalty)
    if not np.isfinite(out).all():
        raise RuntimeError("missing forecast")
    return out


def contrast(d, people):
    """Conditional dyadic sandwich for a mean, correcting for repeated pairs."""
    by_person, by_pair = Counter(), Counter()
    for (a, b), x in zip(people, d-d.mean()):
        by_person[a] += x
        by_person[b] += x
        by_pair[tuple(sorted((a, b)))] += x
    variance = (sum(x*x for x in by_person.values()) -
                sum(x*x for x in by_pair.values())) / len(d)**2
    width = 1.96*math.sqrt(max(0, variance))
    return {"mean": float(d.mean()), "variance": float(variance),
            "ci95": [float(d.mean()-width), float(d.mean()+width)] if variance >= 0 else None}


def study(rows):
    y = np.asarray([r[2] for r in rows], dtype=float)
    people = np.asarray([[r[0], r[1]] for r in rows])
    x = matrix(rows)
    sizes = [[int(train.sum()), int(test.sum())] for train, test in folds(people)]
    loss, metrics = {}, {}
    for name, values in {"constant": x["controls"][:, :0], **x}.items():
        z = crossfit(values, y, people)
        v = np.logaddexp(0, (1-2*y)*z)
        loss[name] = v
        metrics[name] = {"log_loss": float(v.mean()), "brier": float(((.5+.5*np.tanh(z/2)-y)**2).mean()),
                         "accepted": float(v[y==1].mean()), "other": float(v[y==0].mean())}

    pairs = [("mean", "recent"), ("controls", "mean"), ("controls", "recent"),
             ("reverse", "recent"), ("last", "recent"), ("priority_mean", "priority_recent"),
             ("proposer", "recent"), ("responder", "recent"),
             ("masked_mean", "masked_recent"), ("last_and_older_mean", "last_and_older_recent"),
             ("last", "last_and_older_recent")]
    diffs = {a+"-"+b: contrast(loss[a]-loss[b], people) for a, b in pairs}

    def gap(design, seed=SEED, penalty=20):
        def score(name):
            z = crossfit(design[name], y, people, seed, penalty)
            return np.logaddexp(0, (1-2*y)*z)
        return contrast(score("mean")-score("recent"), people)

    return {"dialogs": len(rows), "accepted": int(y.sum()), "people": int(np.unique(people).size),
            "pairs": len({tuple(sorted(pair)) for pair in people}),
            "fold_sizes": sizes, "seed": SEED, "metrics": metrics, "contrasts": diffs,
            "other_splits": [gap(x, SEED+i)["mean"] for i in range(1, 10)],
            "other_penalties": {str(p): gap(x, penalty=p) for p in (5, 100)},
            "trim_messages": {str(t): gap(matrix(rows, t)) for t in (1, 2, 4)}}


def reweight_people(rows, draws):
    """Exploratory stress test, not a calibrated confidence interval.

    Use one positive multiplier per individual even when people change roles.
    Refit both models after weighting each dyad by the product for its endpoints.
    """
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
        raise ValueError("need at least two reweightings")
    y = np.asarray([v[2] for v in rows], dtype=float)
    people = np.asarray([v[:2] for v in rows])
    _, index = np.unique(people.ravel(), return_inverse=True)
    index = index.reshape(people.shape)
    splits = list(folds(people))
    design = matrix(rows)
    rng = np.random.default_rng(520407)
    estimates = []
    for _ in range(draws):
        weight = rng.exponential(size=index.max()+1)[index].prod(axis=1)
        total = 0.
        for train, test in splits:
            for model, sign in (("mean", 1), ("recent", -1)):
                z = predict(design[model], y, train, test, 20, weight)
                total += sign * (weight[test] @ np.logaddexp(0., (1-2*y[test])*z))
        estimates.append(total / weight.sum())
    return {"draws": draws, "seed": 520407, "positive": int((np.array(estimates) > 0).sum()),
            "quantiles": np.quantile(estimates, [.025, .5, .975]).tolist()}


def _subjects(rows):
    # First file entry for each ordered pair. File order does not imply real time.
    partner = defaultdict(dict)
    for i, (a, b, *_) in enumerate(rows):
        partner[b].setdefault(a, i)
    return [(frozenset([b, *by]), np.asarray(list(by.values())))
            for b, by in partner.items() if len(by) >= 2]


def _marginal(z, nodes, prior):
    """Calibrate the intercept of each case BEFORE observing any past outcome."""
    target = .5 + .5*np.tanh(z/2)
    low = z - nodes.max()
    high = z - nodes.min()
    for _ in range(50):
        mid = (low + high) / 2
        table = .5 + .5*np.tanh((mid[:, None] + nodes) / 2)
        move = (table @ prior) < target
        low, high = np.where(move, mid, low), np.where(move, high, mid)
    return target, table


def _posteriors(prob, prior, y):
    """Posterior i only uses the outcomes of the other, distinct partners."""
    likelihood = np.where(y[:, None] == 1, prob, 1-prob)
    result = []
    for i in range(len(y)):
        q = prior * np.delete(likelihood, i, axis=0).prod(axis=0)
        result.append(q/q.sum())
    return np.asarray(result)


def _loss(p, y):
    return -np.log(np.where(y == 1, p, 1-p))


def _profile_fit(x, y, people, group):
    excluded = set().union(*(s[0] for s in group))
    train = ~np.isin(people, list(excluded)).any(axis=1)
    ids = np.concatenate([s[1] for s in group])
    if train[ids].any():
        raise ValueError("overlapping training rows")
    return predict(x, y, train, ids, 20), int(train.sum())


def _one_record(table, prior, y):
    """Expected loss with exactly one different partner as evidence."""
    mass = prior * np.where(y[:, None] == 1, table, 1-table)
    scores = _loss(table @ (mass/mass.sum(axis=1, keepdims=True)).T, y[:, None])
    return scores[~np.eye(len(y), dtype=bool)].mean()


def _by_profile(subjects, y, d):
    k = np.asarray([len(idx) for _, idx in subjects])
    failures = np.asarray([int((y[idx] == 0).sum()) for _, idx in subjects])
    subsets = (("two", k == 2), ("three", k == 3), ("four_plus", k >= 4),
               ("all_accept", failures == 0), ("one_other", failures == 1),
               ("more_other", failures >= 2))
    result = {}
    for name, mask in subsets:
        if mask.any():
            result[name] = {"people": int(mask.sum()), "gain": float(d[mask].mean()),
                            "better": int((d[mask] > 1e-12).sum()),
                            "contribution": float(d[mask].sum()/len(d))}
    return result


def _personal(x, y, people, subjects, scale, order, details=False):
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    nodes = nodes * math.sqrt(2) * scale
    prior = weights/weights.sum()
    base, own, shifts, sizes, briers = [], [], [], [], []
    singles = []
    for subject in subjects:
        z, size = _profile_fit(x, y, people, [subject])
        target, table = _marginal(z, nodes, prior)
        shifts.append(float(np.max(abs(target-table@prior))))
        responses = y[subject[1]]
        post = _posteriors(table, prior, responses)
        p = (table*post).sum(axis=1)
        base.append(_loss(target, responses).mean())
        own.append(_loss(p, responses).mean())
        briers.append(np.mean((target-responses)**2 - (p-responses)**2))
        sizes.append(size)
        if details:
            singles.append(_one_record(table, prior, responses))
    d = np.asarray(base)-own
    result = {"scale": scale, "nodes": order, "base": float(np.mean(base)), "updated": float(np.mean(own)),
            "gain": float(d.mean()), "brier_gain": float(np.mean(briers)),
            "better": int((d > 1e-12).sum()), "worse": int((d < -1e-12).sum()),
            "median": float(np.median(d)), "training_range": [min(sizes), max(sizes)],
            "prior_error": max(shifts), "per_person": d}
    if details:
        result["one_record_gain"] = float(np.mean(base)-np.mean(singles))
        result["subsets"] = _by_profile(subjects, y, d)
    return result


def _swap(x, y, people, subjects):
    """Symmetric, same-size donor pairs. Exclude the entire union before fitting."""
    nodes, prior = np.polynomial.hermite.hermgauss(31)
    nodes, prior = nodes*math.sqrt(2), prior/prior.sum()
    matched = defaultdict(list)
    for i, group in enumerate(subjects):
        n = len(group[1])
        for j in range(i):
            other = subjects[j]
            if n != len(other[1]) or group[0] & other[0]:
                continue
            z, _ = _profile_fit(x, y, people, [group, other])
            _, table = _marginal(z, nodes, prior)
            tab = table.reshape(2, n, -1)
            obs = np.asarray([y[group[1]], y[other[1]]])
            post = [_posteriors(prob, prior, v) for prob, v in zip(tab, obs)]
            for a, who in enumerate((i, j)):
                own = _loss((tab[a]*post[a]).sum(axis=1), obs[a])
                swapped = _loss(tab[a]@post[1-a].T, obs[a, :, None])
                matched[who].append(swapped.mean()-own.mean())
    if not matched:
        return {"people": 0}
    gaps = [np.mean(v) for v in matched.values()]
    return {"people": len(matched), "pairs": sum(map(len, matched.values()))//2,
            "mean_penalty": float(np.mean(gaps)), "positive": int((np.array(gaps) > 0).sum())}


def _deletions(rows, x, y, people, ids):
    """Delete an individual in both roles before building profiles and refitting."""
    for person in ids:
        keep = (people != person).all(axis=1)
        subset = [r for r, use in zip(rows, keep) if use]
        subjects = _subjects(subset)
        if not subjects:
            raise ValueError("deletion leaves no repeat responders")
        result = _personal(x[keep], y[keep], people[keep], subjects, 1., 31)
        yield len(subjects), result["gain"]


def _sensitivity(deletions):
    sizes, gains = zip(*deletions)
    g = np.asarray(gains)
    return {"deletions": len(g), "people_range": [min(sizes), max(sizes)],
            "gain_range": [float(g.min()), float(g.max())],
            "positive": int((g > 0).sum()),
            "jackknife_scale": float(math.sqrt((len(g)-1)*g.var()))}


def partner_check(rows, influence=False):
    """Retrospective, cross-partner consistency. Not a time-ordered validation."""
    subjects = _subjects(rows)
    if not subjects:
        raise ValueError("need repeat responders")
    y = np.array([row[2] for row in rows], dtype=float)
    people = np.array([row[:2] for row in rows])
    x = matrix(rows)["recent"]
    full = _personal(x, y, people, subjects, 1., 31, True)
    if influence:
        full["deletion"] = _sensitivity(_deletions(rows, x, y, people, np.unique(people)))
    d = full.pop("per_person")
    checks = {}
    for key, design, scale, order in (("half", x, .5, 31), ("double", x, 2., 61),
                                      ("trim_one", matrix(rows, 1)["recent"], 1., 31),
                                      ("quadrature", x, 1., 61)):
        result = _personal(design, y, people, subjects, scale, order)
        alt = result.pop("per_person")
        if key == "quadrature":
            result["maximum_difference"] = float(np.max(np.abs(d-alt)))
        checks[key] = result
    return {"people": len(subjects), "responses": sum(len(s[1]) for s in subjects),
            "main": full, "checks": checks, "swap": _swap(x, y, people, subjects)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--reweight", type=int, default=0, help="refit under person weights, e.g. 999")
    parser.add_argument("--partners", action="store_true", help="retrospective cross-partner analysis")
    parser.add_argument("--influence", action="store_true", help="refit after each speaker deletion (slow)")
    args = parser.parse_args()
    if args.influence and not args.partners:
        parser.error("--influence requires --partners")
    if args.reweight == 1 or args.reweight < 0:
        parser.error("use 0 or at least 2 reweightings")
    try:
        with args.zip.open("rb") as file:
            rows = read_release(file.read(875021))
        report = study(rows)
        if args.partners:
            report["partners"] = partner_check(rows, args.influence)
        if args.reweight:
            report["stress"] = reweight_people(rows, args.reweight)
    except (OSError, BadZipFile, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
