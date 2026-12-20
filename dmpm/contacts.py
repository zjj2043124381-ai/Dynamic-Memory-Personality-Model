"""Predict the recipient of each message from a role's own contact history."""

import argparse
from collections import defaultdict
import gzip
import hashlib
from itertools import combinations, groupby
import json
import math
from pathlib import Path

import numpy as np


ROLES = ("austria", "england", "france", "germany", "italy", "russia", "turkey")
PERIODS = ("Spring", "Fall", "Winter")
PAIRS = {pair: k for k, pair in enumerate(combinations(range(7), 2))}
FILES = {
    "train": ("621738cd1710fcc1fd6925fead2b2939383158bf", (1, 2, 3, 5, 6, 7, 8, 9, 10), 13132),
    "validation": ("64e2a1ab53dec7c7e6c1f3df7b11169d56e2b4c3", (11,), 1416),
    "test": ("b04b05dec22b898067e055d33a9d503781d4dcb4", (4, 12), 2741),
}
TRAIN, TEST = FILES["train"][1], FILES["test"][1]


def decode(raw):
    """Use only ordering, sender, recipient and public game phase."""
    by_game = defaultdict(list)
    for line in raw.splitlines():
        r = json.loads(line)
        cols = (r["absolute_message_index"], r["speakers"], r["receivers"], r["years"], r["seasons"])
        for i, sender, receiver, year, season in zip(*cols, strict=True):
            if sender == receiver:
                raise ValueError("self-addressed message")
            by_game[int(r["game_id"])].append((int(i), ROLES.index(sender), ROLES.index(receiver),
                                                int(year), PERIODS.index(season)))
    for messages in by_game.values():
        messages.sort()
        for t, event in enumerate(messages):
            if event[0] != t or (t and event[3:] < messages[t-1][3:]):
                raise ValueError("ambiguous message order")
    return dict(by_game)


def git_id(b):
    return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()


def read_release(folder):
    games = {}
    for name, (blob, ids, size) in FILES.items():
        with (folder/(name+".jsonl")).open("rb") as file:
            raw = file.read(3_000_001)
        if len(raw) > 3_000_000:
            raise ValueError("oversized input")
        if git_id(raw) != blob and git_id(raw.replace(b"\r\n", b"\n")) != blob:
            raise ValueError("expected original data/"+name+".jsonl")
        block = decode(raw)
        if set(block) != set(ids) or sum(map(len, block.values())) != size:
            raise ValueError("unexpected split")
        games.update(block)
    return games


class History:
    """Only messages involving this role can advance its clock."""

    def __init__(self, half_life):
        if not math.isfinite(half_life) or half_life <= 0:
            raise ValueError("expected a finite positive half-life")
        self.q = 2**(-1/half_life)
        self.step = 0
        self.last = [None, None]
        self.contacts = {}

    def observe(self, direction, partner, phase):
        key = direction, partner
        if key in self.contacts:
            n, t, _, older = self.contacts[key]
            older = (1+older)*self.q**(self.step-t)
        else:
            n, older = 0, 0.
        self.contacts[key] = n+1, self.step, phase, older
        self.last[direction] = partner
        self.step += 1

    def features(self, direction, partner, phase):
        key = direction, partner
        if key not in self.contacts:
            return [0.]*7
        n, last, previous, older = self.contacts[key]
        age = self.step-1-last
        q = self.q
        # Place all older events immediately before the last contact. This
        # upper bound uses only the count and age already in the baseline.
        packed = n-1 if q == 1 else q**(age+1)*(1-q**(n-1))/(1-q)
        actual = q**age*older
        return [1., math.log1p(n), float(self.last[direction] == partner),
                math.log1p(age), float(previous == phase), math.log1p(packed), math.log1p(actual)]


def contact_columns(actor, partner, phase):
    outgoing, incoming = (actor.features(d, partner, phase) for d in (0, 1))
    return outgoing[:5]+incoming[:5]+outgoing[5:]+incoming[5:]


def encode(messages, half_life=8):
    players = [History(half_life) for _ in ROLES]
    options = [[b for b in range(7) if b != a] for a in range(7)]
    x = np.zeros((len(messages), 6, len(PAIRS)+14))
    target, late, previous = [], [], []
    for t, (_, a, b, year, season) in enumerate(messages):
        phase = year, season
        actor = players[a]
        # Construct the same six rows regardless of who will be contacted.
        for j, k in enumerate(options[a]):
            x[t, j, PAIRS[tuple(sorted((a, k)))]] = 1.
            x[t, j, -14:] = contact_columns(actor, k, phase)
        target.append(options[a].index(b))
        late.append(year >= 1904)
        previous.append(-1 if actor.last[0] is None else options[a].index(actor.last[0]))
        actor.observe(0, b, phase)
        players[b].observe(1, a, phase)
    return x, np.asarray(target), np.asarray(late), np.asarray(previous)


def view(x, model):
    base = x.shape[-1]-4
    extra = {"base": [], "packed": [0, 2], "actual": [1, 3], "both": [0, 1, 2, 3]}
    if model == "both":
        return x
    return x[:, :, [*range(base), *(base+j for j in extra[model])]]


def log_prob(scores):
    z = scores-scores.max(axis=1, keepdims=True)
    return z-np.log(np.exp(z).sum(axis=1, keepdims=True))


def fit(x, y, penalty=20.):
    """Conditional logistic model. Center within choices, then scale on train only."""
    if not len(y) or x.ndim != 3 or y.shape != (len(x),) or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("invalid training sample or penalty")
    x = x-x.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(x*x, axis=(0, 1)))
    scale = np.where(scale > 1e-12, scale, 1.)
    x /= scale
    n, k, d = x.shape
    flat = x.reshape(n*k, d)
    index = np.arange(n)
    chosen = x[index, y].sum(axis=0)
    w = np.zeros(d)
    ridge = np.eye(d)*penalty

    def objective(v):
        ll = log_prob((flat@v).reshape(n, k))
        return v@v*penalty/2 - ll[index, y].sum()

    for _ in range(60):
        p = np.exp(log_prob((flat@w).reshape(n, k)))
        mean = np.einsum("nk,nkd->nd", p, x)
        grad = mean.sum(axis=0)-chosen+penalty*w
        if np.max(abs(grad)) < 1e-7:
            return w/scale
        hess = flat.T@(flat*p.reshape(-1, 1))-mean.T@mean+ridge
        direction = np.linalg.solve(hess, grad)
        old = objective(w)
        for j in range(30):
            step = .5**j
            proposal = w-step*direction
            if objective(proposal) <= old-.0001*step*(grad@direction)+1e-10:
                w = proposal
                break
        else:
            raise RuntimeError("line search failed")
    raise RuntimeError("conditional fit did not converge")


def compare(data, train, test, models=("packed", "both"), penalty=20.):
    """Fit once before exposing any held game. No standardization on test messages."""
    if set(train) & set(test) or len(set(train)) != len(train) or len(set(test)) != len(test):
        raise ValueError("duplicate or overlapping games")
    x, y = [np.concatenate([data[g][i] for g in train]) for i in (0, 1)]
    result = {}
    for name in models:
        weights = fit(view(x, name), y, penalty)
        for g in test:
            inputs, targets = data[g][:2]
            result.setdefault(g, {})[name] = log_prob(view(inputs, name)@weights)
    return result


def split_loss(scores, target, previous):
    """Separate first, stay/switch and conditional destination log loss by row."""
    if not np.isfinite(scores).all():
        raise ValueError("log probabilities must be finite")
    index = np.arange(len(target))
    first = previous < 0
    change = ~first & (previous != target)
    other = scores.copy()
    other[index[~first], previous[~first]] = -np.inf
    full = -scores[index, target]
    gate = np.where(change, -np.logaddexp.reduce(other, axis=1), full)
    gate[first] = 0.
    return np.column_stack((np.where(first, full, 0.), gate, np.where(change, full-gate, 0.)))


def decomposition(logs, y, previous, late):
    """Gains add exactly, without choosing the model using the realized outcome."""
    by_model = [split_loss(logs[k], y, previous) for k in ("packed", "both")]
    diff = by_model[0]-by_model[1]
    names = ("initial", "change_decision", "destination")
    return {n: float(v) for n, v in zip(names, diff[late].mean(axis=0))}


def summarize(logs, data):
    """Per-game results. Fractional credit when the largest probabilities tie."""
    _, y, late, previous = data
    repeats = np.where(previous < 0, -1, (previous == y).astype(int))
    index = np.arange(len(y))
    losses = {model: -p[index, y] for model, p in logs.items()}
    gain = losses["packed"]-losses["both"]

    def cell(mask):
        result = {"n": int(mask.sum())}
        if not mask.any():
            return result
        result["gain"] = float(gain[mask].mean())
        result["losses"] = {k: float(loss[mask].mean()) for k, loss in losses.items()}
        return result

    result = {k: cell(mask) for k, mask in (
        ("all", np.ones_like(late)), ("late", late),
        ("repeat", late & (repeats == 1)), ("switch", late & (repeats == 0)),
        ("first", late & (repeats == -1)))}
    if late.any():
        result["parts"] = decomposition(logs, y, previous, late)
        for model, scores in logs.items():
            p = np.exp(scores)
            top = scores == scores.max(axis=1, keepdims=True)
            ok = top[index, y] / top.sum(axis=1)
            brier = 1 - 2*p[index, y] + (p*p).sum(axis=1)
            result["late"].setdefault("top", {})[model] = float(ok[late].mean())
            result["late"].setdefault("brier", {})[model] = float(brier[late].mean())
    return result


def study(games):
    data = {g: encode(m) for g, m in games.items()}
    logs = compare(data, TRAIN, (11, *TEST), ("base", "packed", "actual", "both"))
    table = {g: summarize(v, data[g]) for g, v in logs.items()}
    main = float(np.mean([table[g]["late"]["gain"] for g in TEST]))
    sensitivity = {}
    for half_life in (2, 32):
        alt = {g: encode(m, half_life) for g, m in games.items()}
        scores = compare(alt, TRAIN, TEST)
        sensitivity[half_life] = {g: summarize(v, alt[g])["late"]["gain"] for g, v in scores.items()}
    rotation, parts = {}, {}
    for g in sorted(data):
        rest = [h for h in sorted(data) if h != g]
        fitted = compare(data, rest, [g])
        result = summarize(fitted[g], data[g])
        rotation[g] = result["late"]["gain"]
        parts[g] = result["parts"]
    return {"train": list(TRAIN), "test": list(TEST), "validation": 11, "half_life": 8,
            "games": table, "test_mean": main, "other_half_lives": sensitivity,
            "leave_game_out": rotation, "rotated_parts": parts,
            "rotated_mean": float(np.mean(list(rotation.values())))}


def read_college(raw):
    """Use only the three columns of the published temporal edge list."""
    if hashlib.sha256(raw).hexdigest() != "e00ba2415373dee52c00616065bcceaa4750e78de60d1855c76470600f10740f":
        raise ValueError("expected CollegeMsg.txt.gz from SNAP")
    rows = []
    for line in raw.splitlines():
        if not line.strip() or line.lstrip().startswith(b"#"):
            continue
        a, b, t = map(int, line.split())
        rows.append((a, b, t))
    if len(rows) != 59835 or len({p for a, b, t in rows for p in (a, b)}) != 1899:
        raise ValueError("unexpected CollegeMsg dimensions")
    return rows


def college_inputs(events, reverse_ties=False):
    """Score the entire second before recording any messages from it."""
    history = defaultdict(lambda: History(8))
    recent = defaultdict(dict)
    ordered = sorted(events, key=lambda row: row[2])
    if not ordered:
        raise ValueError("empty event stream")
    start = ordered[0][2]//86400
    observations, targets, actors, dates = [], [], [], []
    ties, skips = 0, 0
    for t, batch in groupby(ordered, key=lambda row: row[2]):
        day = t//86400-start
        block = list(batch)
        ties += len(block) if len(block) > 1 else 0
        for a, b, _ in block:
            if a == b:
                skips += 1
                continue
            h = history[a]
            prior = h.last[0]
            if prior is None or len(recent[a]) < 6:
                continue
            candidates = [prior]
            for k in reversed(recent[a]):
                if k != prior:
                    candidates.append(k)
                if len(candidates) == 6:
                    break
            x = np.zeros((7, 21))
            np.fill_diagonal(x, 1.)
            for j, k in enumerate(candidates):
                x[j, 7:] = contact_columns(h, k, day)
            observations.append(x)
            targets.append(candidates.index(b) if b in candidates else 6)
            actors.append(a)
            dates.append(day)
        for a, b, _ in reversed(block) if reverse_ties else block:
            if a == b:
                continue
            for role, contact, direction in ((a, b, 0), (b, a, 1)):
                history[role].observe(direction, contact, day)
                recent[role].pop(contact, None)
                recent[role][contact] = None
    if not observations:
        raise ValueError("no one reached six distinct contacts")
    return (np.asarray(observations), np.asarray(targets), np.asarray(actors),
            np.asarray(dates), {"tied_rows": ties, "self_excluded": skips, "last_day": day})


def _averages(d):
    return {"total": float(d.sum(axis=1).mean()), "change_decision": float(d[:, 1].mean()),
            "destination": float(d[:, 2].mean())}


def _college_fit(inputs):
    x, y, actors, days, meta = inputs
    train = days < 120
    if not train.any() or train.all():
        raise ValueError("need observations both before and after day 120")
    targets = y[~train]
    previous = np.zeros_like(targets)
    test_actors = actors[~train]
    weeks = (days[~train]-120)//7
    losses, details, forecasts = {}, {}, {}
    for name in ("base", "packed", "actual", "both"):
        columns = view(x, name)
        w = fit(columns[train], y[train])
        scores = log_prob(columns[~train]@w)
        loss = split_loss(scores, targets, previous)
        losses[name] = float(loss.sum(axis=1).mean())
        details[name] = loss
        forecasts[name] = scores
    diff = details["packed"]-details["both"]
    people, groups = np.unique(test_actors, return_inverse=True)
    per_person = np.zeros((len(people), 3))
    np.add.at(per_person, groups, diff)
    per_person /= np.bincount(groups)[:, None]
    per_week = [dict(week=int(i), n=int((weeks == i).sum()), **_averages(diff[weeks == i]))
                for i in np.unique(weeks)]
    # Keep the packed probability of continuing the previous tie. Split all
    # remaining probability among the other six classes using the richer model.
    combined = forecasts["packed"].copy()
    combined[:, 1:] = (log_prob(forecasts["both"][:, 1:]) +
                       np.logaddexp.reduce(combined[:, 1:], axis=1)[:, None])
    loss = float(-combined[np.arange(len(targets)), targets].mean())
    if not np.isclose(losses["packed"]-loss, diff[:, 2].mean(), atol=1e-11, rtol=0):
        raise RuntimeError("factorized forecast did not match its decomposition")
    return {**meta, "train": int(train.sum()), "test": len(targets), "test_senders": len(people),
            "other": int((targets == 6).sum()), "stay": int((targets == 0).sum()),
            "loss": losses, "combined": loss, "gains": _averages(diff),
            "per_sender": _averages(per_person), "weeks": per_week}


def college_study(events):
    result = _college_fit(college_inputs(events))
    if result["tied_rows"]:
        result["reverse_ties"] = _college_fit(college_inputs(events, True))["gains"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder with train, validation and test .jsonl files")
    parser.add_argument("--college", action="store_true", help="use CollegeMsg.txt.gz as the source")
    args = parser.parse_args()
    try:
        if args.college:
            with gzip.open(args.source, "rb") as f:
                results = college_study(read_college(f.read(2_000_001)))
        else:
            results = study(read_release(args.source))
    except (OSError, EOFError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
