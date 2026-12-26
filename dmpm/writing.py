"""Can a synthetic author's earlier statements improve new-topic forecasts?

There are no real texts. A statement is a signed preference coded from one
original version. Training and test laws are fixed in advance. The forecast
uses only the offered context, observed old actions and eligible statements.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isfinite, log
from random import Random
import json


@dataclass(frozen=True)
class Trial:
    topic: int
    style: int
    context: int
    statement: int | None
    verify: int | None
    opportunity: str


def _draw(*keys):
    return Random("|".join(map(str, keys))).random()


def trial(seed, person, period, slot):
    """One synthetic opportunity. None is never interpreted as an explicit no."""
    for x, upper in ((person, 120), (period, 8), (slot, 8)):
        if type(x) is not int or not 1 <= x <= upper:
            raise ValueError("invalid synthetic panel index")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if period <= 4:
        topic = slot
    elif slot % 2:
        topic = (slot + 1) // 2 + 4 * ((period - 5) % 2)
    else:
        topic = (8 if period <= 6 else 12) + slot // 2

    def draw(tag):
        return _draw(seed, person, period, slot, tag)

    # Matched styles, opposite latent preferences. The hidden sign is
    # used by the simulator only, never supplied to the scoring rules.
    positive = _draw(seed, (person - 1) // 2, "b") < .5
    pref = 1 if positive == (person % 2 == 1) else -1
    context = 1 if draw("task") < .5 else -1
    available = (draw("written") > .08 and draw("late") >= .08
                 and draw("delete") >= .06 and draw("narrator") > .10)
    reliability = .82 if topic <= 12 else .55
    statement = pref if draw("text") < reliability else -pref
    status = ("not_offered" if draw("offerV") <= .10 else
              "missing" if draw("missingV") < .09 else "observed")
    verify = int(draw("V") < .5 + .20 * pref + .08 * context)
    style = 1 if _draw(seed, (person - 1) // 2, "style") < .5 else -1
    return Trial(topic, style, context, statement if available else None,
                 verify if status == "observed" else None, status)


def _signal(sign, accuracy=.82):
    return 0. if sign is None else sign * log(accuracy / (1 - accuracy))


def _action(observation):
    if observation.verify is None:
        return 0.
    p, q = (.7 + .08 * observation.context, .3 + .08 * observation.context)
    return log(p / q) if observation.verify else log((1 - p) / (1 - q))


def history(seed, person):
    """Log evidence from periods 1..4. Neither later actions nor labels enter."""
    rows = [trial(seed, person, period, slot)
            for period in range(1, 5) for slot in range(1, 9)]
    return (fsum(_action(r) for r in rows),
            fsum(_signal(r.statement) for r in rows))


def predict(context, log_odds):
    """Low-cost probability given the declared two-class response model."""
    if type(context) is not int or context not in (-1, 1) or not isfinite(log_odds):
        raise ValueError("invalid context or evidence")
    z = exp(-abs(log_odds))
    prob = (1 if log_odds >= 0 else z) / (1 + z)
    return .3 + .08 * context + .4 * prob


def _test(seed, person):
    # Each unseen topic is scored on its first appearance only.
    return [trial(seed, person, 7, s) for s in (2, 4, 6, 8)]


def evaluate(seed):
    """Person-equal Brier scores and paired differences on common support."""
    old = [history(seed, p) for p in range(1, 121)]
    grouped = [[] for _ in range(60)]
    people = []
    count = dict(observed=0, not_offered=0, missing=0)
    texts = 0
    for i, (action, text) in enumerate(old):
        losses = []
        for row in _test(seed, i + 1):
            count[row.opportunity] += 1
            if row.verify is None:
                continue
            texts += row.statement is not None
            evidence = {
                "context": 0.,
                "current_only_old_scale": _signal(row.statement),
                "current_only_known_scale": _signal(row.statement, .55),
                "old_actions": action,
                "old_text": text,
                "both": action + text,
                "mismatched_text": action + old[i ^ 1][1],
                "current_old_scale": action + text + _signal(row.statement),
                "current_known_scale": action + text + _signal(row.statement, .55),
            }
            losses.append({key: (predict(row.context, odds) - row.verify) ** 2
                           for key, odds in evidence.items()})
        if not losses:
            continue
        averaged = {key: fsum(item[key] for item in losses) / len(losses)
                    for key in losses[0]}
        people.append(averaged)
        grouped[i // 2].append(averaged["old_actions"] - averaged["both"])
    if not people:
        raise ValueError("no eligible outcomes")
    scores = {key: fsum(item[key] for item in people) / len(people)
              for key in people[0]}
    return dict(seed=seed, outcomes=count, authors=len(people), current_text=texts,
                brier=scores, gain=scores["old_actions"] - scores["both"],
                pair_interval=_interval(grouped, seed))


def _interval(grouped, seed):
    """Resample the 60 paired authors, preserving missingness and multiplicity."""
    rng = Random(52500 + seed)
    values = []
    for _ in range(1999):
        gains = [d for _ in grouped for d in rng.choice(grouped)]
        if not gains:
            raise ValueError("undefined resample")
        values.append(fsum(gains) / len(gains))
    values.sort()
    return [values[49], values[1949]]


if __name__ == "__main__":
    print(json.dumps([evaluate(s) for s in (35, 135, 235)], indent=2, allow_nan=False))
