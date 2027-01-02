"""R79 Italian development only. Item order is not a feedback clock.

Use native batch mode first. A separate delayed sensitivity analysis
imposes a hypothetical two-row lag. The latter is NOT a verified school
timeline. The eligibility rule does not use test labels or future length.
"""
from . import options as o, evaluate
from research.round78 import gate


def project(row, base, lag):
    o.require(lag in (None, 2))
    history = row[3]
    state = gate.State(gate.partition(history), base)
    ids, queries, answers = {}, [], []
    for t, event in enumerate(row[4]):
        k = event[0]
        s = gate.old._subject(k)
        if not state.mass[1-s]:
            continue
        q, _ = state.initial(s)
        delta = state.additional(s)-q
        milli = round(q*1000)
        if abs(delta) < .005 or not 20 <= milli <= 980:
            continue
        source = ids.setdefault(tuple(k), len(ids))
        queries.append(o.Query(t, milli, 1 if delta > 0 else -1, source, lag))
        answers.append(gate.old.m._binary(event[1]))
    return o.Case(len(history) <= 4, tuple(queries), tuple(answers), len(row[4]),
                  "unobserved_feedback" if lag is None else "hypothetical_delay")


def folds(train):
    blocks = [[] for _ in range(5)]
    for row in train["rows"]:
        o.require(row[2] == "fit")
        blocks[gate.group(row[0])].append(row)
    o.require(all(blocks))
    result = []
    for j in range(5):
        fit = [r for i in range(1, 5) if j != i for r in blocks[i]]
        head = gate._flat(fit)
        result.append((head, [r for r in blocks[j] if r[4]]))
    return result


def development(raw):
    train, validation = gate.old._italy(raw)
    blocks = folds(train)
    output = {}
    for lag in (None, 2):
        fit = [project(r, head, lag) for head, rows in blocks[1:] for r in rows]
        cal = [project(r, blocks[0][0], lag) for r in blocks[0][1]]
        test = [project(r, blocks[0][0], lag) for r in validation["rows"]]
        output["batch" if lag is None else "lag2"] = evaluate.experiment(fit, cal, test)
    return dict(scope="Italian development only, no verified arrival clock", panels=output)
