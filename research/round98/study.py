"""R98. Synthetic logical withdrawal in an isolated in-memory SQLite database.

No user material, access credentials or persistent database. All histories,
costs and failure injections are fixtures. See README for the information clock.
"""
import sqlite3
from contextlib import closing
from fractions import Fraction as F
from itertools import permutations

USERS = "ABCD"
ROUTES = ("AC", "BC", "CD", "DA")
# One reserved probe and an idempotent retry on each replay, no outcome refunds.
# Values are accounting units, not physical costs.
RATE = {"clean": 19, "replay": 5}
MODES = ("intent", "same_source", "fresh") + tuple("fault_" + q for q in ROUTES)


def old_case(replays, invalidate_first=False, chase=False, single_notice=False):
    """Old, three-user example. A and B each have one dirty summary.

    With no in-flight writes, invalidation before withdrawal precludes replay.
    In this example a replay includes replacing the destination's clean slot.
    """
    if replays not in (0, 1, 2) or (invalidate_first and replays):
        raise ValueError("impossible replay schedule")
    if chase and (not replays or invalidate_first):
        raise ValueError("nothing to chase")
    copies = 2+int(chase)
    invalidated = invalidate_first or chase
    cost = 3*copies + (1 if single_notice else copies) + replays
    return dict(cost=cost+F(3, 2)*invalidated,
                slots=int(replays > 0 and not chase), summaries=0 if invalidated else 2)


def connect():
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.executescript("""
        CREATE TABLE person(name TEXT PRIMARY KEY, slot INTEGER, summary INTEGER);
        CREATE TABLE event(token INTEGER PRIMARY KEY, operation TEXT,
                           route TEXT, flag INTEGER, charge INTEGER);
    """)
    return db


def reset(db):
    db.execute("DELETE FROM event")
    db.execute("DELETE FROM person")
    db.executemany("INSERT INTO person VALUES(?,?,?)",
                   [(p, int(p in "AB"), int(p in "AB")) for p in USERS])


def snapshot(db):
    return tuple(db.execute("SELECT name, slot, summary FROM person ORDER BY name"))


def charge(db):
    return db.execute("SELECT coalesce(sum(charge),0) FROM event").fetchone()[0]


def commit(db, token, operation, route, flag, fail=False):
    """Event and effects commit together. A lost ACK can resend identical input.

    'fail' interrupts after slot mutation and before summary mutation. Operation
    IDs are bound to all semantic payload fields. Bytes are never recovered.
    """
    if (operation == "clean" and route not in tuple(USERS) or
            operation == "replay" and route not in ROUTES or
            operation not in RATE or flag not in (0, 1)):
        raise ValueError("invalid fixture event")
    db.execute("BEGIN")
    try:
        seen = db.execute("SELECT operation,route,flag FROM event WHERE token=?",
                          (token,)).fetchone()
        if seen:
            if seen != (operation, route, flag):
                raise ValueError("token collision")
            db.execute("COMMIT")
            return False
        db.execute("INSERT INTO event VALUES(?,?,?,?,?)",
                   (token, operation, route, flag, RATE[operation]))
        if operation == "clean":
            write = 0
        else:
            dirty = db.execute("SELECT summary FROM person WHERE name=?",
                               (route[0],)).fetchone()[0]
            write = 1 if dirty and flag else None
        if write is not None:
            db.execute("UPDATE person SET slot=? WHERE name=?", (write, route[-1]))
        if fail:
            raise InterruptedError("injected before summary")
        if write is not None:
            db.execute("UPDATE person SET summary=? WHERE name=?", (write, route[-1]))
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
    return True


def run(db, order, routes, mode, fault=None):
    """Each policy sees just a one-bit response, never the reference outcome.

    The request asks for the former entity. Intent is always true. Current
    validity of the withdrawn version is false. In fault_XY only XY gets a
    false positive. same_source copies stale permission to every recipient.
    """
    if (sorted(order) != list(USERS) or sorted(routes) != sorted(ROUTES)
            or mode not in MODES or fault not in (None, *range(8))):
        raise ValueError("bad schedule")
    reset(db)
    history = []
    ledger = []
    for i, (p, route) in enumerate(zip(order, routes, strict=True)):
        bit = int(mode in ("intent", "same_source") or
                  mode == "fault_" + route)
        for t, op, dest, flag in ((2*i, "clean", p, 0), (2*i+1, "replay", route, bit)):
            command = (t, op, dest, flag)
            if t == fault:
                before = snapshot(db), charge(db)
                try:
                    commit(db, *command, fail=True)
                except InterruptedError:
                    if before != (snapshot(db), charge(db)):
                        raise AssertionError("incomplete rollback")
                else:
                    raise AssertionError("fault not exercised")
            if not commit(db, *command) or commit(db, *command):
                raise AssertionError("lost or repeated mutation")
            ledger.append(command)
            state = snapshot(db)
            if any(slot != summary for _, slot, summary in state):
                raise AssertionError("summary divergence")
            history.append(tuple(row[1] for row in state))
    # Deliver old acknowledged tokens again, in reverse, after newer writes.
    final = snapshot(db)
    for command in reversed(ledger):
        if commit(db, *command):
            raise AssertionError("old command reapplied")
    if snapshot(db) != final or charge(db) != 96:
        raise AssertionError("bad end state or charge")
    return tuple(history)


def study():
    """All 24 repair orders, all 24 route orders. Forced first A is a subset."""
    result = {}
    with closing(connect()) as db:
        for mode in MODES:
            summary = {}
            for order in permutations(USERS):
                vectors = [run(db, order, schedule, mode) for schedule in permutations(ROUTES)]
                harm = [[sum(col) for col in zip(*trace)] for trace in vectors]
                end = [sum(trace[-1]) for trace in vectors]
                summary["".join(order)] = dict(
                    unclean=sum(n > 0 for n in end), residual=sum(end),
                    exposure=sum(map(sum, harm)),
                    peak_person=sum(map(max, harm)),
                    worst_end=max(end))
            result[mode] = summary
    return result


def report():
    """JSON-ready aggregate counts. Denominator for each row is 24 histories."""
    table = study()
    def paired(group):
        # Four equivalent witness outcomes. In each arm each route has marginal
        # false permission probability 1/4. Dependence, not quality, differs.
        out = {}
        for name, modes in (("clustered", ("fresh",)*3 + ("same_source",)),
                            ("one_bad", tuple("fault_" + q for q in ROUTES))):
            out[name] = {k: sum(table[m][order][k] for m in modes
                                for order in table[m] if order.startswith(group))
                         for k in ("unclean", "residual", "exposure", "peak_person")}
        return out

    return dict(equal_marginal=dict(all=paired(""), forced_A=paired("A")),
                orders=table, totals={mode: {
        group: {field: sum(row[field] for key, row in rows.items()
                           if key.startswith(prefix))
                for field in ("unclean", "residual", "exposure", "peak_person")}
        for group, prefix in (("all", ""), ("forced_A", "A"))}
        for mode, rows in table.items()})


if __name__ == "__main__":
    import json
    print(json.dumps(report(), sort_keys=True))
