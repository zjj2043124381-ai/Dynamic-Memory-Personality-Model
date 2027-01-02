"""R106 full scans, independently recomputed observable counts and diagnostics."""
from collections import Counter, defaultdict
from research.round104.replay import expect
from research.round104.meter import require, digest
from dmpm.activation_cost import encode
from . import engine as e


def independent(wire):
    """Recompute answers via the R86 audit scan. No access to process policy."""
    out, edits = expect(wire)
    prev, prev_ans = None, None
    n = 0
    stats = Counter()
    for event in wire[1]:
        if event[0] != "q":
            stats["dirty"] = 1
            continue
        y = out[n]
        n += 1
        if event == prev:
            if not stats["dirty"]:
                stats["merged"] += 1
                require(y == prev_ans)
            elif y != prev_ans:
                stats["wrong_merge"] += 1
                stats["invalid_release"] += int(y == 0)
        prev, prev_ans = event, y
        stats["dirty"] = 0
    require(n == len(out))
    return out, edits, stats


def counter_check(counts, arm, out, edits, stats):
    for k in ("attempts", "withdrawals", "stale", "accepted", "erased_slots", "written_bytes"):
        require(counts.get(k, 0) == edits[k])
    require(counts["merged"] == (0 if arm == "raw" else stats["merged"]))
    require(len(out) == counts["merged"]+counts.get("memo_hits", 0)+counts.get("queries", 0))
    if arm in ("route", "twice"):
        require(counts["history_checks"] == len(out)-counts["merged"])
    if arm == "route":
        require(0 <= counts["entries"]-counts["exits"] <= 1)


def route_audit(wire):
    """Second, fixture-specific implementation. Keep no R86 posting lists.

    R106 has immutable two-edge routes, two synchronized equal-valued roots,
    monotone version increases and no cross-owner move. The two current
    terminal revisions plus their time regions fully describe validity.
    """
    ledger, history, recent, memo = {}, [], None, {}
    fuel, running = 0, False
    result, work = bytearray(), Counter()
    for row in wire[0]+wire[1]:
        if row[0] != "q":
            recent = None
            rid = row[1]
            if rid not in ledger or row[2] > ledger[rid][2]:
                ledger[rid] = row
            continue
        if row == recent:
            result.append(result[-1])
            work["merged"] += 1
            continue
        recent = row
        _, person, scope, key, tick = row
        require((scope, key) == (1, 1))
        pair = [ledger[100*person+j] for j in (3, 4)]
        require(all(item[0] == "w" and item[3] == person and item[4:7] in
                    ((1, 3, 0), [1, 3, 0]) for item in pair))
        mark = tuple((item[2], int(tick >= item[8])+int(tick >= item[9]))
                     for item in pair)
        require(mark[0] == mark[1] and pair[0][-1][:2] == pair[1][-1][:2])
        value = int(pair[0][-1][:2], 16)+1 if mark[0][1] == 1 else 0
        result.append(value)
        fuel = max(0, min(6, fuel+(2 if person in history[-4:] else -1)))
        history.append(person)
        if not running and fuel >= 4:
            running = True
            work["entries"] += 1
        if running and fuel <= 1:
            running = False
            work["exits"] += 1
        if running:
            old = memo.pop(person, None)
            if old == mark:
                work["memo_hits"] += 1
            else:
                work["memo_writes"] += 1
                if old is not None:
                    work["stale_penalty"] += 1
                    fuel = max(0, fuel-3)
                    if fuel <= 1:
                        running = False
                        work["exits"] += 1
            memo[person] = mark
            if len(memo) > 4:
                del memo[next(iter(memo))]
    return bytes(result), work


def one(seed, load):
    wire = e.fixture(seed, load)
    correct, edits, stats = independent(wire)
    result = {}
    for arm in e.ARMS:
        out, ops = e.play(wire, arm)
        require(out == correct)
        counter_check(ops, arm, out, edits, stats)
        result[arm] = ops
    independent_out, route_work = route_audit(wire)
    require(independent_out == correct)
    for name in ("entries", "exits", "merged", "memo_hits", "memo_writes", "stale_penalty"):
        require(route_work[name] == result["route"].get(name, 0))
    # Use the event clock only for retrospective, descriptive grouping.
    reader = e.Service("route")
    phases = defaultdict(Counter)
    for event in wire[0]:
        reader.edit(event)
    for event in wire[1]:
        if event[0] != "q":
            reader.edit(event)
            continue
        key = event[1:]
        phase = str((key[3]-1)//e.PERIOD)
        block = phases[phase]
        hits = reader.store.work["memo_hits"]
        merge = reader.merged
        entered = reader.active
        reader.read(key)
        block["requests"] += 1
        block["hits"] += reader.store.work["memo_hits"]-hits
        block["merged"] += reader.merged-merge
        block["entrances"] += reader.active and not entered
        block["exits"] += entered and not reader.active
    require(reader.stats() == result["route"])
    return dict(n=len(correct), abstain=correct.count(0), digest=digest(correct),
                would_mismerge=stats["wrong_merge"], would_release=stats["invalid_release"],
                operations=result, route=phases)


def report(*, fresh=False):
    require(type(fresh) is bool)
    seeds = e.FRESH if fresh else e.DEV
    data = {}
    for load in e.LOADS:
        numbers, costs, blocks, outputs = Counter(), defaultdict(Counter), defaultdict(Counter), []
        for seed in seeds:
            row = one(seed, load)
            for arm, counter in row.pop("operations").items():
                costs[arm].update(counter)
            for phase, counter in row.pop("route").items():
                blocks[phase].update(counter)
            outputs.append(row.pop("digest"))
            numbers.update(row)
        data[load] = dict(numbers, by_arm=dict(costs), periods=dict(blocks),
                          outputs=digest(encode(outputs)))
    return dict(status="PARTIAL", release="BLOCKED", seeds=list(seeds), synthetic=True,
                results=data)
