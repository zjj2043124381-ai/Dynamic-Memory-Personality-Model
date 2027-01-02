"""Independent decision and packet verifier for R91. No controller import."""
from collections import Counter
from itertools import product


def ensure(ok):
    if not ok:
        raise ValueError("R91 transcript mismatch")


def row_id(row):
    return ((row.hops*2+int(row.split))*2+row.quality)*2+row.cue


def decode(moment, badge, channel):
    """Exhaust actions for each observation, weighting each latent solution."""
    _, *mass = moment
    r = ((72, 81) if channel == "B" else (86, 94))[badge]
    response = Counter()
    for j, (a, b) in enumerate(product(range(2), repeat=2)):
        for bit in range(4 if channel == "B" else 2):
            weight = 1
            if channel != "V":
                weight *= r if a == bit % 2 else (100-r)
            if channel != "I":
                weight *= r if b == bit//(2 if channel == "B" else 1) else (100-r)
            response[bit] += weight*mass[j]*(100 if channel != "B" else 1)
    gain = max(sum(response[bit]*do for bit, do in enumerate(action))
               for action in product((0, 1), repeat=len(response)))
    return tuple(v > 0 for _, v in sorted(response.items())), gain


def rules(model):
    return {(i, badge, channel): decode(cell, badge, channel) for i, cell in enumerate(model)
            for badge in (0, 1) for channel in "IVB"}


def packet(x, hidden, t, route, mode):
    values, flags = [], 0
    for j in range(2):
        if route == ("I" if j else "V"):
            continue
        latent = int(hidden.chain if j else hidden.key.intended)
        strength = (72+9*x.badge) if route == "B" else (86+8*x.badge)
        affected = mode in ("drift_both", "drift_v" if j else "drift_i")
        if affected and t in (4, 5, 6, 7):
            strength = 100-strength
        if mode in ("hidden", "copy"):
            bit = int(x.hops != 1) if j else x.cue
        else:
            u = hidden.draws[0 if mode == "joint_error" and route == "B" else j]
            bit = latent if u < strength else 1-latent
        values.append(bit)
        if (mode != "copy" and (mode != "one_audit" or route != "B"
                                or hidden.draws[5] % 2 == j)):
            same = (latent == bit) == (hidden.draws[j+2] < 90)
            flags += (4+int(same))*2**j
    frame = bytes((int(mode == "copy"), sum(v*2**i for i, v in enumerate(values))))
    if mode == "late" and hidden.draws[4] < 45:
        return bytes((2, 0)), frame, flags
    return frame, None, flags


def verify(batches, model, arm, mode, transcript, compiled=None):
    if compiled is None:
        compiled = rules(model)
    pending, checks, held = [], {"I": [], "V": []}, set()
    ensure(len(transcript) == len(batches))
    for t, (batch, trace) in enumerate(zip(batches, transcript, strict=True)):
        public = batch.visible
        orders, replies, late, received, blocks, actions = trace
        due = b"" if t < 2 else pending[t-2]
        ensure(due == received and len(orders) == len(replies) == len(late) == 3)
        for k, route in enumerate("IV"):
            checks[route].extend(int(bool(code & (1 << k))) for code in due if code & (4 << k))
            if arm in ("dynamic", "latch"):
                if route not in held and checks[route][-3:].count(0) >= 2 and len(checks[route]) >= 3:
                    checks[route].clear()
                    held.add(route)
                elif route in held and arm == "dynamic" and checks[route][-2:] == [1, 1]:
                    checks[route].clear()
                    held.remove(route)
        ensure(blocks == tuple(sorted(held)))
        base = [row.bit != -1 and sum(model[row_id(row)][1:]) > 0 for row in public]
        now = []
        for j in range(3):
            valid = [i for i, x in enumerate(public) if x.hops == j and x.bit in (0, 1)]
            i = min(valid, key=lambda q: public[q].tie)
            x = public[i]
            options = {"intent": "I", "chain": "V", "joint": "B", "switch": "IV"}.get(arm, "IVB")
            take = arm not in ("paid_ignore", "seat_stop")
            if (j-t) % 3 < len(held):
                route, take = sorted(held)[(j-t) % 3], False
            elif len(held) == 2:
                route, take = ("V" if t % 2 else "I"), False
            elif held:
                route = "I" if "V" in held else "V"
            elif arm == "flat_mix":
                route = "IVB"[(t+j) % 3]
            else:
                route = max(options, key=lambda c: compiled[row_id(x), x.badge, c][1])
            ensure(orders[j] == (i, route, take))
            answer, missed, future = packet(x, batch.private[i], t, route, mode)
            ensure(answer == replies[j] and missed == late[j])
            now.append(future)
            if arm == "seat_stop":
                base[i] = False
            if take and answer[0] != 2 and (not answer[0] or arm == "naive"):
                base[i] = compiled[row_id(x), x.badge, route][0][answer[1]]
        ensure(tuple(base) == actions)
        pending.append(bytes(now))
    return True


def check_scores(batches, transcript, signed):
    """Recalculate the proper loss from individual probability assignments."""
    raw, origin, charged = 0, 0, 0
    contact = 0
    for batch, row in zip(batches, transcript, strict=True):
        contact += len(row[0])
        for x, h, use in zip(batch.visible, batch.private, row[-1], strict=True):
            if use:
                ensure(x.bit in (0, 1))
                p = 0.25 + x.bit*0.5
                origin += int(not (h.key.intended and h.chain))
            else:
                p = 0.5
            possible = (h.key.label,) if h.key.label is not None else (1, 0)
            raw += sum((p-y)**2 for y in possible)/len(possible)
    charged = int(400*raw)+50*origin+4*contact
    ensure(signed["brier"] == int(400*raw) and signed["charged"] == charged
           and signed["wrong_source"] == origin and signed["price"] == 4*contact)
    return True
