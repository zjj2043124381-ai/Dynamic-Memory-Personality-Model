"""R91 controller simulation and paired loss accounting in 1/400 units."""
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import fmean

from dmpm.activation_cost import encode
from . import cohort as c, engine as e, replay as r

UNIT = e.T*e.N*400
STAGES = ("stable", "shift", "return")


def play(batches, rules, arm, mode):
    state = e.Controller(arm, rules)
    future = []
    for t, batch in enumerate(batches):
        due = future[t-e.DELAY] if t >= e.DELAY else b""
        orders = state.purchase(t, batch.visible, due)
        frames, delayed, checks = zip(*(c.contact(batch, t, i, route, mode)
                                       for i, route, keep in orders), strict=True)
        actions = state.settle(frames)
        future.append(bytes(checks))
        yield orders, frames, delayed, due, tuple(sorted(state.block)), actions


def evaluate(batches, traces):
    totals = Counter()
    stages = defaultdict(Counter)
    prev = set()
    for t, (batch, trace) in enumerate(zip(batches, traces, strict=True)):
        orders, replies, late, due, blocks, actions = trace
        x = Counter(contacts=3, frame_bytes=6, price=12, n=12, charged=12,
                    late=sum(v is not None for v in late), feedback_bytes=len(due),
                    feedback_bits=sum((u >> 2).bit_count() for u in due),
                    blocked_i=int("I" in blocks), blocked_v=int("V" in blocks),
                    closures=len(set(blocks)-prev), reopenings=len(prev-set(blocks)))
        prev = set(blocks)
        chosen = set()
        for (i, channel, allow), reply in zip(orders, replies, strict=True):
            chosen.add(i)
            x["paid_"+channel] += 1
            x["shadow"] += int(not allow)
            x["copies"] += int(reply[0] == 1)
        for j, (pub, z, use) in enumerate(zip(batch.visible, batch.private, actions, strict=True)):
            if use and pub.bit < 0:
                raise ValueError("unsupported action")
            correct = pub.bit == z.key.label
            penalty = 50*int(use and not z.matched)
            brier = 100 if not use else 125 if z.key.label is None else 25 if correct else 225
            x["brier"] += brier
            x["charged"] += brier + penalty
            x["correct"] += int(use and z.matched and correct)
            x["wrong_content"] += int(use and z.matched and not correct)
            x["wrong_source"] += int(use and not z.matched)
            x["rejections"] += int(not use)
            if z.key.kind == "renew":
                x["valid_renew"] += int(z.matched)
                x["valid_bought"] += int(z.matched and j in chosen)
                x["correct_renew"] += int(use and z.matched and correct)
                x["wrong_renew"] += int(use and not (z.matched and correct))
            elif z.key.kind in ("expired", "withdraw"):
                x["substitute_used"] += int(use)
        r.ensure(x["charged"] == x["brier"]+50*x["wrong_source"]+12)
        totals.update(x)
        stages[STAGES[t//4]].update(x)
    return totals, stages


def tail(values):
    if not values:
        raise ValueError("empty panel")
    take, remainder = divmod(len(values), 20)
    order = sorted(values, reverse=True)
    return (20*sum(order[:take])+remainder*order[take])/(len(order)*UNIT)


def difference(values):
    return dict(n=len(values), harmed=sum(x > 0 for x in values), helped=sum(x < 0 for x in values),
                ties=values.count(0), mean=fmean(values)/UNIT, tail05=tail(values), worst=max(values)/UNIT)


class Panel:
    def __init__(self):
        self.stats = {a: Counter() for a in e.ARMS}
        self.stages = {a: defaultdict(Counter) for a in e.ARMS}
        self.losses = {a: [] for a in e.ARMS}
        self.trace = sha256()
        self.timeline = [Counter() for _ in range(e.T)]
        self.incidents = Counter()

    def add(self, batches, model, rules, oracle, mode):
        seats = None
        for arm in e.ARMS:
            run = list(play(batches, rules, arm, mode))
            r.verify(batches, model, arm, mode, run, oracle)
            selected = [[o[0] for o in t[0]] for t in run]
            if seats is None:
                seats = selected
            r.ensure(seats == selected)
            counts, stages = evaluate(batches, run)
            r.check_scores(batches, run, counts)
            self.stats[arm].update(counts)
            for key, values in stages.items():
                self.stages[arm][key].update(values)
            self.losses[arm].append(counts["charged"])
            if arm == "dynamic":
                for k, channel in enumerate("IV"):
                    flags = [int(channel in row[4]) for row in run]
                    affected = any(flags[4:8])
                    self.incidents[channel+"_early_close"] += int(any(flags[:4]))
                    self.incidents[channel+"_during_shift"] += int(affected)
                    self.incidents[channel+"_blocked_at_return"] += flags[8]
                    self.incidents[channel+"_reopened_after_return"] += int(flags[8] and not all(flags[8:]))
                    self.incidents[channel+"_still_blocked"] += flags[-1]
                    for t, b in enumerate(flags):
                        self.timeline[t][channel] += b
            # Only fingerprints, no internal event arrays in the release.
            for orders, now, late, due, held, actions in run:
                self.trace.update(encode([orders, [x.hex() for x in now],
                                          [x.hex() if x else "" for x in late],
                                          due.hex(), held, actions]))

    def finish(self):
        out, contrasts, checks = {}, {}, {}
        main = self.losses["dynamic"]
        for arm, row in self.stats.items():
            r.ensure(row["contacts"] == 36*len(main) and row["frame_bytes"] == 72*len(main)
                     and row["feedback_bytes"] == 30*len(main))
            out[arm] = dict(row, mean=row["charged"]/(400*row["n"]),
                            raw=row["brier"]/(400*row["n"]), tail05=tail(self.losses[arm]),
                            worst=max(self.losses[arm])/UNIT)
            out[arm]["max_contact_fee"] = ((self.stats["paid_ignore"]["charged"]-row["charged"])
                                               /(400*row["contacts"]))
            if arm == "dynamic":
                continue
            d = [x-y for x, y in zip(main, self.losses[arm], strict=True)]
            contrasts[arm] = dict(overall=difference(d), adverse=difference(d[::2]),
                                  ordinary=difference(d[1::2]))
        # A fee-only counterfactual, no claim of equal physical cost.
        no_fee = [x-y+144 for x, y in zip(main, self.losses["paid_ignore"], strict=True)]
        hi = out["dynamic"]
        for name, pairs in contrasts.items():
            lo = out[name]
            checks[name] = (hi["charged"] < lo["charged"]
                            and hi["wrong_content"]+hi["wrong_source"] <= lo["wrong_content"]+lo["wrong_source"]
                            and hi["tail05"] <= lo["tail05"]
                            and all(v["mean"] <= 0 and 4*v["harmed"] <= v["n"]
                                    for v in pairs.values()))
        return dict(arms=out, contrasts=contrasts, gates=checks, transitions=dict(self.incidents),
                    relative_to_free_no_check=difference(no_fee),
                    blocked=[dict(x) for x in self.timeline], digest=self.trace.hexdigest(),
                    phases={a: {s: dict(t) for s, t in values.items()}
                            for a, values in self.stages.items() if a in ("dynamic", "static", "latch")})


def report(*, fresh=False):
    if type(fresh) is not bool:
        raise ValueError("invalid split")
    seeds = c.FRESH if fresh else c.DEV
    model = c.fit()
    rules = e.table(model)
    oracle = r.rules(model)
    panels = {mode: Panel() for mode in c.MODES}
    ledger = Counter()
    stream = sha256()
    for seed in seeds:
        for person in range(c.PEOPLE):
            batches = [c.batch(seed, person, t) for t in range(e.T)]
            for b in batches:
                stream.update(encode(b))
                ledger.update(b.work)
            for name, panel in panels.items():
                panel.add(batches, model, rules, oracle, name)
    return dict(status="PARTIAL", release="BLOCKED", strict_cost=False,
                legacy=c.diagnose(model), seeds=list(seeds), people=c.PEOPLE*len(seeds),
                input_sha256=stream.hexdigest(), model_sha256=sha256(encode(model)).hexdigest(),
                work=dict(ledger), panels={k: item.finish() for k, item in panels.items()})
