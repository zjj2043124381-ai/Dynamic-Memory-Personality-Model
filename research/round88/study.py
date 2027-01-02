"""R88 frozen aggregate scoring. All units, positions and replies audited."""
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import fmean

from dmpm.activation_cost import encode
from . import policy as p, replay, scene as s

PER_PERSON = 400*s.N
PEOPLE = 24


def run_arm(archive, model, mode, arm):
    x = archive.visible
    picked = p.plan(x, model, arm, archive.blind, archive.spread)
    paid = {}

    def fetch(j):
        if j in paid or j not in picked:
            raise ValueError("off-schedule observation")
        y, _ = archive.truths[j]
        paid[j] = s.observation(x[j], y, mode)
        return paid[j]

    actions = p.act(x, model, arm, picked, fetch)
    replay.verify(archive, model, mode, arm, picked, actions, paid)
    totals = Counter(contacts=len(paid), fees=p.FEE*len(paid), loss=p.FEE*len(paid))
    for i, (out, item, (key, match)) in enumerate(zip(actions, x, archive.truths, strict=True)):
        totals.update(replay.costs(key, item.bit, match, out))
        if i in paid:
            new = out != p.decision(item, model, "no_check")
            totals["changed"] += int(new)
            totals["inappropriate_checked"] += int(not match)
            totals["sensor_correct"] += int(paid[i][0] == key.intended)
            totals["wasted_no_candidate"] += int(item.bit == -1)
            totals["marked"] += int(not paid[i][1])
    return picked, actions, totals


def tail(hist):
    """Exact fractional upper 5% of integer losses or paired differences."""
    n = sum(hist.values())
    left = n
    score = 0
    for loss in sorted(hist, reverse=True):
        weight = min(left, 20*hist[loss])
        left -= weight
        score += weight*loss
        if not left:
            break
    return score/(n*PER_PERSON)


def _arm(total, losses):
    n = total["n"]
    result = dict(total)
    result.update(charged=total["loss"]/(400*n), raw=total["brier"]/(400*n),
                  worst=max(losses)/PER_PERSON, tail05=tail(Counter(losses)),
                  error_when_used=(total["wrong"]+total["misuse"])/total["used"]
                  if total["used"] else None)
    for k in ("marked", "wasted_no_candidate", "changed", "sensor_correct", "inappropriate_checked"):
        result.setdefault(k, 0)
    replay.require(abs(400*n*result["charged"]-total["loss"]) < 1e-7)
    replay.require(sum(total[k] for k in ("ideal", "recall_refusal", "avoidable_refusal",
                                          "wrong_vote", "wrong_source_action", "fees")) == total["loss"])
    return result


def _pair(primary, arm):
    d = [x-y for x, y in zip(primary, arm, strict=True)]
    return dict(mean=fmean(d)/PER_PERSON, harmed=sum(v > 0 for v in d), tied=d.count(0),
                helped=sum(v < 0 for v in d), tail05=tail(Counter(d)), worst=max(d)/PER_PERSON)


class Panel:
    def __init__(self):
        self.totals = {a: Counter() for a in p.ARMS}
        self.losses = defaultdict(list)
        self.mixture, self.contrast = Counter(), Counter()
        self.sums = Counter()
        self.by_regime = {False: [], True: []}
        self.allocation = Counter()
        self.risks = [Counter(), Counter()]
        self.failure = defaultdict(Counter)
        self.digest = sha256()

    def person(self, sheet, model, mode):
        base, changes, expected, perfect, hist = replay.all_schedules(sheet, model, mode)
        outcomes = {}
        for a in p.ARMS:
            picks, actions, t = run_arm(sheet, model, mode, a)
            outcomes[a] = picks, actions, t
            self.totals[a].update(t)
            self.losses[a].append(t["loss"])
            self.digest.update(encode((a, picks, actions, dict(t))))
            if a in ("value", "blind", "spread", "uncertainty"):
                replay.require(t["loss"] == base+sum(changes[i] for i in picks)+12)
        slots, _, results = outcomes["value"]
        score = results["loss"]
        for i, ((key, match), x) in enumerate(zip(sheet.truths, sheet.visible, strict=True)):
            act = outcomes["value"][1][i]
            record = self.failure[key.kind]
            record["requests"] += 1
            record["selected"] += int(i in slots)
            record["matched"] += int(match)
            record["correct"] += int(act and match and x.bit == key.label)
            record["misuse"] += int(act and not match)
            record["wrong_vote"] += int(act and match and x.bit != key.label)
        if mode == "independent":
            for flipped, aggregate in enumerate(self.risks):
                law = replay.conditional_risk(sheet, model, slots, flipped=bool(flipped))
                aggregate.update(law)
                if not flipped:
                    actual = sum(v*w for v, w in law.items())
                    check = (12000 + sum(expected[i] for i in slots))*10**6
                    replay.require(actual == check)
        for arm in ("same_stop", "paid_ignore", "naive"):
            replay.require(outcomes[arm][0] == slots)
        replay.require(base == outcomes["no_check"][2]["loss"])
        replay.require(outcomes["paid_ignore"][2]["loss"] == base+12)
        if mode == "marked_copy":
            replay.require(outcomes["value"][1] == outcomes["no_check"][1])
        for i in slots:
            x, truth = sheet.visible[i], sheet.truths[i][0]
            self.allocation[(x.hops, x.badge)] += 1
            self.sums["link_fault_checked"] += int(truth.intended and not sheet.truths[i][1])
        self.mixture.update(hist)
        for loss, n in hist.items():
            self.contrast[score-loss] += n
        self.by_regime[sheet.truths[0][0].regime].append(score-base)
        self.sums["perfect"] += base+12+sum(perfect[i] for i in slots)
        self.sums["expected"] += 1000*(base+12)+sum(expected[i] for i in slots)
        self.sums["expected_blind"] += 4000*(base+12)+sum(expected)
        self.sums["hindsight"] += min(hist)
        self.sums["expected_without_fee"] += -sum(expected[i] for i in slots)
        self.sums["predicted"] += sum(p.gains(sheet.visible[i], model)[3] for i in slots)

    def finish(self):
        n = len(self.losses["value"])
        arms = {a: _arm(self.totals[a], self.losses[a]) for a in p.ARMS}
        paired = {a: _pair(self.losses["value"], self.losses[a]) for a in p.ARMS[1:]}
        checks = {}
        main = arms["value"]
        for a in ("blind", "spread", "uncertainty", "no_check", "same_stop"):
            c = arms[a]
            checks[a] = (main["loss"] < c["loss"] and main["wrong"]+main["misuse"] <=
                         c["wrong"]+c["misuse"] and main["tail05"] <= c["tail05"]
                         and 10*main["correct"] >= 9*c["correct"]
                         and 4*paired[a]["harmed"] <= n)
        u = self.mixture
        expect_blind = sum(k*v for k, v in u.items())/(n*220*PER_PERSON)
        expected = dict(exact_uniform=expect_blind, exact_uniform_tail=tail(u),
                        paired_tail_vs_uniform=tail(self.contrast),
                        harmed_vs_uniform=sum(v for k, v in self.contrast.items() if k > 0)/(220*n),
                        contact_break_even=self.sums["expected_without_fee"]/(400*1000*n*s.K),
                        expected_charged=self.sums["expected"]/(1000*n*PER_PERSON),
                        expected_blind=self.sums["expected_blind"]/(4000*n*PER_PERSON),
                        perfect_intent_same_slots=self.sums["perfect"]/(n*PER_PERSON),
                        predicted_per_contact=self.sums["predicted"]/(n*s.K),
                        best_hindsight=self.sums["hindsight"]/(n*PER_PERSON),
                        link_fault_checked=self.sums["link_fault_checked"])
        checks["exact_uniform"] = (main["charged"] < expect_blind and main["tail05"] <= tail(u)
                                   and expected["harmed_vs_uniform"] <= .25)
        return dict(arms=arms, against=paired, diagnostics=expected, checks=checks,
                    roles={k: dict(v) for k, v in self.failure.items()},
                    shifts={str(k): [len(v), fmean(v)/PER_PERSON if v else None]
                            for k, v in self.by_regime.items()},
                    slots={f"h{h}_b{b}": v for (h, b), v in sorted(self.allocation.items())},
                    trace=self.digest.hexdigest())


def mixture(risks):
    def metrics(h):
        weight = sum(h.values())
        return dict(mean=sum(x*y for x, y in h.items())/(weight*PER_PERSON),
                    harmed=sum(y for x, y in h.items() if x > 0)/weight,
                    tail05=tail(h))
    table = {}
    stable, inverted = risks
    for percent in (0, 10, 25, 50, 100):
        mix = Counter({k: (100-percent)*stable[k]+percent*inverted[k]
                       for k in set(stable) | set(inverted)})
        table[str(percent)] = metrics(mix)
    a, b = table["0"]["mean"], table["100"]["mean"]
    root = -a/(b-a) if a != b and a*b <= 0 else None
    return dict(by_percent=table, zero_crossing=root)


def report(*, fresh=False):
    if type(fresh) is not bool:
        raise ValueError("unregistered split")
    seeds = s.FRESH if fresh else s.DEV
    model = p.fit()
    tables = {name: Panel() for name in s.MODES}
    work = Counter()
    digest = sha256()
    for seed in seeds:
        for person in range(PEOPLE):
            sheet = s.sheet(seed, person)
            digest.update(encode(sheet))
            work.update(sheet.work)
            for name, table in tables.items():
                table.person(sheet, model, name)
    results = {k: v.finish() for k, v in tables.items()}
    # Only sensor quality/provenance can change across a scenario contrast.
    for arm in ("no_check", "paid_ignore", "same_stop", "unconditional", "refuse"):
        replay.require(len({r["arms"][arm]["loss"] for r in results.values()}) == 1)
    replay.require(len({encode(r["slots"]) for r in results.values()}) == 1)
    return dict(status="PARTIAL", release="BLOCKED", strict_cost=False,
                seeds=list(seeds), profiles=PEOPLE*len(seeds), per_person=s.N,
                common_work=dict(work), inputs=digest.hexdigest(),
                train_digest=sha256(encode(model)).hexdigest(),
                risk=mixture(tables["independent"].risks), panels=results)
