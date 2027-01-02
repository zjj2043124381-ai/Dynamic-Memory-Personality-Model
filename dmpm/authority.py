"""R56. A shadow estimate may learn before it has decision authority."""
from collections import defaultdict
from heapq import heappop, heappush
from statistics import fmean
from typing import NamedTuple

from dmpm import virtual_memory as vm

ARMS = ("staged", "fixed", "logit", "dynamic_q", "window", "center")
CONTROLS = ("early", "never", "one", "four", "fast", "slow", "uncapped",
            "early_free", "never_free")
MODES = ("prompt", "feedback", "write", "combined")
THRESHOLD = {"early": 0, "one": 1, "four": 4, "never": float("inf")}
FEE, PROBE, STEP, LIMIT, EPS = vm.FEE, vm.PROBE, vm.STEP, vm.CAP, vm.TOL


def clock(t, mode):
    if mode not in MODES:
        raise ValueError("unknown clock")
    feedback = t + ((3, 0, 1, 0)[t % 4] if mode in ("feedback", "combined") else 0)
    write = feedback + ((0, 2, 0, 1)[t % 4] if mode in ("write", "combined") else 0)
    return feedback, write


def base(arm):
    if arm not in ARMS + CONTROLS:
        raise ValueError("unknown policy")
    return arm if arm in ARMS[1:] else "virtual"


def fit(data, arm="staged"):
    return vm.fit(data, base(arm))


def subset(model, arm):
    return vm.subset(model, base(arm))


class Account:
    """Signed realized excess vs free center plus unresolved worst excess."""
    def __init__(self, limit=LIMIT):
        self.balance = self.pending = 0.
        self.limit = limit
        self.open = {}

    def allows(self, amount):
        return self.balance + self.pending + amount <= self.limit + EPS

    def book(self, t, c, p, fee):
        bound = vm.risk(p, c, c, fee)
        if t in self.open or not self.allows(bound):
            raise ValueError("duplicate booking or risk exhausted")
        self.open[t] = (bound, c, p, fee)
        self.pending += bound

    def settle(self, t, y):
        bound, c, p, fee = self.open.pop(t)
        self.pending -= bound
        self.balance += (p-y)**2 - (c-y)**2 + fee


class FullQ:
    """Distinct transitions for concurrent rewards. Bootstrap at next decision."""
    def __init__(self):
        self.q = defaultdict(lambda: [0.]*5)
        self.ready = []

    def predict(self, state, actions):
        for old, options, y in self.ready:
            target = .8*max(self.q[state])
            for j, x in enumerate(options):
                q = self.q[old]
                reward = (options[0]-y)**2 - (x-y)**2
                q[j] += .25*(reward+target-q[j])
        self.ready.clear()
        return actions[max(range(5), key=self.q[state].__getitem__)]


class Step(NamedTuple):
    raw: float
    fee: float
    forecast: float
    label: int
    center: float
    sign: int
    reason: str
    written: int
    pending: int
    reserve: float
    committed: float
    radius: float
    risk: float
    err_prob: float
    damage: float
    extra: float


def choose(arm, shadow, account, prior, a, b, c):
    """Only settled writes can veto. The probe is paid even on a veto."""
    def skip(reason, probe=False):
        return 0, reason, probe, 0., 0.
    if not account.allows(PROBE):
        return skip("empty")
    eligible = [i for i, s in enumerate(vm.SIGNS) if vm.safe(c+s*STEP, a, b)]
    if not eligible:
        return skip("unsafe")
    policy = arm.removesuffix("_free")
    mix = {"fast": 1., "slow": 0.}.get(policy, .35)
    ranked = [(prior[i][0]-prior[i][1]*prior[i][2], i) for i in eligible]
    value, j = max(ranked)
    if value <= PROBE:
        return skip("prior", True)
    s = vm.SIGNS[j]
    if not account.allows(vm.risk(c+s*STEP, c, c, PROBE+FEE)):
        return skip("reserved", True)
    mature = shadow.n >= THRESHOLD.get(policy, 2)
    if mature and mix*shadow.fast[j] + (1-mix)*shadow.slow[j] <= 0:
        return skip("veto", True)
    _, error, severity = prior[j]
    return s, "confirmed" if mature else "direct", True, error, error*severity


def run(events, model, arm, mode="prompt", trace=False):
    active = base(arm) == "virtual"
    h = vm.History()
    q = FullQ() if arm == "dynamic_q" else None
    account = Account(float("inf") if arm in ("uncapped", "early_free", "never_free") else LIMIT)
    shadow = vm.Shadow()
    feedback, writes = [], []
    for t, (timestamp, sub, y) in enumerate(events):
        if timestamp != t or sub != 0 or y not in (0, 1):
            raise ValueError("invalid stream")
        while feedback and feedback[0][0] < t:
            _, j, target = heappop(feedback)
            account.settle(j, target)
        while writes and writes[0][0] < t:
            _, j, observed, probe, midpoint, record = heappop(writes)
            h.observe(j, 0, observed)
            if probe:
                shadow.mature(midpoint, observed)
            if record is not None:
                q.ready.append((*record, observed))

        f, w = clock(t, mode)
        record, probe, c = None, False, 0.
        if t:
            fee, sign, reason, a, b, rad, err, damage = 0., 0, "static", 0., 0., 0., 0., 0.
            if arm == "window":
                p = h.window()
            elif arm in ("fixed", "logit"):
                p, _ = vm.choice(h, t, 0, model, arm, None, None)
            else:
                a, b, short, long = vm.heads(h.features(t, 0), model)
                c, rad = vm.minimax(a, b)
                p = c
                if q is not None:
                    record = ((h.last == 0, short > long, a > .5),
                              (b, a, short, long, h.window()))
                    p = q.predict(*record)
                if active:
                    table = model["table"]
                    prior = table.get(vm.cell(h, 0, c), table["all"])
                    sign, reason, probe, err, damage = choose(arm, shadow, account, prior, a, b, c)
                    p += sign*STEP
                    fee = PROBE*probe + FEE*abs(sign)
                    if probe:
                        account.book(t, c, p, fee)
                        heappush(feedback, (f, t, y))

            raw = (p-y)**2
            if not trace:
                yield raw
            else:
                yield Step(raw, fee, p, y, c, sign, reason, shadow.n, len(account.open),
                           account.pending, account.balance+account.pending, rad,
                           vm.risk(p, a, b, fee) if active else 0., err, damage,
                           raw+fee-min((a-y)**2, (b-y)**2) if active else 0.)
        heappush(writes, (w, t, y, probe, c, record))


def losses(rows, model, arm):
    return [fmean(run(events, model, arm)) for _, events in rows]
