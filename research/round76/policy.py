"""R76. Synthetic source withdrawal and nonrefundable Brier ledgers.

No target labels enter the policy. Every prefix has three possible variants
of ONE registered source at a fixed key: absent, false and true. The same
public withdrawal occurs in all three, including absence. Counterfactual
shadow paths require a complete finite support and exogenous query clocks.
A shadow path is a simulation, never a second charge to a real person.
"""
from math import isfinite
from random import Random
from typing import NamedTuple

from research.round68 import reserve as r
from research.round71 import fused as f, lifecycle as life


B = r.BUDGET
DEV = tuple(range(76001, 76007))
FRESH = tuple(range(76071, 76091))
NONE, ZERO, ONE = range(3)
ARMS = ("spend", "fixed", "appointment", "personal", "repair", "common",
        "escrow", "renew", "refund")
K = life.KEYS[0]
VERSION = life.model("reserve")
HEAD = f.compile_model(VERSION)
SIZES = (0, 1, 2, 4, 8, 16, 32, 64)


class Case(NamedTuple):
    history: tuple           # exogenous public sources only
    prefix: tuple            # queries while the registered source can be read
    future: tuple            # matched queries after the first withdrawal
    reauthorize: int         # new independently observed bit, not the old bit
    labels: tuple            # never passed to quote or execute


class Input(NamedTuple):
    q: float
    offer: float
    public: bool             # public key in the R71 table
    epoch: int = 0           # public command count, not a forecast horizon


class Result(NamedTuple):
    cap: int
    p: float
    debit: int               # actual worst binary charge before the forecast
    balance: int             # available after any additional reservation
    paid: int                # cumulative worst charges, never rolled back


class Path(NamedTuple):
    prefix: tuple
    release: int             # balance after withdrawal, before next request
    future: tuple


def require(condition):
    if not condition:
        raise ValueError("invalid R76 ledger")


def lattice():
    """Enumerate five retained bits, old bit or absence and 0...4 reads."""
    for n in range(5):
        for bits in range(32):
            history = tuple((K, (bits >> j) & 1) for j in range(5))
            yield Case(history, (K,)*n, (K,)*8, 1, (0, 1)*4)


def panel(seed):
    """Eight matched long streams per seed. Only synthetic labels.

    Known keys interleaved with unsupported keys.
    Reauthorization in the middle quarter uses a COMMON fresh bit. The
    final quarter removes that version as well. No reactive user behavior.
    """
    require(type(seed) is int and seed in DEV + FRESH)
    for j, n in enumerate(SIZES):
        rng = Random(f"R76-input-{seed}-{j}")
        labels = Random(f"R76-outcome-{seed}-{j}")
        base = (2, 3, 5, 7, 15, 24)[(seed+j) % 6]
        history = tuple((K if h < 3 else rng.choice(life.KEYS), rng.randrange(2))
                        for h in range(base))

        def key():
            x = rng.randrange(8)
            return life.UNSEEN if x < 2 else K if x < 5 else rng.choice(life.KEYS)

        prefix = tuple(key() for _ in range(n))
        future = tuple(key() for _ in range(64))
        y = tuple(int(labels.randrange(10) < (7 if k[3] == 2 else 3)) for k in future)
        yield Case(history, prefix, future, rng.randrange(2), y)


def epochs(case):
    """Three query clocks after withdrawal, with independent reauthorization."""
    a, b = len(case.future)//2, 3*len(case.future)//4
    new = ((K, case.reauthorize),) + case.history
    return ((case.history, case.future[:a]), (new, case.future[a:b]),
            (case.history, case.future[b:]))


def before(case, branch):
    require(type(branch) is int and branch in (NONE, ZERO, ONE))
    return case.history if branch == NONE else ((K, branch-1),) + case.history


def offers(history, keys, epoch=0):
    session = f.bind(history, HEAD)
    return tuple(Input(*session._offer(k), k in life.KEYS, epoch) for k in keys)


def prepare(case):
    require(case.reauthorize in (0, 1) and len(case.future) >= 4)
    prefix = tuple(offers(before(case, i), case.prefix) for i in range(3))
    future = tuple(x for j, (h, keys) in enumerate(epochs(case), 1)
                   for x in offers(h, keys, j))
    return prefix, future


def _run(arm, rows, balance, paid, public_n, *, exposed):
    # 'exposed' describes a public phase, not which branch was realized.
    phase = 0 if exposed else 1
    for row in rows:
        require(type(row.epoch) is int and (row.epoch == 0 if exposed else
                1 <= row.epoch <= 3 and phase <= row.epoch <= phase+1))
        phase = row.epoch
        require(isfinite(row.q) and isfinite(row.offer) and type(row.public) is bool)
        if arm == "fixed":
            reserve = min(balance, B//4)
        elif arm == "appointment":
            # Schedule one eighth for each publicly recognized request.
            reserve = min(balance, B//8) if row.public else 0
        elif arm == "personal":
            # Decay more slowly for sparse immutable history. No secret
            # source count, target label, future length or outcome in this cap.
            divisor = 16 if public_n < 5 else 8
            reserve = (balance + divisor-1)//divisor if row.public else 0
        else:
            reserve = None
        if arm == "renew":
            # Public, monotonic revision permission. Close the previous
            # tranche irrevocably and expose only the current tranche.
            ceiling = (4-phase)*(B//4)
            balance = min(balance, ceiling)
            cap = balance - (ceiling-B//4)
        elif arm == "escrow" and exposed:
            cap = balance - B//2
        else:
            cap = balance if reserve is None else reserve
        p, left = r.admit(row.q, row.offer, cap)
        debit = cap-left
        balance -= debit if reserve is None else reserve
        paid += debit
        yield Result(cap, p, debit, balance, paid)


def end(rows):
    return (rows[-1].balance, rows[-1].paid) if rows else (B, 0)


def execute(arm, prefix, future, public_n):
    """Run three *paired experiments*, not a joint multi-tenant account.

    spend/repair/common/refund have identical prior decisions. Corrected
    policies may block unused headroom at withdrawal. Refund is intentionally
    illegal and is not a candidate. Count its violations, never hide them.
    """
    require(arm in ARMS and type(public_n) is int and public_n >= 0)
    require(len(prefix) == 3 and len(set(map(len, prefix))) == 1)
    paths = [tuple(_run(arm, x, B, 0, public_n, exposed=True)) for x in prefix]
    balances = [end(xs)[0] for xs in paths]
    out = []
    for past in paths:
        available, paid = end(past)
        if arm == "common":
            available = min(balances)
        elif arm == "repair":
            available = min(available, balances[NONE])
        elif arm == "refund":
            available = balances[NONE]
        elif arm == "escrow":
            available = B//2
        elif arm == "renew":
            available = 3*(B//4)
        tail = tuple(_run(arm, future, available, paid, public_n, exposed=False))
        out.append(Path(past, available, tail))
    return tuple(out)
