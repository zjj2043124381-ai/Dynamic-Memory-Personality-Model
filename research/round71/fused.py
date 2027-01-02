"""R71 single-pass sparse implementation of the eight R68 arms.

PARTIAL / BLOCKED. This changes implementation, not the statistical policy.
R66 projection still checks source item IDs before discarding them. Preserve
same-alias response counts and successes. They are occurrences, NOT proof
of independent origins. No source identities are inferred from anonymous
features. Only the fit schools supply priors, offsets and regression slopes.

Retain the R66 order of *distinct* keys when adding residuals. Aggregating
floating point residuals in arrival order, multiplying by pre-rounded inverse
denominators or reassociating the two clipped estimates can change a prediction
and hence a later R68 debit. Keep the original exact admission function.

Charge compile_model once per frozen head, bind once per history, predict
once per arriving key. A memo is private to one pupil and contains only a
reference + offer pair. A settled move can be reused only after checking
the current allowance. Never carry a balance across pupils. The per-arm worker constructs every required head itself.
"""
from math import exp, fsum
from statistics import fmean
from typing import NamedTuple

from research.round66 import anonymous as m
from research.round67 import selective as s
from research.round68 import reserve as r


ARMS = r.ARMS
ANCHORS = r.ANCHORS
subset, split, prepare = r.subset, r.split, r.prepare
MEMO = 32
ZERO = (0, 0., False)
S0, S1, S2, S3, S4 = m.SHRINK


def _key(k):
    if len(k) != 4:
        raise ValueError("key width")
    a, b, c, d = k
    if (type(a) is not int or type(b) is not int or type(c) is not int or type(d) is not int
            or c != m.OOV or a < 0 or b < 0 or d < 0):
        raise ValueError("invalid projected key")
    return tuple(k)


def _counts(history):
    """Read the entire permitted prior wave once. No target keys required."""
    result = {}
    for k, y in history:
        key = _key(k)
        pair = result.get(key)
        if pair is None:
            result[key] = [1, m._binary(y)]
        else:
            pair[0] += 1
            pair[1] += m._binary(y)
    return result


def _broad(counts):
    out = {}
    for k,(n,h) in counts.items():
        a = out.setdefault(s._collapse(k), [0,0])
        a[0] += n
        a[1] += h
    return out


class State(NamedTuple):
    n: int
    pooled: float
    subject: dict
    domain: dict
    cognitive: dict
    exact: dict


def _roll(counts, prior, width):
    # Keep only the channels required by this arm. In particular the
    # low-cost pooled and subject arms need no exact residual dictionary.
    subjects, domains, cognitive, exact = {}, {}, {}, {}
    size = 0
    residual = 0.
    for k in sorted(counts):
        n, hits = counts[k]
        err = hits - n*prior.get(k,.5)
        size += n
        residual += err
        if width == 1:
            continue
        b = subjects.setdefault(k[0],[0,0.])
        b[0] += n
        b[1] += err
        if width == 2:
            continue
        b = domains.setdefault(k[:2],[0,0.])
        b[0] += n
        b[1] += err
        b = cognitive.setdefault(k[3],[0,0.])
        b[0] += n
        b[1] += err
        exact[k] = (n,err,n >= 2 and hits in (0,n))
    return State(size, residual/(size+S0), subjects, domains, cognitive, exact)


def _features(state, key, width):
    if width == 1:
        return (state.pooled,)
    n, e = state.subject.get(key[0],(0,0.))
    a = e/(n+S1)
    if width == 2:
        return state.pooled,a
    n, e = state.domain.get(key[:2],(0,0.))
    b = e/(n+S2)
    n, e = state.cognitive.get(key[3],(0,0.))
    c = e/(n+S3)
    n, e, _ = state.exact.get(key,ZERO)
    return state.pooled,a,b,c,e/(n+S4)


def _training(rows):
    """One raw pass. Per-key counts also include history-only pupils."""
    compact, aliases = [], {}
    for _, _, _, history, targets in rows:
        old = {aliases.setdefault(k,k):v for k,v in _counts(history).items()}
        items = []
        for raw, y in targets:
            k = _key(raw)
            items.append((aliases.setdefault(k,k),m._binary(y)))
        compact.append((old,items))
    return compact


def _head(compact, arm, *, release=False):
    import numpy as np
    by_key = {}
    for old, new in compact:
        for k,(n,h) in old.items():
            a = by_key.setdefault(k,[4,2])
            a[0] += n
            a[1] += h
        for k,_ in new:
            by_key.setdefault(k,[4,2])
    keys = sorted(by_key)
    index = {k:i for i,k in enumerate(keys)}
    prior = {k:by_key[k][1]/by_key[k][0] for k in keys}
    n = sum(len(new) for _,new in compact)
    if not n:
        raise ValueError("no eligible fit targets")
    width = m.READS[arm]
    ids = np.empty(n,dtype=int)
    x = np.empty((n,width),dtype=float)
    y = np.empty(n,dtype=int)
    weights = np.empty(n,dtype=float)
    i = 0
    for old, new in compact:
        if new:
            state = _roll(old,prior,width)
            weight = 1/len(new)
            for k,v in sorted(new):
                ids[i] = index[k]
                x[i] = _features(state,k,width)
                y[i] = v
                weights[i] = weight
                i += 1
    if release:
        # Release only the arm-local staging copy, never the input packet.
        compact.clear()
    base = list(prior.values())
    offset, beta = m._head(arm,ids,base,x,y,weights)
    return dict(arm=arm, keys=[list(k) for k in keys], prior=base,
                offset=offset, beta=beta, frozen=True)


def fit(data, arm=None):
    if arm is not None and arm not in ARMS:
        raise ValueError("unknown arm")
    compact = _training(m._packet(data,True)["rows"])
    heads = {}

    def train(name):
        source = name if name in ("logit","pooled","subject") else "memory"
        if source not in heads:
            heads[source] = _head(compact,source,release=arm is not None and arm != "mix_cap")
        result = dict(arm=name, fine=heads[source])
        if name == "mix_cap":
            collapsed = [(_broad(old),[(s._collapse(k),y) for k,y in new]) for old,new in compact]
            if arm is not None:
                compact.clear()
            result["coarse"] = _head(collapsed,"memory",release=True)
        return result

    return {a:train(a) for a in ARMS} if arm is None else train(arm)


class Compiled(NamedTuple):
    arm: str
    fine: m.Compiled
    coarse: m.Compiled | None
    lookup: dict


def compile_model(model, arm="reserve"):
    base = r.compile_model(model,arm)
    if arm == "subject":
        return Compiled(arm,base.core,None,{})
    return Compiled(arm,base.core.fine,base.core.coarse,base.core.lookup)


def _terms(state, key, beta):
    n, e = state.subject.get(key[0],(0,0.))
    a = (e/(n+S1))*beta[1]
    n, e = state.domain.get(key[:2],(0,0.))
    b = (e/(n+S2))*beta[2]
    n, e = state.cognitive.get(key[3],(0,0.))
    c = (e/(n+S3))*beta[3]
    n, e, agree = state.exact.get(key,ZERO)
    return (state.pooled*beta[0],a,b,c,(e/(n+S4))*beta[4]), agree


def _clip(x):
    return .99 if x > .99 else .01 if x < .01 else x


class Session:
    """Private per-pupil state. Rebind for a new history or model."""
    __slots__ = ("head","fine","coarse","memo","balance","limited","short")

    def __init__(self, history, compiled):
        self.head = compiled
        counts = _counts(history)
        self.fine = _roll(counts,compiled.fine.prior,len(compiled.fine.beta))
        self.short = self.fine.n <= s.SHORT
        self.coarse = None
        if compiled.coarse is not None and not self.short:
            self.coarse = _roll(_broad(counts),compiled.coarse.prior,5)
        self.memo = {}
        self.balance = r.BUDGET
        self.limited = compiled.arm in ("reserve","fixed")

    def _offer(self, key):
        head, state = self.head, self.fine
        arm, fine = head.arm, head.fine
        beta = fine.beta
        if arm == "pooled":
            q = _clip(fine.offsets.get(key,.5)+state.pooled*beta[0])
            return q,q
        if arm == "subject":
            n, e = state.subject.get(key[0],(0,0.))
            q = _clip(fine.offsets.get(key,.5)+fsum((state.pooled*beta[0],(e/(n+S1))*beta[1])))
            return q,q
        terms, agree = _terms(state,key,beta)
        if arm == "logit":
            raw = fine.offsets.get(key,0.)+fsum(terms)
            q = _clip(1/(1+exp(-min(25.,max(-25.,raw)))))
            return q,q
        offset = fine.offsets.get(key,.5)
        q = _clip(offset+fsum(terms))
        if arm == "memory" or self.short:
            return q,q
        if arm == "mix_cap":
            other = s._collapse(key)
            x,_ = _terms(self.coarse,other,head.coarse.beta)
            b = _clip(head.coarse.offsets.get(other,.5)+fsum(x))
            proposed = .5*(q+b)
        else:
            pair = head.lookup.get(key)
            if self.limited and pair is None:
                return q,q
            delta = 0. if pair is None else pair[1]
            # The omitted exact term must be excluded before rounding and
            # clipping. Subtracting it from the final probability is unsafe.
            proposed = (q if agree or terms[4] == 0 else _clip(offset+fsum(terms[:4]))) + delta
        return q,_clip(min(q+s.CAP,max(q-s.CAP,proposed)))

    def predict(self, raw_key):
        """Exactly one current visible key. No future length or responses."""
        key = _key(raw_key)
        pair = self.memo.get(key)
        if pair is None:
            pair = self._offer(key)
            if len(self.memo) < MEMO:
                self.memo[key] = pair
        if not self.limited:
            return pair[1]
        q, proposed = pair[0], pair[1]
        if not self.balance or q == proposed:
            return q
        fixed = self.head.arm == "fixed"
        if len(pair) == 4:
            # Reuse an exact debit for the same proposal only if affordable.
            # For a partial fixed move require the entire fixed allowance.
            if self.balance >= (pair[3] if pair[2] == proposed else r.FIXED):
                self.balance -= pair[3]
                return pair[2]
        before = self.balance
        p, self.balance = r.admit(q,proposed,before,fixed=fixed)
        if key in self.memo and (p == proposed or (fixed and before >= r.FIXED)):
            self.memo[key] = (q,proposed,p,before-self.balance)
        return p


def bind(history, compiled):
    return Session(history,compiled)


def forecasts(row, compiled):
    read = bind(row[3],compiled).predict
    for event in row[4]:
        yield read(event[0])


def losses(data, model, arm="reserve"):
    rows = m._packet(data,False)["rows"]
    compiled = compile_model(model,arm)
    return [fmean((p-m._binary(y[1]))**2
                  for p,y in zip(forecasts(row,compiled),row[4],strict=True))
            for row in rows]


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    worker(*sys.argv[1:],engine=sys.modules[__name__])
