"""R100. Separate cross-fit, gate, rank and Brier verification."""
from hashlib import sha256
import numpy as np

from research.round97 import replay as old


def section(d, fam, group, omit):
    eligible = sorted(set(d.family)-set(omit), key=lambda i: sha256(("r100|%d" % i).encode()).hexdigest())
    roles = {k: int(j % 3 == 0) for j, k in enumerate(eligible)}
    pattern = np.asarray([roles.get(j, -1) for j in range(max(d.family)+1)])[d.family]
    test = d.folds[d.people] == group
    calibrate = d.folds[d.people] == (group+1) % 5
    return [np.flatnonzero(mask) for mask in ((pattern == 0) & ~calibrate & ~test,
                                              (pattern == 1) & calibrate,
                                              (d.family == fam) & test)]


def aggregate(cells, metrics, w, maximum):
    n = np.bincount(cells, weights=w, minlength=maximum)
    sums = np.column_stack([np.bincount(cells, weights=v*w, minlength=maximum)
                            for v in metrics.T])
    smooth = 20*sums.sum(0)/n.sum()
    return (sums+smooth)/(20+n[:, None])


def calibration(s, first, second, outcome, vol, n, w, coeff):
    answer = first-second
    gain = (first-outcome)**2-(second-outcome)**2
    metrics = []
    for move in (answer < 0, answer > 0):
        wrong = move & (gain < 0)
        metrics.extend((move, wrong, np.where(move & ~wrong, gain, 0.),
                        np.where(wrong, -gain, 0.)))
    metrics.append(abs(answer))
    moment = np.column_stack(metrics)
    p = np.digitize(first, [.3, .45, .55, .7])
    side = 3*(vol <= 4)+(n >= 1).astype(int)+(n >= 5).astype(int)
    cols = np.column_stack((np.ones(len(s)), first*2-1, vol/(4.+vol), n/(4.+n)))
    z = np.column_stack((cols, s[:, None]*cols))
    grad = ((z@coeff-gain)*w)@z+coeff*np.array([.01]+[2.]*7)
    if np.max(abs(grad)) > 1.e-9:
        raise ArithmeticError("linear utility")
    bad = (first-(1-outcome))**2-(second-(1-outcome))**2
    flipped = []
    for move in (answer < 0, answer > 0):
        flipped.extend((move, move & (bad < 0), move*bad.clip(min=0), move*(-bad).clip(min=0)))
    reversed_stats = np.column_stack(flipped+[abs(answer)])
    return dict(both=aggregate(30*s+6*p+side, moment, w, 60),
                inverted=aggregate(30*s+6*p+side, reversed_stats, w, 60),
                trace=aggregate(s*5+p, moment, w, 10),
                volume=aggregate(s*6+side, moment, w, 12))


def decision(s, p, vol, other, params, tickets):
    k = np.digitize(p, [.3, .45, .55, .7])+5*s
    v = np.digitize(other, [1, 5])+3*(vol <= 4)
    idx = k*6+v
    x = np.column_stack((np.ones(len(s)), 2*p-1, vol/(4.+vol), other/(4.+other)))
    z = np.column_stack((x, s[:, None]*x))
    def utility(m, penalty=1.25):
        return (m[:, 2]+m[:, 6])-penalty*(m[:, 3]+m[:, 7])
    joint = params["both"][idx]
    ranking = dict(lottery=np.zeros(len(s)), residual=joint[:, 8], linear=z@params["linear"],
                   trace=utility(params["trace"][k]), volume=utility(params["volume"][6*s+v]),
                   joint=utility(joint), inverted=utility(params["inverted"][idx]),
                   gain=utility(joint, 1.))
    result = {}
    for name, score in ranking.items():
        a = np.zeros(len(s), bool)
        for t in (0, 1):
            ids = np.flatnonzero(s == t)
            chosen = sorted(ids, key=lambda i: (-score[i], tickets[i]))[:len(ids)//5]
            a[chosen] = True
        result[name] = a
    return result


class Check:
    def __init__(self, d):
        self.rows = old.archive(d)
        self.error = self.residual = 0.
        self.last = None
        self.models = self.cases = self.heads = self.selections = 0

    def equal(self, reference, actual):
        gap = float(np.max(abs(reference-actual)))
        if not np.isfinite(gap) or gap > 1.e-10:
            raise ArithmeticError(("independent replay", gap))
        self.error = max(self.error, gap)

    def __call__(self, d, graph, fam, g, purge, beta, axis, train, cal, test,
                 learned, tie, predictions, selected, winner):
        omit = graph[fam] if purge else {fam}
        if frozenset(omit) != self.last:
            self.last = frozenset(omit)
            bank, self.z = old.rebuild(self.rows, len(d.schools), omit)
            self.volume = np.column_stack((bank % 64, bank//64 % 64))
            self.x = old.design(self.z, d.people, d.subject)
        parts = section(d, fam, g, omit)
        if any(not np.array_equal(u, v) for u, v in zip(parts, (train, cal, test), strict=True)):
            raise ArithmeticError("role check")
        fit_people = d.people[train]
        mass = 1./np.bincount(fit_people)[fit_people]
        both = np.concatenate((cal, test))
        people, subject = d.people[both], d.subject[both]
        val = {}
        for name, b in beta.items():
            x = self.x[train, :len(b)]
            z = x@b
            p = z+.5 if name == "ridge" else .5+.5*np.tanh(z/2)
            val_z = self.x[both, :len(b)]@b
            val[name] = np.clip(val_z+.5, .01, .99) if name == "ridge" else old.sigmoid(val_z)
            grad = ((p-d.labels[train])*mass)@x+np.r_[.01*b[0], 2*b[1:]]
            self.residual = max(self.residual, float(abs(grad).max()))
            self.heads += 1
        if self.residual > 1.e-8:
            raise ArithmeticError("predictor stationarity")
        people_fit = np.unique(fit_people)
        def views(ids):
            return np.column_stack([old.design(self.z, ids, np.full(len(ids), i))@beta["full"]
                                    for i in range(2)])
        etas = views(people_fit)
        mu = etas.mean(0)
        cov = (etas-mu).T@(etas-mu)
        if abs(axis@axis-1) > 1.e-12 or abs(axis@cov@axis-np.linalg.eigvalsh(cov)[-1]) > (
                1.e-9*max(1., float(np.trace(cov)))):
            raise ArithmeticError("principal direction")
        logits = views(people)
        pairing = np.array([-axis[1], axis[0]])
        low = old.slot(logits, etas, axis, subject)
        high = low+pairing[subject]*old.store((logits-mu)@pairing)
        val["stop"], val["all"] = old.sigmoid(low), old.sigmoid(high)
        val["head16"] = old.sigmoid(old.store(logits[np.arange(len(both)), subject]))
        held = slice(len(cal), None)
        pilot = slice(len(cal))
        w = 1./np.bincount(d.people[cal])[d.people[cal]]
        own = self.volume[people, subject]
        rest = self.volume[people, 1-subject]
        for name, answer in val.items():
            self.equal(answer[held], predictions[name][test])
        best = min(("own", "amount", "ridge", "full"),
                   key=lambda arm: w@((val[arm][pilot]-d.labels[cal])**2))
        if best != winner:
            raise ArithmeticError("selected static")
        self.equal(val[best][held], predictions["selected"][test])
        metrics = calibration(subject[pilot], val["stop"][pilot], val["all"][pilot],
                              d.labels[cal], own[pilot], rest[pilot], w, learned["linear"])
        for name in metrics:
            self.equal(metrics[name], learned[name])
        # Rank the verified cells at their original precision so ties remain exact.
        masks = decision(subject[held], val["stop"][held], own[held], rest[held], learned, tie[test])
        for k, take in masks.items():
            if not np.array_equal(take, selected[k][test]):
                raise ArithmeticError("permission mismatch")
            self.equal(np.where(take, val["all"][held], val["stop"][held]), predictions[k][test])
            self.selections += int(take.sum())
        self.models += 1
        self.cases += len(test)

    def report(self, d):
        if len(d.labels) != self.cases or self.heads != 4*self.models:
            raise ArithmeticError("missing folds")
        return dict(cells=self.models, checked_heads=self.heads, events=self.cases,
                    total_reads_all_gates=self.selections, max_error=self.error,
                    max_gradient=self.residual)
