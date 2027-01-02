"""Alternative R97 calculations, given the shared split metadata and fitted heads."""
from collections import Counter
import numpy as np


def archive(d):
    # Compress nothing. Track every distinct family and all its subanswers.
    by_key = Counter()
    correct = Counter()
    for p, s, f, y in zip(d.h_people, d.h_subject, d.h_family, d.h_labels, strict=True):
        by_key[p, s, f] += 1
        correct[p, s, f] += int(y)
    return [(p, s, f, correct[p, s, f]/size) for (p, s, f), size in by_key.items()]


def rebuild(records, n, omit):
    bank = np.zeros(n, dtype=np.int64)
    counter = np.zeros((n, 2), dtype=int)
    success = np.zeros((n, 2))
    for p, s, f, frac in records:
        if f not in omit:
            counter[p, s] += 1
            success[p, s] += frac
            bank[p] += (1 if not s else 64) + int(2*frac)*(4096 if not s else 524288)
    return bank, np.column_stack(((success-counter/2)/(4+counter), counter/(4+counter)))


def design(z, p, s):
    direct = np.column_stack((np.ones(len(p)), z[p, s], z[p, s+2], z[p, 3-s], z[p, 1-s]))
    return np.stack((direct, direct*s[:, None]), axis=2).reshape(len(p), 10)


def sigmoid(a):
    return np.clip(1/(1+np.exp(-a)), .01, .99)


def store(x):
    return x.astype("e").astype("d")


def slot(values, fitted, u, y):
    location = fitted.mean(0)
    one = store((values-location)@u)
    return location[y]+u[y]*one


def age(z):
    return sum((z >= b).astype(int) for b in (-1.5, -.75, -.25, .25, .75, 1.5))


class Check:
    """Rebuild exact state, all design matrices, stationarity and sparse authorization."""
    def __init__(self, d):
        self.records = archive(d)
        self.last = None
        self.gradient, self.error = 0., 0.
        self.fits, self.targets, self.heads, self.axes = 0, 0, 0, 0

    def __call__(self, d, excluded, fam, fold, coeff, facts, test, out, action, bank):
        check = (d.folds[d.people] == fold)
        expected = check & (d.family == fam)
        if not np.array_equal(test, expected):
            raise ArithmeticError("held school or family")
        keep = ~check & ~np.isin(d.family, list(excluded))
        if self.last != frozenset(excluded):
            self.saved, self.z = rebuild(self.records, len(d.schools), excluded)
            self.last = frozenset(excluded)
            self.x = design(self.z, d.people, d.subject)
        if not np.array_equal(self.saved, bank):
            raise ArithmeticError("state serialization")
        count = np.bincount(d.people[keep], minlength=len(d.schools))
        mass = 1/count[d.people[keep]]
        pred = {}
        for a, b in coeff.items():
            x = self.x[keep, :len(b)]
            fit = x@b
            val = self.x[expected, :len(b)]@b
            if a == "ridge":
                fit = fit+.5
                pred[a] = np.clip(val+.5, .01, .99)
            else:
                fit = 1/(1+np.exp(-fit))
                pred[a] = sigmoid(val)
            grad = ((fit-d.labels[keep])*mass)@x
            grad[0] += b[0]*.01
            grad[1:] += 2*b[1:]
            self.gradient = max(self.gradient, float(np.max(abs(grad))))
            self.heads += 1
        if self.gradient > 1.e-8:
            raise ArithmeticError("invalid regression fit")
        b = coeff["full"]
        pred["word"] = pred["full"]
        s, who = d.subject[expected], d.people[expected]
        ids = np.flatnonzero(count)
        apply = lambda people: np.column_stack([
            design(self.z, people, np.full(len(people), i))@b for i in range(2)])
        train, query = apply(ids), apply(who)
        first = np.asarray(facts["axis"])
        if abs(first@first-1) > 1.e-12:
            raise ArithmeticError("unit direction")
        cen = train.mean(0)
        cov = (train-cen).T@(train-cen)
        if abs(first@cov@first-np.linalg.eigvalsh(cov)[-1]) > 1.e-9*max(1., np.trace(cov)):
            raise ArithmeticError("wrong leading direction")
        pred["head16"] = sigmoid(store(query[np.arange(len(s)), s]))
        coarse = slot(query, train, first, s)
        fine = coarse+np.where(s, first[0], -first[1])*store(
            (query[:, 1]-cen[1])*first[0]-(query[:, 0]-cen[0])*first[1])
        lower = np.column_stack([slot(train, train, first, i) for i in range(2)])
        err = (sigmoid(train)-sigmoid(lower))**2
        group = age(lower)
        table = np.empty((2, 7))
        for i in range(2):
            for j in range(7):
                hits = err[group[:, i] == j, i]
                table[i, j] = (sum(hits)+20*err[:, i].mean())/(20+len(hits))
        # Use ordered training values to verify the reported upper-quantile price.
        ranks = np.sort(table[np.arange(2), group].ravel())
        gate = ranks[int(np.ceil(.75*(len(ranks)-1)))]
        if not np.allclose(table, facts["table"], rtol=0, atol=1.e-13) or abs(
                gate-facts["threshold"]) > 1.e-13:
            raise ArithmeticError("wrong gate")
        # Preserve ties exactly by indexing the audited reported cells.
        allow = facts["table"][s, age(coarse)] > facts["threshold"]
        if not np.array_equal(allow, action):
            raise ArithmeticError("sparse authorization")
        pred.update(readout1=sigmoid(coarse), sparse=sigmoid(np.where(allow, fine, coarse)),
                    readout2=sigmoid(fine))
        # Verify input PCs via SVD when their active, positive eigenvalues are distinct.
        z = self.z[ids]
        loc = z.mean(axis=0)
        _, singular, directions = np.linalg.svd(z-loc, full_matrices=False)
        for r in (1, 2):
            if len(singular) <= r or np.min(-np.diff(singular[:r+1])) < 1.e-8:
                continue
            axes = directions[:r]
            approx = loc+store((self.z[who]-loc)@axes.T)@axes
            pred[f"energy{r}"] = sigmoid(design(approx, np.arange(len(s)), s)@b)
            self.axes += 1
        for key, z in pred.items():
            gap = float(abs(z-out[key][expected]).max())
            if not np.isfinite(gap) or gap > 1.e-10:
                raise ArithmeticError((key, gap))
            self.error = max(self.error, gap)
        self.fits += 1
        self.targets += int(expected.sum())

    def finish(self, d):
        if self.targets != len(d.labels) or self.heads != 5*self.fits:
            raise ArithmeticError("replay incomplete")
        return dict(fits=self.fits, events=self.targets, heads=self.heads,
                    verified_energy_axes=self.axes, max_error=self.error, max_gradient=self.gradient)
