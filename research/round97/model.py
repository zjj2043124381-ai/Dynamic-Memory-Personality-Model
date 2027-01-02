"""R97. In-domain, crossed transfer. All R75 responses are development data."""
import numpy as np

from research.round89 import model as source
from research.round92.permission import fit as regress


def collapse(d):
    """A write is one completed family. Half units preserve partial-credit averages."""
    keys, inverse = np.unique(np.stack([d.h_people, d.h_subject, d.h_family], 1),
                              axis=0, return_inverse=True)
    inverse = inverse.ravel()
    m = np.bincount(inverse)
    if np.max(m, initial=0) > 2 or not np.isin(d.h_labels, [0, 1]).all():
        raise ValueError("outside R75 history envelope")
    if not len(m):
        return np.empty((0, 4), dtype=np.int64)
    if (np.any(keys[:, 0] < 0) or np.any(keys[:, 0] >= len(d.schools))
            or not np.isin(keys[:, 1], [0, 1]).all()):
        raise ValueError("invalid keys")
    twice = 2*np.bincount(inverse, weights=d.h_labels)/m
    if np.any(twice != np.rint(twice)):
        raise ArithmeticError("inexact half units")
    return np.column_stack((keys, twice.astype(int)))


def pack(words):
    """Physical uint32, 6 count and 7 double-hit bits per subject."""
    if (words.ndim != 2 or words.shape[1] != 4 or not np.isfinite(words).all()
            or not np.array_equal(words, np.rint(words)) or np.any(words < 0)
            or np.any(words > 88) or np.any(words[:, :2].astype(np.int64).sum(axis=1) > 44)
            or np.any(words[:, 2:] > words[:, :2]*2)):
        raise ValueError("invalid family counters")
    v = words.astype(np.uint32)
    return v[:, 0] | (v[:, 1] << 6) | (v[:, 2] << 12) | (v[:, 3] << 19)


def unpack(stored):
    if stored.ndim != 1 or stored.dtype != np.uint32 or np.any(stored >> 26):
        raise ValueError("invalid word")
    v = np.column_stack((stored & 63, (stored >> 6) & 63,
                         (stored >> 12) & 127, (stored >> 19) & 127)).astype(np.int64)
    if not np.array_equal(stored, pack(v)):
        raise ArithmeticError("invalid inverse")
    return v


def summarize(records, n, omit):
    base = records[~np.isin(records[:, 2], sorted(omit))]
    i, s, family, score = base.T
    w = np.zeros((n, 4), dtype=np.int64)
    np.add.at(w, (i, s), 1)
    np.add.at(w, (i, s+2), score)
    return w


def state(words):
    n = words[:, :2]
    return np.column_stack(((words[:, 2:]*.5-.5*n)/(4+n), n/(4+n)))


def features(m, pupil, s):
    other = 1-s
    a, b, u, v = (m[pupil, j] for j in (s, other, 2+s, 2+other))
    return np.column_stack((np.ones(len(pupil)), s, a, a*s, u, u*s, v, v*s, b, b*s))


def reader(beta):
    """Two logits, rank <= 2 on four state coordinates, exactly."""
    b = np.asarray(beta)
    if b.shape != (10,):
        raise ValueError("unexpected dimensions")
    return (np.array([b[0], b[0]+b[1]]),
            np.array([[b[2], b[8], b[4], b[6]],
                      [b[8]+b[9], b[2]+b[3], b[6]+b[7], b[4]+b[5]]]))


def expit(v):
    return np.clip(.5+.5*np.tanh(v/2), .01, .99)


def pca(train, r):
    if not 0 < r <= train.shape[1] or len(train) == 0:
        raise ValueError("rank unsupported")
    center = train.mean(axis=0)
    x = train-center
    values, u = np.linalg.eigh(x.T@x)
    idx = np.argsort(-values, kind="stable")[:r]
    return center, u[:, idx], float(values[idx].sum()/max(1.e-16, values.sum()))


def projection(model, values):
    center, u, _ = model
    return center+quantized((values-center)@u)@u.T


def importance(teacher, coarse):
    """Rank the response channels using no labels or identities."""
    if teacher.shape != coarse.shape or teacher.shape[1] != 2:
        raise ValueError("bad readout")
    return (expit(teacher)-expit(coarse))**2


def bins(z):
    return np.searchsorted([-1.5, -.75, -.25, .25, .75, 1.5], z, side="right")


def fit_gate(train, low):
    """Train-only mean squared probability disagreement (not realized utility)."""
    groups = bins(low)
    risk = importance(train, low)
    result = np.zeros((2, 7))
    for s in (0, 1):
        count = np.bincount(groups[:, s], minlength=7)
        value = np.bincount(groups[:, s], weights=risk[:, s], minlength=7)
        result[s] = (value+20*risk[:, s].mean())/(count+20)
    # Equal visible pupil mass on the two possible subject readouts.
    # A tie at the boundary is resolved by abstention.
    threshold = float(np.quantile(result[np.arange(2), groups], .75, method="higher"))
    return result, threshold


def quantized(z):
    return z.astype(np.float16).astype(np.float64)


def compressed(fitted, query, index, subjects):
    """Store one or two half-precision scores, not the original training states."""
    mean, axes, share = pca(fitted, 1)
    u, v = axes[:, 0], np.array([-axes[1, 0], axes[0, 0]])
    train_a = quantized((fitted-mean)@u)
    low = mean+np.outer(train_a, u)
    table, threshold = fit_gate(fitted, low)
    first = ((query-mean)@u).astype(np.float16)
    second = ((query-mean)@v).astype(np.float16)
    tier1 = mean[subjects]+first[index].astype(float)*u[subjects]
    open_gate = table[subjects, bins(tier1)] > threshold
    tier2 = tier1.copy()
    tier2[open_gate] += second[index[open_gate]].astype(float)*v[subjects[open_gate]]
    both = tier1+second[index].astype(float)*v[subjects]
    return (expit(tier1), expit(tier2), expit(both), open_gate,
            dict(share=share, mean=mean, axis=u, threshold=threshold, table=table))


ARMS = ("constant", "own", "amount", "ridge", "full", "word", "head16",
        "energy1", "energy2", "readout1", "sparse", "readout2")


def predict(d, graph, purged, verify=None):
    """School by numeric-family exclusion. No held y is passed to estimators."""
    records = collapse(d)
    n = len(d.schools)
    first = np.zeros(len(d.labels), dtype=int)
    out = {a: np.full(len(d.labels), np.nan) for a in ARMS}
    lengths = np.zeros(len(d.labels), dtype=int)
    opened = np.zeros(len(d.labels), dtype=bool)
    novel = np.zeros(len(d.labels), dtype=bool)
    diag = []
    changes = 0
    packed, active_words = 0, 0
    for fam in np.unique(d.family):
        excluded = graph[fam] if purged else {fam}
        raw = summarize(records, n, excluded)
        bank = pack(raw)
        restore = unpack(bank)
        if not np.array_equal(raw, restore):
            raise ArithmeticError("roundtrip")
        packed += bank.nbytes
        changes += int(raw[:, :2].sum())
        z = state(raw)
        x = features(z, d.people, d.subject)
        for g in range(5):
            fit, test, _ = source.partition(d, g, int(fam), graph, purged)
            persons, s = d.people[test], d.subject[test]
            active = (d.folds[d.people] != g) & (d.family != fam)
            novel[test] = ~(np.isin(d.numeric[test], d.numeric[active]) &
                            np.isin(d.semantic[test], d.semantic[active]))
            count = np.bincount(d.people[fit], minlength=n)
            if np.any(count[persons]) or np.intersect1d(d.schools[count > 0], d.schools[persons]).size:
                raise ValueError("training pupil or school overlap")
            if purged and (np.intersect1d(d.numeric[fit], d.numeric[test]).size
                           or np.intersect1d(d.semantic[fit], d.semantic[test]).size):
                raise ValueError("key not purged")
            w = 1./count[d.people[fit]]
            first[test] += 1
            lengths[test] = raw[persons, :2].sum(axis=1)
            coeff = {}
            for a, k in (("constant", 2), ("own", 6), ("amount", 8), ("ridge", 10), ("full", 10)):
                beta = regress(x[fit, :k], d.labels[fit], w, logistic=a != "ridge")
                coeff[a] = beta
                v = x[test, :k]@beta
                out[a][test] = np.clip(.5+v, .01, .99) if a == "ridge" else expit(v)
            c, h = reader(beta)
            slots, index = np.unique(persons, return_inverse=True)
            active_words += len(slots)
            restored = state(restore[slots])
            eta = c+restored@h.T
            fitted = c+z[count > 0]@h.T
            picked = eta[index, s]
            out["word"][test] = expit(picked)
            out["head16"][test] = expit(eta.astype(np.float16)[index, s].astype(float))
            if not np.allclose(out["word"][test], out["full"][test], atol=1.e-12, rtol=0):
                raise ArithmeticError("wrong sufficient statistic")
            shares = []
            for rank in (1, 2):
                sv = pca(z[count > 0], rank)
                approx = projection(sv, restored)
                out[f"energy{rank}"][test] = expit(c[s]+(approx[index]*h[s]).sum(axis=1))
                shares.append(sv[-1])
            coarse, sparse, both, action, facts = compressed(fitted, eta, index, s)
            out["readout1"][test] = coarse
            out["readout2"][test] = both
            out["sparse"][test] = sparse
            opened[test] = action
            diag.append([*shares, facts["share"]])
            if verify is not None:
                verify(d, excluded, int(fam), g, coeff, facts, test, out, action, bank)
    if not np.all(first == 1) or any(not np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("incomplete forecast coverage")
    return out, lengths, opened, novel, dict(fits=len(diag), book_bytes=packed,
                                            forecast_person_views=active_words,
                                            family_updates=changes,
                                            mean_energy=np.mean(diag, axis=0).tolist())
