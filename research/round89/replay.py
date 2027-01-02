"""R89 direct-control audit without importing model.py.

Equal-weighted observations within each numeric family, then per learner
mass one in the retained training targets. Same SAS join and graph.
"""
import numpy as np


def replay(d, edges, scores, strict):
    p, subject, fam = d.people, d.subject, d.family
    n = len(d.schools)
    hist = np.column_stack((d.h_people, d.h_subject, d.h_family))
    unique, inverse = np.unique(hist, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    averages = np.bincount(inverse, d.h_labels)/np.bincount(inverse)
    output = np.full((len(p), 3), np.nan)
    for focal in np.unique(fam):
        unavailable = edges[focal] if strict else {focal}
        blocked = np.isin(unique[:, 2], sorted(unavailable))
        who, channel, _ = unique[~blocked].T
        frequency = np.zeros((2, n))
        signal = np.zeros((2, n))
        np.add.at(frequency, (channel, who), 1.)
        np.add.at(signal, (channel, who), averages[~blocked]-.5)
        mass = frequency/(4+frequency)
        smoothed = signal/(4+frequency)
        rows = [np.ones(len(p)), subject]
        for term in (smoothed[subject, p], mass[subject, p],
                     mass[1-subject, p], smoothed[1-subject, p]):
            rows.extend([term, term*subject])
        basis = np.array(rows)
        mask = ~np.isin(fam, sorted(unavailable))
        for f in set(d.folds[p[fam == focal]]):
            outside = d.folds != f
            keep = outside[p] & mask
            use = (fam == focal) & (~outside[p])
            if set(d.schools[p[use]]) & set(d.schools[p[keep]]) or set(fam[keep]) & unavailable:
                raise ValueError("crossed leak")
            if strict:
                for aliases in (d.numeric, d.semantic):
                    if set(aliases[use]) & set(aliases[keep]):
                        raise ValueError("alias leak")
            totals = np.bincount(p[keep])
            root = 1./np.sqrt(totals[p[keep]])
            x = basis[:, keep]*root
            gram, rhs = x@x.T, x@((d.labels[keep]-.5)*root)
            gram[np.diag_indices(len(gram))] += [.01]+[2.]*(len(gram)-1)
            for j, dim in enumerate((6, 8, 10)):
                lower = np.linalg.cholesky(gram[:dim, :dim])
                coefficients = np.linalg.solve(lower.T, np.linalg.solve(lower, rhs[:dim]))
                output[use, j] = np.clip(.5+coefficients@basis[:dim, use], .01, .99)
    expected = np.stack([scores[k] for k in ("own", "amount", "direct")], axis=1)
    error = abs(output-expected)
    if not np.all(error < 1.e-10):
        raise ArithmeticError("secondary refit disagrees")
    return dict(comparisons=output.size, max_error=float(error.max()))
