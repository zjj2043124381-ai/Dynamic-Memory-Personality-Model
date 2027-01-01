"""Recreate the historical calibration fit and the R41 development grid."""
from pathlib import Path

from .source import decode


def expand(history):
    return [[(0, 1)]*a+[(0, 0)]*(b-a)+[(1, 1)]*c+[(1, 0)]*(d-c)
            for a, b, c, d in history]


def fit40(folder):
    from dmpm.matched_exit import fit
    h = decode((Path(folder)/"fit").read_bytes())
    return fit([expand(x) for x in h])


def grid(folder):
    import numpy as np
    histories = list(decode((Path(folder)/"fit").read_bytes()))
    if len(histories) != 1600:
        raise ValueError("historical ranks")
    for alpha in (.08, .13, .18, .22, .30, .40):
        rows, y, w = [], [], []
        for h in histories:
            positive, count, f, last = 1, 2, .5, .5
            for t, (a, b, c, e) in enumerate(h):
                s = positive/count
                r = f-s
                target = (a+c)/(b+e)
                if t >= 10:
                    rows.append((1., s, r, abs(r)*r, r*t/100, last-f))
                    y.append(target)
                    w.append(1/(len(h)-10))
                f += alpha*(target-f)
                last = target
                positive += a+c
                count += b+e
        for width in (3, 5, 6):
            x = np.array(rows)[:, :width]
            wt = np.array(w)/len(histories)
            xt = x.T*wt
            reg = np.eye(width)*.0001
            reg[0, 0] = 0.
            co = np.linalg.solve(xt@x+reg, xt@np.array(y))
            yield (alpha, width, co.tolist(), float(wt@((x@co-y)**2)))
