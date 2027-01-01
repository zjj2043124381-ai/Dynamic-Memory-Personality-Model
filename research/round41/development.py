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


def cue_fit(folder):
    """Reconstruct the eight-feature development readout before rounding."""
    import numpy as np
    histories = list(decode((Path(folder)/"fit").read_bytes()))
    if len(histories) != 1600:
        raise ValueError("fit support")
    rows, y, weights = [], [], []
    for h in histories:
        positive, total, pos0, count0 = 1, 2, 1, 2
        last = f = .5
        for t, (a, b, c, e) in enumerate(h):
            if t >= 10:
                s = positive/total
                r = f-s
                for cue, wins, count, freq in ((0, a, b, pos0/count0),
                        (1, c, e, (positive-pos0+1)/(total-count0+2))):
                    if count:
                        rows.append((1., s, r, abs(r)*r, r*t/100, last-f, cue, freq-s))
                        weights.append(count/(b+e)/(len(h)-10)/len(histories))
                        y.append(wins/count)
            positive += a+c
            total += b+e
            pos0 += a
            count0 += b
            last = (a+c)/(b+e)
            f += .13*(last-f)
    x = np.array(rows)
    xt = x.T*np.array(weights)
    reg = .0001*np.eye(8)
    reg[0, 0] = 0.
    return np.linalg.solve(xt@x+reg, xt@np.array(y)).tolist()
