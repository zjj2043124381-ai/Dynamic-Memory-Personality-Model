"""Exploratory first-action suppression. Reuse signed state without acting on it."""
from statistics import fmean
import sys

from dmpm import stop_memory as engine
from dmpm.reset_memory import DOSE

VIRTUAL = {'shadow': 'agree', 'unfiltered': 'dynamic', 'invert': 'contrary'}
ARMS = tuple(VIRTUAL) + ('agree', 'dynamic', 'reset', 'base', 'half', 'logit', 'window', 'decay')


def subset(model, arm):
    return engine.subset(model, VIRTUAL.get(arm, arm))


def fit(data, arm):
    return engine.fit(data, VIRTUAL.get(arm, arm))


def stream(row, arm, model):
    """The first sign is computed and tracked, but not delivered or action-billed."""
    path = engine.stream(row, VIRTUAL.get(arm, arm), model)
    if arm in VIRTUAL:
        p, sign = path[0]
        path[0] = p-sign*DOSE, 0
    return path


def losses(rows, model, arm):
    scores = []
    for _, row in rows:
        predictions = stream(row, arm, model)
        observed = [(p-(y >= .5))**2 for (p, _), y in zip(predictions, row[1:], strict=True)
                    if y is not None]
        if observed:
            scores.append(fmean(observed))
    return scores


if __name__ == '__main__':
    from .cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
