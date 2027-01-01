"""R48 cost sensitivity: give all twelve policies the same query reuse adapter.

Keep each native implementation intact. In particular the new predictors
still pay for their internal lookup on the reduced set of unique topics.
"""
import sys

from . import cache, cost, unordered_cost as meter


def predict(history, arm, fit, *, trace=None):
    if arm == meter.GUARD or arm in meter.NEW:
        return cache._reuse(history, arm, fit, meter.predictor(arm), True, trace)
    return cache.predict(history, arm, fit, trace=trace)


def worker(folder, phase, arm, target):
    if phase not in meter.PHASES or (arm not in meter.ARMS and arm != meter.GUARD):
        raise ValueError("unsupported shared comparison")
    cost.worker(folder, phase, arm, target, predict=predict)


if __name__ == "__main__":
    worker(*sys.argv[1:])
