"""Pilot summaries and locked weights. Use only the 2013J packet."""
import json
import sys
from dmpm.dose_policy import ARMS, PROBES, forecast, fit
from .source import read


def train(root):
    meta, dev = read(root, 'dev')
    output = dict(status='PARTIAL', release='BLOCKED', development=meta, models={}, calibration={})
    for label in (1, 2):
        a = output['models'][str(label)] = fit(dev, label)
        total = {k: 0. for k in ARMS+PROBES}
        n = actions = 0
        for part, rows in dev:
            if part != 'cal':
                continue
            values = {k: forecast([r[0] for r in rows], a, k) for k in total}
            for j, row in enumerate(rows):
                if row[label] is not None:
                    n += 1
                    actions += values['global'][j] != values['selective'][j]
                    for k in total:
                        total[k] += (values[k][j]-row[label])**2
        output['calibration'][str(label)] = dict(n=n, actions=actions, scores={k: v/n for k, v in total.items()})
    return output


if __name__ == '__main__':
    print(json.dumps(train(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
