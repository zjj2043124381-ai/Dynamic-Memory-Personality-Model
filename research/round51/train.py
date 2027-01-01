"""Train once on the registered early accounts and expose aggregate checks."""
from pathlib import Path
import json
import sys

from dmpm.quota_memory import ARMS, fit, forecast
from .source import read


def train(dev):
    meta, groups = read(dev, 'dev')
    model = fit(groups)
    scores = {}
    for a in ARMS:
        losses = []
        for split, rows in groups:
            if split == 'cal':
                ps = forecast([x for x,_ in rows], model, a)
                losses.extend((p-y)**2 for p,(_,y) in zip(ps, rows, strict=True))
        scores[a] = sum(losses)/len(losses)
    return dict(status='PARTIAL', release='BLOCKED', development=meta,
                models={'1':model}, cal_brier=scores)


if __name__ == '__main__':
    with Path(sys.argv[2]).open('x', encoding='utf8', newline='\n') as f:
        json.dump(train(sys.argv[1]),f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
