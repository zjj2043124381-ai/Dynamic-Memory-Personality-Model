"""Lock fit parameters using the pre-existing development packet only."""
import json
from pathlib import Path
import sys

from dmpm import course_memory as m
from dmpm.activation_cost import encode
from research.round50.source import read


def train(folder):
    meta,groups = read(folder,'dev')
    prior = json.loads((Path(__file__).parents[1]/'round52'/'lock.json').read_bytes())
    if meta != prior['development']:
        raise ValueError('unexpected development data')
    model = m.fit(groups)
    if model != {a:prior['models']['1'][a] for a in m.DIRECT}:
        raise ValueError('historical parameter drift')
    for arm in m.ARMS:
        if m.fit(groups,arm) != m.subset(model,arm):
            raise ValueError('refit mismatch')
    return dict(status='PARTIAL',release='BLOCKED',development=meta,models={'1':model})


if __name__=='__main__':
    with Path(sys.argv[2]).open('xb') as out:
        out.write(encode(train(sys.argv[1]))+b'\n')
