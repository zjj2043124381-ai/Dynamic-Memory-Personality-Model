"""Fit only the Brazilian sample. Never inspect the external outcomes here."""
from pathlib import Path
import sys

from dmpm.activation_cost import encode
from dmpm import signed_memory as m
from research.round50.source import read


def train(path):
    dev,groups = read(path,'dev')
    model = m.fit(groups)
    for a in m.ARMS:
        if m.fit(groups,a) != m.subset(model,a):
            raise ValueError('inconsistent single-arm training')
    return dict(status='PARTIAL', release='BLOCKED', development=dev, models={'1':model})


if __name__ == '__main__':
    with Path(sys.argv[2]).open('xb') as f:
        f.write(encode(train(sys.argv[1]))+b'\n')
