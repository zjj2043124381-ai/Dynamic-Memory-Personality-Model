"""R40 chronological, account-disjoint input preparation."""
import json
from pathlib import Path
import tempfile

from dmpm.activation_cost import encode
from research.round39.source import prepare


def select(data):
    sizes = {"train": (0, 1600), "test": (2400, 5400), "replication": (2400, 5400)}
    result = {}
    for group, (i, j) in sizes.items():
        if len(data[group]) < j:
            raise ValueError("insufficient account ranks")
        result[group] = data[group][i:j]
    return dict(data=result)


def subset(source, dest):
    rows = json.loads(Path(source).read_bytes())
    output = select(rows["data"])
    with Path(dest).open("xb") as out:
        out.write(encode(output))


def build(archive, dest):
    with tempfile.TemporaryDirectory() as td:
        file = Path(td)/"ranked"
        prepare(archive, file, size=5400)
        subset(file, dest)
