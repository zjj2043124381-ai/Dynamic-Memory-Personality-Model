"""Prepare disjoint rank slices, preserving the R39 onset and censoring rules."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory

from research.round39.source import prepare as rank
from research.round41.source import encode

# Zero-based half-open positions within each era.
SPLITS = {"fit": ("train", 0, 1600), "student": ("train", 1600, 3200),
          "router": ("train", 3200, 4800), "small": ("test", 5400, 5584),
          "late": ("replication", 5400, 7260)}


def prepare(archive, directory):
    with TemporaryDirectory() as td:
        path = Path(td)/"ranks"
        support = rank(archive, path, size=7260)
        if [support[k]["eligible"] for k in ("train", "test", "replication")] != [15192, 5584, 7260]:
            raise ValueError("unexpected cohort sizes")
        data = json.loads(path.read_bytes())["data"]
    out = Path(directory)
    out.mkdir(exist_ok=True)
    for name, (era, i, j) in SPLITS.items():
        h = data[era][i:j]
        if len(h) != j-i:
            raise ValueError("missing ranks")
        with (out/name).open("xb") as f:
            f.write(encode(h))
