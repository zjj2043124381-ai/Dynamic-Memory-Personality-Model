"""Leakage-resistant split manifest helpers.

The manifest is a protocol artifact. It does not load data or train a model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Iterable

SPLITS = frozenset({"train", "calibration", "holdout"})


@dataclass(frozen=True)
class SplitRow:
    person_id: str
    event_root: str
    source_cluster: str
    paraphrase_cluster: str
    media: str
    event_time: float
    split: str

    def __post_init__(self) -> None:
        fields = (self.person_id, self.event_root, self.source_cluster,
                  self.paraphrase_cluster, self.media)
        if any(not isinstance(value, str) or not value for value in fields):
            raise ValueError("split identifiers must be non-empty strings")
        if self.split not in SPLITS:
            raise ValueError("unknown split")
        if not isinstance(self.event_time, (int, float)):
            raise ValueError("event_time must be numeric")


def canonical_manifest(rows: Iterable[SplitRow], *, seed: int) -> tuple[str, str]:
    rows = tuple(rows)
    validate_splits(rows)
    payload = {"seed": seed, "rows": [asdict(row) for row in sorted(
        rows, key=lambda row: (row.person_id, row.event_root,
                               row.source_cluster, row.paraphrase_cluster,
                               row.event_time)
    )]}
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_splits(rows: Iterable[SplitRow],
                    *, calibration_end: float | None = None) -> None:
    rows = tuple(rows)
    if not rows:
        raise ValueError("split manifest cannot be empty")
    seen = set()
    clusters: dict[tuple[str, str], str] = {}
    for row in rows:
        key = (row.person_id, row.event_root, row.event_time, row.media)
        if key in seen:
            raise ValueError("duplicate split row")
        seen.add(key)
        for cluster_name, cluster_value in (
            ("event_root", row.event_root),
            ("source_cluster", row.source_cluster),
            ("paraphrase_cluster", row.paraphrase_cluster),
        ):
            cluster_key = (cluster_name, cluster_value)
            old_split = clusters.setdefault(cluster_key, row.split)
            if old_split != row.split:
                raise ValueError(f"{cluster_name} crosses splits")
        if calibration_end is not None and row.split == "holdout":
            if row.event_time <= calibration_end:
                raise ValueError("holdout event is not later than calibration cutoff")
