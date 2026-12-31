"""Canonical reproducibility metadata and failure gate."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

REQUIRED_FIELDS = (
    "code_sha", "runtime", "dependencies", "input_sha",
    "seed_ledger", "budget", "command", "result_sha",
)


def validate_record(record: Mapping[str, object]) -> None:
    missing = [field for field in REQUIRED_FIELDS
               if field not in record or record[field] in (None, "")]
    if missing:
        raise ValueError("missing reproducibility fields: " + ",".join(missing))


def canonical_record(record: Mapping[str, object]) -> str:
    validate_record(record)
    return json.dumps(dict(record), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def fingerprint(record: Mapping[str, object]) -> str:
    return hashlib.sha256(canonical_record(record).encode("utf-8")).hexdigest()
