"""Cross-implementation compatibility checks for the dynamic-memory core.

The model itself lives in :mod:`dmpm.plasticity`.  This module only defines a
small wire contract so a pure replay, a mutable event store, JSON, and a Rust
implementation can be compared without relying on Python object reprs or the
platform's float formatting.

The contract is intentionally conservative.  Event order is sorted by
``(available, key)`` before replay, and all numbers in a snapshot are encoded
as signed integers in units of ``10**12``.  A Rust implementation can therefore
produce the same bytes and SHA-256 digest using integer arithmetic.  The
unquantized strengths remain available for numerical tolerance checks.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from pathlib import Path
from typing import Iterable, Sequence

from .plasticity import Episode, Rule, State, Trace, replay


SCALE = 10**12
SCHEMA = "dmpm.compat.v1"


def _quantize(value: float) -> int:
    """Round a finite number to the wire scale without binary drift."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("wire values must be finite numbers")
    try:
        out = (Decimal(str(value)) * SCALE).to_integral_value(
            rounding=ROUND_HALF_EVEN
        )
    except (InvalidOperation, ValueError):
        raise ValueError("wire values must be finite numbers") from None
    if not out.is_finite():
        raise ValueError("wire values must be finite numbers")
    return int(out)


def _dequantize(value: int) -> float:
    if type(value) is not int:
        raise ValueError("wire quantized values must be integers")
    return value / SCALE


def _episode_dict(event: Episode) -> dict:
    if not isinstance(event, Episode):
        raise ValueError("expected Episode")
    return {
        "owner": event.owner,
        "key": event.key,
        "day_q": _quantize(event.day),
        "available_q": _quantize(event.available),
        "cues": list(event.cues),
        "value_q": _quantize(event.value),
        "initial_q": _quantize(event.initial),
    }


def _episode_from_dict(item: object) -> Episode:
    if not isinstance(item, dict):
        raise ValueError("event must be an object")
    required = {"owner", "key", "day_q", "available_q", "cues", "value_q", "initial_q"}
    if set(item) != required:
        raise ValueError("event fields do not match dmpm.compat.v1")
    cues = item["cues"]
    if not isinstance(cues, list) or any(not isinstance(x, str) for x in cues):
        raise ValueError("event cues must be a string list")
    return Episode(
        item["owner"],
        item["key"],
        _dequantize(item["day_q"]),
        _dequantize(item["available_q"]),
        tuple(cues),
        _dequantize(item["value_q"]),
        _dequantize(item["initial_q"]),
    )


def canonical_json(value: object) -> str:
    """Encode a contract value with deterministic UTF-8 JSON bytes."""
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def canonical_log(events: Iterable[Episode]) -> list[dict]:
    """Return the order-independent event representation used by replay."""
    rows = list(events)
    if any(not isinstance(event, Episode) for event in rows):
        raise ValueError("log must contain Episode objects")
    # A wire timestamp has only 1e-12 resolution.  If two distinct raw
    # timestamps collapse to the same integer, Python's raw replay may put
    # them in separate batches while another implementation sees one batch.
    # Refuse that ambiguous log at the serialization boundary instead of
    # emitting a hash that does not identify the replay it claims to represent.
    quantized_times: dict[tuple[str, int], float] = {}
    for event in rows:
        slot = (event.owner, _quantize(event.available))
        previous = quantized_times.get(slot)
        if previous is not None and previous != event.available:
            raise ValueError(
                "near-collision availability times require a higher-resolution "
                "ordering field"
            )
        quantized_times[slot] = event.available
    rows.sort(key=lambda event: (event.available, event.key))
    if len({(event.owner, event.key) for event in rows}) != len(rows):
        raise ValueError("log contains duplicate owner/key pairs")
    return [_episode_dict(event) for event in rows]


def log_hash(events: Iterable[Episode]) -> str:
    return digest({"schema": SCHEMA, "events": canonical_log(events)})


def canonical_replay(owner: str, log: Iterable[Episode], until: float,
                     rule: Rule = Rule(), *, excluded: Iterable[str] = ()) -> State:
    """Replay the quantized wire representation used by other runtimes.

    ``replay`` keeps Python's raw float timestamps.  This function first
    validates that no two distinct raw timestamps collide at wire precision,
    reconstructs events from the canonical integer fields, and then replays
    those events.  A caller that needs raw sub-picosecond ordering must use a
    different schema with an explicit ordering field and remains outside
    ``dmpm.compat.v1``.
    """
    rows = canonical_log(log)
    quantized_events = tuple(_episode_from_dict(row) for row in rows)
    quantized_until = _dequantize(_quantize(until))
    return replay(owner, quantized_events, quantized_until, rule, excluded=excluded)


def state_dict(state: State) -> dict:
    """Produce the stable, integer-quantized snapshot used on the wire."""
    if not isinstance(state, State):
        raise ValueError("expected State")
    traces = []
    for trace in state.traces:
        traces.append({"event": _episode_dict(trace.event), "strength_q": _quantize(trace.strength)})
    return {"schema": SCHEMA, "owner": state.owner, "traces": traces}


def state_hash(state: State) -> str:
    return digest(state_dict(state))


def state_to_json(state: State) -> str:
    return canonical_json(state_dict(state))


def state_from_json(payload: str | bytes) -> State:
    """Decode a snapshot and reject schema drift or unknown fields."""
    try:
        item = json.loads(payload)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid state JSON") from exc
    if not isinstance(item, dict) or set(item) != {"schema", "owner", "traces"}:
        raise ValueError("state fields do not match dmpm.compat.v1")
    if item["schema"] != SCHEMA or not isinstance(item["traces"], list):
        raise ValueError("unsupported state schema")
    traces = []
    seen = set()
    for row in item["traces"]:
        if not isinstance(row, dict) or set(row) != {"event", "strength_q"}:
            raise ValueError("trace fields do not match dmpm.compat.v1")
        event = _episode_from_dict(row["event"])
        if event.key in seen:
            raise ValueError("repeated source")
        seen.add(event.key)
        traces.append(Trace(event, _dequantize(row["strength_q"])))
    return State(item["owner"], tuple(traces))


@dataclass
class MutableStore:
    """A mutable log facade with the same batch semantics as pure replay.

    ``append`` only records an event.  ``snapshot`` sorts and replays the
    complete log, so arrival order cannot silently become a model parameter.
    This is deliberately slower than an in-place learner and is intended as a
    compatibility oracle for such implementations.
    """

    owner: str
    events: list[Episode]

    def __init__(self, owner: str, events: Iterable[Episode] = ()):
        self.owner = owner
        self.events = []
        for event in events:
            self.append(event)

    def append(self, event: Episode) -> None:
        if not isinstance(event, Episode) or event.owner != self.owner:
            raise ValueError("event owner does not match store")
        if any(old.key == event.key for old in self.events):
            raise ValueError("duplicate source")
        self.events.append(event)

    def append_batch(self, events: Iterable[Episode]) -> None:
        batch = list(events)
        if not batch:
            raise ValueError("batch must not be empty")
        if any(not isinstance(event, Episode) or event.owner != self.owner
               for event in batch):
            raise ValueError("event owner does not match store")
        if len({event.key for event in batch}) != len(batch):
            raise ValueError("duplicate source")
        old = list(self.events)
        try:
            for event in batch:
                self.append(event)
        except Exception:
            self.events = old
            raise

    def snapshot(self, until: float, rule: Rule = Rule(), *, excluded: Iterable[str] = ()) -> State:
        return replay(self.owner, tuple(self.events), until, rule, excluded=excluded)

    def wire_hash(self, until: float, rule: Rule = Rule(), *, excluded: Iterable[str] = ()) -> str:
        return state_hash(self.snapshot(until, rule, excluded=excluded))


def compatibility_fixture() -> tuple[Episode, ...]:
    """A tiny log with a simultaneous batch and one later event."""
    return (
        Episode("compat", "anchor", 0, 0, ("A",), 1, .9),
        Episode("compat", "bridge", 0, 0, ("A", "B"), 0, .2),
        Episode("compat", "first", 1, 1, ("B",), -1),
        Episode("compat", "second", 2, 2, ("B", "C"), 1),
    )


def compatibility_report() -> dict:
    """Compare the pure, mutable and JSON paths on the frozen fixture."""
    events = compatibility_fixture()
    rule = Rule()
    pure = replay("compat", reversed(events), 2, rule)
    mutable = MutableStore("compat", reversed(events)).snapshot(2, rule)
    encoded = state_to_json(pure)
    decoded = state_from_json(encoded)
    strengths = [
        abs(a.strength - b.strength)
        for a, b in zip(pure.traces, decoded.traces, strict=True)
    ]
    return {
        "schema": SCHEMA,
        "log_hash": log_hash(events),
        "pure_hash": state_hash(pure),
        "mutable_hash": state_hash(mutable),
        "json_hash": state_hash(decoded),
        "max_json_strength_error": max(strengths, default=0.0),
        "nll_probe": -sum(
            __import__("math").log(max(1e-15, pure.read(("B",), 2).probability))
            for _ in range(1)
        ),
    }


RUST_REFERENCE = r'''// dmpm.compat.v1 reference: quantized state hashing.
// `serde_json` can emit the object below with sorted keys and SHA-256 it.
// Numeric fields are integer *_q values in units of 10^-12.
const SCHEMA: &str = "dmpm.compat.v1";
'''


def write_rust_reference(path: str | Path) -> Path:
    """Write the language-neutral Rust contract comment for external tests."""
    target = Path(path)
    target.write_text(RUST_REFERENCE, encoding="utf-8", newline="\n")
    return target

