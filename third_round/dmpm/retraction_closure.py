"""Deterministic multi-layer withdrawal closure fixture.

This module is a self-contained protocol fixture.  It does not read a corpus,
fit a model, or contact a service.  A source event is represented in eight
layers and every descendant is invalidated when that source is withdrawn.
The evidence status (``PASS``, ``PARTIAL`` or ``BLOCKED``) is kept separate
from the lifecycle state (``ACTIVE`` or ``WITHDRAWN``).  This distinction is
intentional.  A withdrawn partial artifact remains partial evidence, and a
blocked training artifact never turns into a pass merely because it was
removed.

The fixture is useful as a replay oracle for other implementations.  It uses
stable keys and SHA-256 hashes, so the same event batch can be replayed in any
arrival order.  ``run_rounds`` exercises zero, one, three and ten source
withdrawals by default.  The number is a count of source rounds, not a claim
about a real data set.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from typing import Iterable, Mapping, Sequence


LAYERS: tuple[str, ...] = (
    "raw", "event", "embedding", "index", "derived", "cache", "snapshot", "training"
)
# Kept separate from LAYERS for compatibility with the original eight-layer
# fixture. Stress fixtures opt into this stateful-agent channel.
TOOL_PLAN_LAYER = "tool_plan"
SUPPORTED_LAYERS: tuple[str, ...] = LAYERS + (TOOL_PLAN_LAYER,)
EVIDENCE_STATUSES: tuple[str, ...] = ("PASS", "PARTIAL", "BLOCKED")
LIFECYCLE_STATES: tuple[str, ...] = ("ACTIVE", "WITHDRAWN")
SCHEMA = "dmpm.retraction-closure.v1"
DEFAULT_ROUNDS: tuple[int, ...] = (0, 1, 3, 10)


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _code_sha() -> str:
    """Hash this implementation when the source file is available."""
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except OSError:
        return "UNAVAILABLE"


def _identifier(value: str, label: str = "identifier") -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


@dataclass(frozen=True, slots=True)
class LayerRecord:
    """One immutable artifact in the withdrawal dependency graph.

    ``parents`` are record keys, while ``parent_hashes`` bind the same parent
    identities to the record.  ``derivation_hash`` covers the layer, key,
    version, round and parent hashes.  A record can therefore be checked
    without retaining the payload that produced it.
    """

    key: str
    layer: str
    round: int
    parents: tuple[str, ...] = ()
    version: int = 1
    valid_from: int = 0
    valid_to: int | None = None
    feedback_delay: int = 0
    source_hash: str = ""
    parent_hashes: tuple[str, ...] = ()
    derivation_hash: str = ""
    evidence_status: str = "PASS"
    status_reason: str = ""
    superseded: bool = False

    def __post_init__(self) -> None:
        _identifier(self.key, "key")
        if self.layer not in SUPPORTED_LAYERS:
            raise ValueError(f"unknown layer {self.layer!r}")
        if type(self.round) is not int or self.round < 0:
            raise ValueError("round must be a nonnegative integer")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be a positive integer")
        if type(self.valid_from) is not int or self.valid_from < 0:
            raise ValueError("valid_from must be a nonnegative integer")
        if self.valid_to is not None and (
            type(self.valid_to) is not int or self.valid_to < self.valid_from
        ):
            raise ValueError("valid_to must be after valid_from")
        if type(self.feedback_delay) is not int or self.feedback_delay < 0:
            raise ValueError("feedback_delay must be a nonnegative integer")
        if self.evidence_status not in EVIDENCE_STATUSES:
            raise ValueError("unknown evidence status")
        parents = tuple(self.parents)
        if len(set(parents)) != len(parents) or any(
            not isinstance(parent, str) or not parent for parent in parents
        ):
            raise ValueError("parents must be distinct nonempty keys")
        object.__setattr__(self, "parents", parents)
        parent_hashes = tuple(self.parent_hashes)
        if parent_hashes and len(parent_hashes) != len(parents):
            raise ValueError("parent hashes must align with parents")
        object.__setattr__(self, "parent_hashes", parent_hashes)
        if not self.status_reason:
            object.__setattr__(self, "status_reason", "complete evidence"
                               if self.evidence_status == "PASS"
                               else "evidence coverage is incomplete")

    def identity(self) -> dict:
        """Fields that define the immutable record identity."""
        return {
            "key": self.key,
            "layer": self.layer,
            "round": self.round,
            "version": self.version,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "feedback_delay": self.feedback_delay,
            "source_hash": self.source_hash,
            "parents": list(self.parents),
            "parent_hashes": list(self.parent_hashes),
            "evidence_status": self.evidence_status,
            "status_reason": self.status_reason,
            "superseded": self.superseded,
        }

    def expected_derivation_hash(self) -> str:
        return _hash({
            "schema": SCHEMA,
            "key": self.key,
            "layer": self.layer,
            "round": self.round,
            "version": self.version,
            "parents": list(self.parent_hashes),
        })

    def as_dict(self, *, state: str = "ACTIVE") -> dict:
        if state not in LIFECYCLE_STATES:
            raise ValueError("unknown lifecycle state")
        return {**self.identity(), "derivation_hash": self.derivation_hash,
                "state": state, "withdrawn": state == "WITHDRAWN"}


@dataclass(frozen=True, slots=True)
class ClosureResult:
    """Result of one idempotent withdrawal batch."""

    requested: tuple[str, ...]
    closure: tuple[str, ...]
    newly_withdrawn: tuple[str, ...]
    already_withdrawn: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(self.newly_withdrawn)


class RetractionFixture:
    """Immutable records plus an order-independent withdrawal ledger."""

    def __init__(self, records: Iterable[LayerRecord], roots: Iterable[str]):
        records = tuple(records)
        by_key: dict[str, LayerRecord] = {}
        for record in records:
            if not isinstance(record, LayerRecord):
                raise TypeError("records must contain LayerRecord objects")
            if record.key in by_key:
                raise ValueError(f"duplicate record key {record.key}")
            by_key[record.key] = record
        roots = tuple(roots)
        if len(set(roots)) != len(roots) or any(root not in by_key for root in roots):
            raise ValueError("roots must be distinct record keys")
        self._records = by_key
        self._roots = tuple(sorted(roots))
        self._children: dict[str, set[str]] = {key: set() for key in by_key}
        for record in records:
            for parent in record.parents:
                if parent in by_key:
                    self._children[parent].add(record.key)
        self._withdrawn: set[str] = set()

    @property
    def records(self) -> tuple[LayerRecord, ...]:
        return tuple(self._records[key] for key in sorted(self._records))

    @property
    def roots(self) -> tuple[str, ...]:
        return self._roots

    def root_for_round(self, round_no: int) -> str:
        """Return the raw source root for one fixture round."""
        if type(round_no) is not int or round_no < 0:
            raise ValueError("round must be a nonnegative integer")
        key = f"raw:{round_no}"
        if key not in self._records or key not in self._roots:
            raise KeyError(f"unknown fixture round {round_no}")
        return key

    @property
    def withdrawn(self) -> tuple[str, ...]:
        return tuple(sorted(self._withdrawn))

    def record(self, key: str) -> LayerRecord:
        try:
            return self._records[key]
        except KeyError:
            raise KeyError(f"unknown record {key!r}") from None

    def descendants(self, roots: Iterable[str]) -> tuple[str, ...]:
        """Compute a transitive descendant closure without mutating the ledger."""
        roots = tuple(roots)
        if isinstance(roots, (str, bytes)):
            raise ValueError("roots must be an iterable of keys")
        unknown = sorted(set(roots) - self._records.keys())
        if unknown:
            raise KeyError(f"unknown withdrawal root(s): {unknown}")
        seen = set(roots)
        todo = list(roots)
        while todo:
            parent = todo.pop()
            for child in sorted(self._children[parent]):
                if child not in seen:
                    seen.add(child)
                    todo.append(child)
        return tuple(sorted(seen))

    def withdraw(self, roots: Iterable[str]) -> ClosureResult:
        """Withdraw roots and all descendants. Repeating a batch is a no-op."""
        requested = tuple(sorted(set(roots)))
        if isinstance(roots, (str, bytes)):
            raise ValueError("withdraw a collection of keys")
        closure = self.descendants(requested)
        new = tuple(key for key in closure if key not in self._withdrawn)
        old = tuple(key for key in closure if key in self._withdrawn)
        self._withdrawn.update(closure)
        return ClosureResult(requested, closure, new, old)

    def withdraw_rounds(self, count: int) -> ClosureResult:
        """Withdraw the first ``count`` source rounds in fixture order."""
        if type(count) is not int or not 0 <= count <= len(self._roots):
            raise ValueError("withdrawal count outside fixture range")
        return self.withdraw(self._roots[:count])

    def state(self, key: str) -> str:
        self.record(key)
        return "WITHDRAWN" if key in self._withdrawn else "ACTIVE"

    def active(self, key: str) -> bool:
        return self.state(key) == "ACTIVE"

    def status_counts(self, *, active_only: bool = False) -> dict[str, dict[str, int]]:
        """Count evidence statuses by layer, retaining PARTIAL/BLOCKED labels."""
        out = {layer: {status: 0 for status in EVIDENCE_STATUSES}
               for layer in self._layer_names()}
        for record in self.records:
            if active_only and not self.active(record.key):
                continue
            out[record.layer][record.evidence_status] += 1
        return out

    def _layer_names(self) -> tuple[str, ...]:
        """Return base layers plus any opt-in stress channels in stable order."""
        present = {record.layer for record in self.records}
        return tuple(layer for layer in SUPPORTED_LAYERS if layer in present)

    def layer_summary(self) -> dict[str, dict]:
        layer_names = self._layer_names()
        total = {layer: 0 for layer in layer_names}
        withdrawn = {layer: 0 for layer in layer_names}
        for record in self.records:
            total[record.layer] += 1
            withdrawn[record.layer] += int(not self.active(record.key))
        all_status = self.status_counts()
        active_status = self.status_counts(active_only=True)
        return {
            layer: {
                "total": total[layer],
                "active": total[layer] - withdrawn[layer],
                "withdrawn": withdrawn[layer],
                "status": all_status[layer],
                "active_status": active_status[layer],
            }
            for layer in layer_names
        }

    def validate(self) -> dict:
        """Check hashes and dependency references without hiding partial evidence."""
        missing_parents: list[str] = []
        bad_hashes: list[str] = []
        status_violations: list[str] = []
        for record in self.records:
            if record.derivation_hash != record.expected_derivation_hash():
                bad_hashes.append(record.key)
            if len(record.parent_hashes) != len(record.parents):
                bad_hashes.append(record.key)
            for parent in record.parents:
                if parent not in self._records:
                    missing_parents.append(f"{record.key}->{parent}")
            for parent, parent_hash in zip(record.parents, record.parent_hashes, strict=False):
                if parent in self._records and parent_hash != self._records[parent].derivation_hash:
                    bad_hashes.append(record.key)
            if record.evidence_status not in EVIDENCE_STATUSES:
                status_violations.append(record.key)
        return {
            "ok": not (missing_parents or bad_hashes or status_violations),
            "missing_parents": sorted(missing_parents),
            "bad_hashes": sorted(set(bad_hashes)),
            "status_violations": sorted(status_violations),
        }

    def report(self) -> dict:
        """Return a deterministic audit report including evidence statuses."""
        layers = self.layer_summary()
        validation = self.validate()
        if not validation["ok"]:
            overall_status = "BLOCKED"
        elif any(row["status"]["BLOCKED"] for row in layers.values()):
            overall_status = "BLOCKED"
        elif any(row["status"]["PARTIAL"] for row in layers.values()):
            overall_status = "PARTIAL"
        else:
            overall_status = "PASS"
        input_hash = _hash([record.as_dict() for record in self.records])
        payload = {
            "schema": SCHEMA,
            "roots": list(self.roots),
            "withdrawn": list(self.withdrawn),
            "layers": layers,
            "validation": validation,
            "status": overall_status,
            "status_policy": "evidence status is retained after withdrawal",
            "provenance": {
                "code_sha": _code_sha(),
                "runtime": {"python": platform.python_version()},
                "dependency_lock": "stdlib-only",
                "input_hash": input_hash,
                "command": "python -B -m dmpm.retraction_closure",
                "seed_ledger": {"seed": 0, "source": "deterministic synthetic keys"},
                "budget_ledger": {"records": len(self._records), "random_draws": 0},
                "lineage": {"source": "synthetic", "event_roots": list(self.roots)},
            },
        }
        payload["result_hash"] = _hash(payload)
        return payload

    def snapshot(self) -> dict:
        """Serialize all records and lifecycle state in stable key order."""
        return {
            "schema": SCHEMA,
            "roots": list(self.roots),
            "records": [record.as_dict(state=self.state(record.key)) for record in self.records],
            "withdrawn": list(self.withdrawn),
        }


def _record(key: str, layer: str, round_no: int, parents: Sequence[LayerRecord],
            *, status: str = "PASS", reason: str = "", superseded: bool = False) -> LayerRecord:
    parent_keys = tuple(parent.key for parent in parents)
    parent_hashes = tuple(parent.derivation_hash for parent in parents)
    source_hash = _hash({"schema": SCHEMA, "key": key, "round": round_no, "layer": layer})
    provisional = LayerRecord(
        key=key, layer=layer, round=round_no, parents=parent_keys,
        version=1, valid_from=round_no, valid_to=None,
        feedback_delay=round_no % 3, source_hash=source_hash,
        parent_hashes=parent_hashes, evidence_status=status,
        status_reason=reason, superseded=superseded,
    )
    return LayerRecord(**{**provisional.identity(),
                          "derivation_hash": provisional.expected_derivation_hash()})


def build_fixture(rounds: int = 10, *, include_tool_plan: bool = False) -> RetractionFixture:
    """Build a ten-round, eight-layer synthetic dependency graph.

    The derived layer carries a rolling dependency on the previous round.
    Consequently, withdrawing an early event invalidates later derived,
    cache, snapshot and training state, while later raw/event/index inputs may
    remain active. When ``include_tool_plan`` is true, a tool-plan artifact is
    inserted between cache and snapshot. Round 9 deliberately retains PARTIAL
    and BLOCKED evidence labels to exercise the release gate.
    """
    if type(rounds) is not int or not 1 <= rounds <= 10:
        raise ValueError("rounds must be an integer from 1 through 10")
    rows: list[LayerRecord] = []
    previous_derived: LayerRecord | None = None
    roots: list[str] = []
    for r in range(rounds):
        raw = _record(f"raw:{r}", "raw", r, ())
        event = _record(f"event:{r}", "event", r, (raw,), superseded=(r == 8))
        embedding = _record(f"embedding:{r}", "embedding", r, (event,))
        index = _record(f"index:{r}", "index", r, (embedding,))
        derived_parents = (index,) if previous_derived is None else (index, previous_derived)
        derived = _record(f"derived:{r}", "derived", r, derived_parents)
        cache = _record(f"cache:{r}", "cache", r, (derived,))
        if include_tool_plan:
            tool_plan = _record(f"tool_plan:{r}", TOOL_PLAN_LAYER, r, (cache,),
                                status="PARTIAL" if r == 9 else "PASS",
                                reason="tool execution trace is incomplete" if r == 9 else "")
            snapshot_parent = tool_plan
        else:
            tool_plan = None
            snapshot_parent = cache
        snapshot = _record(f"snapshot:{r}", "snapshot", r, (snapshot_parent,),
                           status="PARTIAL" if r == 9 else "PASS",
                           reason="late source coverage remains unresolved" if r == 9 else "")
        training = _record(f"training:{r}", "training", r, (snapshot,),
                           status="BLOCKED" if r == 9 else "PASS",
                           reason="holdout labels are unavailable for the partial snapshot"
                           if r == 9 else "")
        rows.extend((raw, event, embedding, index, derived, cache,
                     *((tool_plan,) if tool_plan is not None else ()),
                     snapshot, training))
        roots.append(raw.key)
        previous_derived = derived
    return RetractionFixture(rows, roots)


def build_stress_fixture(rounds: int = 10) -> RetractionFixture:
    """Build the stateful-agent fixture with explicit tool-plan artifacts."""
    return build_fixture(rounds, include_tool_plan=True)


def run_rounds(round_counts: Iterable[int] = DEFAULT_ROUNDS, *, total_rounds: int = 10,
               include_tool_plan: bool = False) -> dict:
    """Run 0/1/3/10 withdrawal counts and idempotence/order checks.

    A count ``n`` withdraws the first ``n`` source roots in a fresh fixture.
    The returned ``runs`` therefore compare independent ledgers and cannot
    accidentally carry a previous withdrawal into a later condition.
    """
    counts = tuple(round_counts)
    if len(set(counts)) != len(counts):
        raise ValueError("round counts must be distinct")
    fixture_by_count: dict[int, dict] = {}
    for count in counts:
        if type(count) is not int or count < 0 or count > total_rounds:
            raise ValueError("withdrawal count outside fixture range")
        fixture = build_fixture(total_rounds, include_tool_plan=include_tool_plan)
        roots = fixture.roots[:count]
        first = fixture.withdraw(roots)
        before_repeat = fixture.report()
        repeated = fixture.withdraw(roots)
        after_repeat = fixture.report()
        if before_repeat["result_hash"] != after_repeat["result_hash"]:
            raise AssertionError("withdrawal is not idempotent")

        reverse = build_fixture(total_rounds, include_tool_plan=include_tool_plan)
        reverse_result = reverse.withdraw(tuple(reversed(roots)))
        if fixture.report()["withdrawn"] != reverse.report()["withdrawn"]:
            raise AssertionError("withdrawal order changes closure")
        run_row = {
            "requested_count": count,
            "requested_roots": list(roots),
            "first_newly_withdrawn": list(first.newly_withdrawn),
            "repeat_newly_withdrawn": list(repeated.newly_withdrawn),
            "repeat_already_withdrawn": list(repeated.already_withdrawn),
            "order_invariant": fixture.report()["withdrawn"] == reverse.report()["withdrawn"]
            and first.closure == reverse_result.closure,
            "idempotent": before_repeat["result_hash"] == after_repeat["result_hash"],
            "report": fixture.report(),
        }
        if include_tool_plan:
            layers = run_row["report"]["layers"]
            run_row["channel_summary"] = {
                channel: {
                    "total": layers[channel]["total"],
                    "withdrawn": layers[channel]["withdrawn"],
                    "active": layers[channel]["active"],
                }
                for channel in ("derived", "cache", TOOL_PLAN_LAYER, "snapshot", "training")
            }
        fixture_by_count[count] = run_row
    run_statuses = [value["report"]["status"] for value in fixture_by_count.values()]
    if "BLOCKED" in run_statuses:
        overall_status = "BLOCKED"
    elif "PARTIAL" in run_statuses:
        overall_status = "PARTIAL"
    else:
        overall_status = "PASS"
    return {
        "schema": SCHEMA,
        "round_counts": list(counts),
        "runs": {str(key): value for key, value in fixture_by_count.items()},
        "status": overall_status,
        "provenance": (next(iter(fixture_by_count.values()))["report"]["provenance"]
                        if fixture_by_count else {
                            "code_sha": _code_sha(),
                            "runtime": {"python": platform.python_version()},
                            "dependency_lock": "stdlib-only",
                            "command": "python -B -m dmpm.retraction_closure",
                            "seed_ledger": {"seed": 0, "source": "deterministic synthetic keys"},
                            "budget_ledger": {"records": 0, "random_draws": 0},
                            "lineage": {"source": "synthetic", "event_roots": []},
                        }),
        "release_gate": "PARTIAL/BLOCKED are retained and never promoted",
    }


def run_stress_rounds(round_counts: Iterable[int] = DEFAULT_ROUNDS, *,
                      total_rounds: int = 10) -> dict:
    """Run the 0/1/3/10 matrix with the explicit tool-plan channel."""
    return run_rounds(round_counts, total_rounds=total_rounds,
                      include_tool_plan=True)


def main() -> None:
    print(json.dumps(run_stress_rounds(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
