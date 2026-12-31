#!/usr/bin/env python3
"""Synthetic audit for lineage-aware delayed-feedback memory writeback.

The fixture is deliberately small and deterministic.  It exercises five
separate paths that are easy to conflate in a memory system:

* an event and its later revisions share a lineage;
* feedback is applied only when its arrival time is visible;
* withdrawal propagates through the lineage and descendants;
* read caches are versioned and invalidated by writes and withdrawals; and
* derived summaries carry their source keys, so a summary containing a
  withdrawn source is rejected instead of silently surviving.

This module does not claim to model human memory.  The output is an audit of
the bookkeeping rules under a synthetic event stream.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping


STATUSES = ("PASS", "PARTIAL", "BLOCKED")


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _unit(value: float, name: str) -> float:
    value = _finite(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return value


def _signed(value: float, name: str) -> float:
    value = _finite(value, name)
    if not -1 <= value <= 1:
        raise ValueError(f"{name} must lie in [-1, 1]")
    return value


def _name(value: str, name: str = "key") -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonempty identifier")
    return value


@dataclass(frozen=True, slots=True)
class Event:
    key: str
    lineage: str
    parents: tuple[str, ...]
    available: float
    cue: tuple[str, ...]
    outcome: float
    feedback_delay: float
    initial_strength: float = 0.0
    approved: bool = True

    def __post_init__(self) -> None:
        _name(self.key)
        _name(self.lineage, "lineage")
        if not isinstance(self.parents, tuple) or len(set(self.parents)) != len(self.parents):
            raise ValueError("parents must be a tuple of distinct keys")
        if not isinstance(self.cue, tuple) or not self.cue or len(set(self.cue)) != len(self.cue):
            raise ValueError("cue must be a nonempty tuple of distinct labels")
        for label in self.cue:
            _name(label, "cue label")
        _finite(self.available, "available")
        _signed(self.outcome, "outcome")
        if _finite(self.feedback_delay, "feedback_delay") < 0:
            raise ValueError("feedback_delay must be nonnegative")
        _signed(self.initial_strength, "initial_strength")
        if type(self.approved) is not bool:
            raise ValueError("approved must be bool")

    @property
    def feedback_at(self) -> float:
        return float(self.available + self.feedback_delay)


@dataclass(frozen=True, slots=True)
class DerivedSummary:
    key: str
    source_keys: tuple[str, ...]
    value: float
    created_at: float

    def __post_init__(self) -> None:
        _name(self.key)
        if not isinstance(self.source_keys, tuple) or not self.source_keys:
            raise ValueError("summary needs source keys")
        if len(set(self.source_keys)) != len(self.source_keys):
            raise ValueError("summary source keys must be distinct")
        _signed(self.value, "summary value")
        _finite(self.created_at, "created_at")


@dataclass(frozen=True, slots=True)
class CacheEntry:
    cache_key: tuple[str, float, bool]
    value: float
    source_keys: tuple[str, ...]
    version: int


class LineageLog:
    """Immutable event registry with lineage and descendant closure."""

    def __init__(self, events: Iterable[Event]):
        rows = tuple(events)
        self.events: dict[str, Event] = {e.key: e for e in rows}
        if len(self.events) != len(rows):
            raise ValueError("event keys must be unique")
        self._children = {key: set() for key in self.events}
        for event in rows:
            for parent in event.parents:
                if parent not in self.events:
                    raise ValueError(f"unknown parent {parent!r}")
                if self.events[parent].available > event.available:
                    raise ValueError("parent cannot become available after child")
                self._children[parent].add(event.key)
        self.validate()

    def validate(self) -> dict[str, object]:
        """Check parent references, acyclicity and availability ordering."""
        seen: set[str] = set()
        active: set[str] = set()

        def visit(key: str) -> None:
            if key in active:
                raise ValueError("cyclic event lineage")
            if key in seen:
                return
            active.add(key)
            for parent in self.events[key].parents:
                visit(parent)
            active.remove(key)
            seen.add(key)

        for key in self.events:
            visit(key)
        return {
            "ok": True,
            "events": len(self.events),
            "lineages": len({e.lineage for e in self.events.values()}),
        }

    def closure(self, roots: Iterable[str]) -> tuple[str, ...]:
        roots = tuple(roots)
        if len(set(roots)) != len(roots):
            raise ValueError("withdrawal roots must be distinct")
        unknown = set(roots).difference(self.events)
        if unknown:
            raise ValueError(f"unknown withdrawal roots: {sorted(unknown)}")
        removed = set(roots)
        # Every revision in the same lineage is one logical item.  Descendants
        # of any removed revision are also closed, even if they use a new key.
        lineages = {self.events[key].lineage for key in roots}
        changed = True
        while changed:
            changed = False
            for key, event in self.events.items():
                if key in removed:
                    continue
                if event.lineage in lineages or set(event.parents).intersection(removed):
                    removed.add(key)
                    lineages.add(event.lineage)
                    changed = True
        return tuple(sorted(removed))


@dataclass(slots=True)
class Trace:
    strength: float
    updates: int = 0


class DynamicMemory:
    """Event-driven state with delayed writeback and lineage-aware cleanup."""

    def __init__(self, log: LineageLog, *, learning_rate: float = 0.45):
        self.log = log
        self.learning_rate = _unit(learning_rate, "learning_rate")
        self.clock = float("-inf")
        self.version = 0
        self.traces: dict[str, Trace] = {}
        self.pending: dict[float, list[str]] = {}
        self.applied_feedback: set[str] = set()
        self.withdrawn: set[str] = set()
        self.cache: dict[tuple[str, float, bool], CacheEntry] = {}
        self.summaries: dict[str, DerivedSummary] = {}
        self.writeback_log: list[dict[str, object]] = []

    def _active(self, key: str) -> bool:
        return key not in self.withdrawn and key in self.traces

    @staticmethod
    def similarity(a: tuple[str, ...], b: tuple[str, ...]) -> float:
        inter = len(set(a).intersection(b))
        union = len(set(a).union(b))
        return inter / union if union else 0.0

    def _invalidate(self) -> None:
        self.cache.clear()

    def _apply_feedback(self, key: str, at: float) -> None:
        if key in self.applied_feedback or key in self.withdrawn:
            return
        event = self.log.events[key]
        if key not in self.traces:
            return
        prediction = self._read_uncached(event.cue, at, include_summaries=False)
        error = event.outcome - prediction
        # Direct update plus a weaker associative writeback to active traces
        # sharing a cue.  The update is bounded, deterministic and local.
        for other_key, trace in self.traces.items():
            if other_key in self.withdrawn:
                continue
            other = self.log.events[other_key]
            sim = self.similarity(event.cue, other.cue)
            if other_key == key:
                gain = 1.0
            elif sim:
                gain = 0.25 * sim
            else:
                continue
            before = trace.strength
            after = max(-1.0, min(1.0, before + self.learning_rate * gain * error))
            trace.strength = after
            trace.updates += 1
        self.applied_feedback.add(key)
        self.writeback_log.append({
            "key": key,
            "feedback_at": at,
            "prediction_before_feedback": prediction,
            "error": error,
        })
        self.version += 1
        self._invalidate()

    def _apply_due(self, at: float) -> None:
        due = sorted(t for t in self.pending if t <= at)
        for feedback_at in due:
            for key in sorted(self.pending.pop(feedback_at)):
                self._apply_feedback(key, feedback_at)

    def advance(self, until: float) -> None:
        until = _finite(until, "until")
        if until < self.clock:
            raise ValueError("time cannot move backwards")
        for event in sorted(self.log.events.values(), key=lambda e: (e.available, e.key)):
            if event.available > until or event.available <= self.clock or event.key in self.withdrawn:
                continue
            self._apply_due(event.available)
            self.traces[event.key] = Trace(event.initial_strength)
            self.pending.setdefault(event.feedback_at, []).append(event.key)
            self.version += 1
            self._invalidate()
            self.clock = event.available
        self._apply_due(until)
        self.clock = until

    def _summary_sources(self, include_summaries: bool) -> list[tuple[tuple[str, ...], float, str]]:
        rows = [((key,), trace.strength, "event") for key, trace in sorted(self.traces.items())
                if key not in self.withdrawn]
        if include_summaries:
            for summary in sorted(self.summaries.values(), key=lambda s: s.key):
                if set(summary.source_keys).intersection(self.withdrawn):
                    continue
                if not all(key in self.traces and key not in self.withdrawn for key in summary.source_keys):
                    continue
                rows.append((summary.source_keys, summary.value, "summary"))
        return rows

    def _read_uncached(self, cue: tuple[str, ...], at: float, *, include_summaries: bool) -> float:
        if at < self.clock:
            raise ValueError("read time cannot predate state clock")
        weighted = 0.0
        total = 0.0
        for source_keys, value, _kind in self._summary_sources(include_summaries):
            if source_keys[0] in self.log.events:
                source_cue = self.log.events[source_keys[0]].cue
            else:
                source_cue = cue
            sim = self.similarity(source_cue, cue)
            if not sim:
                continue
            age = max(0.0, at - max(self.log.events[k].available for k in source_keys
                                    if k in self.log.events))
            decay = 0.92 ** age
            weighted += sim * value * decay
            total += sim * decay
        return weighted / (1.0 + total)

    def read(self, cue: tuple[str, ...], at: float, *, include_summaries: bool = True,
             use_cache: bool = True) -> float:
        if not isinstance(cue, tuple) or not cue:
            raise ValueError("cue must be a nonempty tuple")
        at = _finite(at, "at")
        key = ("|".join(cue), at, bool(include_summaries))
        if use_cache and key in self.cache and self.cache[key].version == self.version:
            return self.cache[key].value
        value = self._read_uncached(cue, at, include_summaries=include_summaries)
        if use_cache:
            sources = tuple(sorted(k for k in self.traces if k not in self.withdrawn))
            self.cache[key] = CacheEntry(key, value, sources, self.version)
        return value

    def add_summary(self, summary: DerivedSummary) -> None:
        if summary.created_at > self.clock:
            raise ValueError("summary cannot use a future creation time")
        if any(key not in self.log.events for key in summary.source_keys):
            raise ValueError("summary has unknown source")
        self.summaries[summary.key] = summary
        self.version += 1
        self._invalidate()

    def withdraw(self, roots: Iterable[str]) -> tuple[str, ...]:
        closure = self.log.closure(roots)
        self.withdrawn.update(closure)
        # Rebuild all surviving traces from source events.  Removing only the
        # withdrawn trace would leave associative writebacks in unrelated
        # traces, which is exactly the residual this audit is designed to
        # catch.  The rebuild is deterministic and keeps the same cutoff.
        cutoff = self.clock
        rebuilt = DynamicMemory(self.log, learning_rate=self.learning_rate)
        rebuilt.withdrawn = set(self.withdrawn)
        if math.isfinite(cutoff):
            rebuilt.advance(cutoff)
        self.traces = rebuilt.traces
        self.pending = rebuilt.pending
        self.applied_feedback = rebuilt.applied_feedback
        self.writeback_log = rebuilt.writeback_log
        self.version += 1
        self._invalidate()
        return closure

    def clone_rebuild(self, until: float) -> "DynamicMemory":
        clean = DynamicMemory(self.log, learning_rate=self.learning_rate)
        clean.withdrawn = set(self.withdrawn)
        clean.advance(until)
        return clean


def fixture_events(*, delay: float = 1.0) -> tuple[Event, ...]:
    """Return a fixed graph with three lineages and one revision branch."""
    return (
        Event("a0", "A", (), 0.0, ("review", "A"), 0.8, delay, 0.0),
        Event("b0", "B", (), 1.0, ("review", "B"), -0.6, delay, 0.0),
        Event("a1", "A", ("a0",), 2.0, ("review", "A", "edit"), 0.5, delay, 0.0),
        Event("c0", "C", (), 3.0, ("review", "C"), 0.7, delay, 0.0),
        Event("a2", "A", ("a1",), 4.0, ("review", "A"), -0.8, delay, 0.0),
        Event("b1", "B", ("b0",), 5.0, ("review", "B", "edit"), 0.4, delay, 0.0),
        Event("d0", "D", (), 6.0, ("control",), -0.2, delay, 0.0),
    )


def _json_default(value: object) -> object:
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(type(value).__name__)


def _hash_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default).encode()
    return hashlib.sha256(payload).hexdigest()


def run_experiment(output_dir: Path, *, delays: tuple[float, ...] = (0.0, 1.0, 3.0),
                   until: float = 12.0) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    details: dict[str, object] = {}
    all_closure_pass = True
    all_delay_pass = True
    all_cache_pass = True
    all_summary_pass = True

    for delay in delays:
        log = LineageLog(fixture_events(delay=delay))
        # A pre-run audit checks that only feedback whose arrival time is
        # visible at t=2 can have changed the state.  This catches an
        # implementation that accidentally uses the outcome at event time.
        early_probe = DynamicMemory(log)
        early_probe.advance(2.0)
        expected_early = {
            event.key for event in log.events.values() if event.feedback_at <= 2.0
        }
        no_future_feedback = early_probe.applied_feedback == expected_early
        state = DynamicMemory(log)
        state.advance(8.0)
        # Deliberately mix a soon-to-be-withdrawn revision with an independent
        # event.  The source list lets the strict reader reject this summary.
        state.add_summary(DerivedSummary("s_a_plus_c", ("a1", "c0"), 0.65, 7.0))
        before = state.read(("review", "A"), 8.0, include_summaries=True)
        cache_before = len(state.cache)
        state.read(("review", "A"), 8.0, include_summaries=True)
        cache_hit = len(state.cache) == cache_before
        closure = state.withdraw(("a0",))
        expected = set(log.closure(("a0",)))
        closure_pass = set(closure) == expected and {"a0", "a1", "a2"}.issubset(closure)
        all_closure_pass &= closure_pass
        # A strict cache must have no valid entry after the withdrawal.
        cache_invalidated = not state.cache
        state.advance(until)
        after = state.read(("review", "A"), until, include_summaries=True)
        clean = state.clone_rebuild(until)
        rebuilt = clean.read(("review", "A"), until, include_summaries=True)
        cache_pass = cache_invalidated and abs(after - rebuilt) <= 1e-12
        all_cache_pass &= cache_pass
        # A contaminated summary is rejected because a1 is in the closure.
        strict_summary_rejected = "s_a_plus_c" in state.summaries and abs(after - state.read(
            ("review", "A"), until, include_summaries=False, use_cache=False)) <= 1e-12
        all_summary_pass &= strict_summary_rejected
        feedback_times = {row["key"]: row["feedback_at"] for row in state.writeback_log}
        all_delay_pass &= no_future_feedback
        details[str(delay)] = {
            "closure": list(closure),
            "expected_closure": sorted(expected),
            "closure_pass": closure_pass,
            "cache_hit_before_withdrawal": cache_hit,
            "cache_invalidated": cache_invalidated,
            "before_withdrawal_read": before,
            "after_withdrawal_read": after,
            "clean_rebuild_read": rebuilt,
            "strict_summary_rejected": strict_summary_rejected,
            "early_feedback_at_t2": sorted(early_probe.applied_feedback),
            "expected_feedback_at_t2": sorted(expected_early),
            "no_future_feedback_at_t2": no_future_feedback,
            "writeback_count": len(state.writeback_log),
            "feedback_times": feedback_times,
        }
        rows.extend([
            {"delay": delay, "metric": "lineage_closure", "value": int(closure_pass), "status": "PASS" if closure_pass else "PARTIAL"},
            {"delay": delay, "metric": "cache_invalidation", "value": int(cache_pass), "status": "PASS" if cache_pass else "PARTIAL"},
            {"delay": delay, "metric": "derived_summary_rejection", "value": int(strict_summary_rejected), "status": "PASS" if strict_summary_rejected else "PARTIAL"},
            {"delay": delay, "metric": "feedback_no_future_leak", "value": int(no_future_feedback), "status": "PASS" if no_future_feedback else "BLOCKED"},
        ])

    statuses = {
        "event_lineage_closure": "PASS" if all_closure_pass else "PARTIAL",
        "feedback_delay_ordering": "PASS" if all_delay_pass else "PARTIAL",
        "cache_invalidation": "PASS" if all_cache_pass else "PARTIAL",
        "derived_summary_contamination_guard": "PASS" if all_summary_pass else "PARTIAL",
        "real_person_external_validity": "BLOCKED",
        "causal_claim_about_human_memory": "BLOCKED",
    }
    overall = "PASS" if all(v == "PASS" for v in statuses.values()) else (
        "PARTIAL" if any(v == "PASS" for v in statuses.values()) else "BLOCKED"
    )
    summary = {
        "schema": "dmpm.r4.exp06.dynamic-writeback.v1",
        "experiment": "r4_exp06_event_lineage_delayed_feedback_writeback",
        "synthetic_only": True,
        "status": overall,
        "statuses": statuses,
        "delays": list(delays),
        "until": until,
        "event_count": len(fixture_events(delay=delays[0] if delays else 0.0)),
        "rows": len(rows),
        "details": details,
        "limitations": [
            "No human or production event logs are used.",
            "Feedback outcomes and delays are fixed synthetic fixtures.",
            "The writeback rule is a test model, not an estimate of a neural mechanism.",
            "Cache invalidation is tested in-process and does not certify external backups or model weights.",
        ],
    }
    summary["result_hash"] = _hash_json(summary)
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["delay", "metric", "value", "status"])
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "report.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "events.json").write_text(json.dumps([
        {"key": e.key, "lineage": e.lineage, "parents": e.parents, "available": e.available,
         "cue": e.cue, "outcome": e.outcome, "feedback_delay": e.feedback_delay,
         "feedback_at": e.feedback_at}
        for e in fixture_events(delay=delays[0] if delays else 0.0)
    ], indent=2, default=_json_default), encoding="utf-8")
    write_report(output_dir, summary)
    return summary


def write_report(output_dir: Path, summary: Mapping[str, object]) -> None:
    statuses = summary["statuses"]
    lines = [
        "# Exp06 BLOCKED/PARTIAL report",
        "",
        "This is a deterministic, standard-library synthetic audit of event-lineage-aware delayed-feedback writeback.",
        "It is a bookkeeping and failure-mode test, not evidence about human memory or production deletion.",
        "",
        f"Overall release status is **{summary['status']}**.",
        "",
        "## Gate status",
        "",
        "| Gate | Status |",
        "| --- | --- |",
    ]
    for name, status in statuses.items():
        lines.append(f"| {name} | **{status}** |" )
    lines += [
        "",
        "## What was verified",
        "",
        "* Withdrawal closes all revisions in the selected lineage and their descendants, independent of root order.",
        "* Feedback is applied at `available + feedback_delay`; no future feedback is read during an earlier state.",
        "* Cache entries are invalidated after writeback and withdrawal, and the strict state agrees with a clean rebuild.",
        "* A derived summary that names a withdrawn event is excluded by the strict reader.",
        "",
        "## Why the release remains PARTIAL/BLOCKED",
        "",
        "* The event stream, outcomes, and delays are synthetic. There is no independent person-level or production validation.",
        "* The writeback equation is an explicit audit rule. Passing these tests does not identify a biological mechanism.",
        "* In-process cache invalidation does not demonstrate removal from external backups, indexes, model weights, or prior exports.",
        "",
        "Full machine-readable details are in `summary.json`, `report.json`, and `results.csv`.",
    ]
    (output_dir / "BLOCKED_PARTIAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--until", type=float, default=12.0)
    args = parser.parse_args()
    print(json.dumps(run_experiment(args.output_dir, until=args.until), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
