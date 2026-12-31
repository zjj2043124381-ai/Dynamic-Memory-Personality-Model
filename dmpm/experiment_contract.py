"""Frozen experiment-plan helpers for DMPM protocol checks.

This module describes an evaluation plan. It does not run a model or claim
that a condition has passed any scientific gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable

LAYERS = ("early", "change_point", "late", "recovery")


@dataclass(frozen=True)
class Condition:
    habit_flip: bool
    environment_flip: bool
    feedback_long: bool
    source_low: bool

    def key(self) -> tuple[bool, bool, bool, bool]:
        return (
            self.habit_flip,
            self.environment_flip,
            self.feedback_long,
            self.source_low,
        )


@dataclass(frozen=True)
class PlanRow:
    condition: Condition
    layer: str
    seed: int
    budget: int
    decision_time: int
    label_end: int
    train_event_roots: frozenset[str] = frozenset()
    eval_event_roots: frozenset[str] = frozenset()


def condition_grid() -> tuple[Condition, ...]:
    return tuple(Condition(*bits) for bits in product((False, True), repeat=4))


def make_plan(*, seed_start: int = 20270001, budget: int = 1) -> tuple[PlanRow, ...]:
    rows = []
    seed = seed_start
    for condition in condition_grid():
        for layer_index, layer in enumerate(LAYERS):
            rows.append(PlanRow(
                condition=condition,
                layer=layer,
                seed=seed,
                budget=budget,
                decision_time=layer_index,
                label_end=layer_index + 1,
            ))
            seed += 1
    return tuple(rows)


def validate_plan(rows: Iterable[PlanRow]) -> None:
    rows = tuple(rows)
    expected = {(condition.key(), layer)
                for condition in condition_grid() for layer in LAYERS}
    observed = {(row.condition.key(), row.layer) for row in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError("plan must contain exactly 16 conditions x 4 layers")
    if len({row.seed for row in rows}) != len(rows):
        raise ValueError("seeds must be unique")
    if len({row.budget for row in rows}) != 1:
        raise ValueError("budgets must be equal")
    if any(row.layer not in LAYERS for row in rows):
        raise ValueError("unknown time layer")
    if any(row.decision_time >= row.label_end for row in rows):
        raise ValueError("decision time must precede label end")
    if any(row.train_event_roots & row.eval_event_roots for row in rows):
        raise ValueError("train and evaluation event roots overlap")
