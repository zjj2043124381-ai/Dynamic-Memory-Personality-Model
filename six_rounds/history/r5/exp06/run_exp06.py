"""R5 experiment 06. Environment and user drift with separated memory actions.

The policy only sees context, observations and its own memory state. True drift
labels are retained for post-hoc slicing and are never passed to a policy.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 20270105
N_USERS = 120
STEPS = 100
CALIBRATION = 30
READ_BUDGET = 12


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def logloss(p: float, y: int) -> float:
    p = min(1 - 1e-9, max(1e-9, p))
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def make_stream(rng: random.Random, env_shift: bool, user_shift: bool):
    """Generate a stream and retain drift labels only outside policy inputs."""
    users = []
    for uid in range(N_USERS):
        base = rng.uniform(-1.2, 1.2)
        e_change = rng.choice([-0.8, 0.8]) if env_shift else 0.0
        u_change = rng.choice([-1.0, 1.0]) if user_shift else 0.0
        rows = []
        for t in range(STEPS):
            # Context is noisy, but contains no true change labels.
            context = rng.gauss(0.0, 0.55)
            env = e_change if (env_shift and t >= STEPS // 2) else 0.0
            user = u_change if (user_shift and t >= STEPS // 2) else 0.0
            prob = sigmoid(base + env + user + 0.35 * context)
            y = 1 if rng.random() < prob else 0
            rows.append({"t": t, "context": context, "y": y,
                         "_env_shift": bool(env_shift and t >= STEPS // 2),
                         "_user_shift": bool(user_shift and t >= STEPS // 2)})
        users.append({"uid": uid, "rows": rows})
    return users


class DynamicPolicy:
    """Read/trust/write/recover state machine without oracle drift labels."""
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.memory = 0.5
        self.trust = 0.5
        self.active = True
        self.cooldown = 0
        self.recent = []
        self.reads = self.writes = self.recovers = 0
        self.suppressed = 0

    def predict(self, context: float) -> float:
        context_p = sigmoid(0.35 * context)
        if self.active and self.reads < READ_BUDGET:
            self.reads += 1
            return self.trust * self.memory + (1 - self.trust) * context_p
        self.suppressed += 1
        return context_p

    def observe(self, context: float, y: int):
        context_p = sigmoid(0.35 * context)
        residual = abs(y - context_p)
        self.recent.append(residual)
        if len(self.recent) > 6:
            self.recent.pop(0)
        # Trust/read decisions depend only on observable residuals.
        if len(self.recent) >= 3 and sum(self.recent[-3:]) / 3 > 0.58:
            self.trust = max(0.08, self.trust - 0.14)
            self.active = False
            self.cooldown = 2
        elif not self.active and self.cooldown > 0:
            self.cooldown -= 1
        elif not self.active and len(self.recent) >= 3 and sum(self.recent[-3:]) / 3 < 0.35:
            self.active = True
            self.trust = min(0.8, self.trust + 0.12)
            self.recovers += 1
        # Write only after stable, low-residual observations. This is not an oracle.
        if len(self.recent) >= 3 and sum(self.recent[-3:]) / 3 < 0.42:
            old = self.memory
            self.memory = 0.85 * old + 0.15 * (0.7 * y + 0.3 * context_p)
            if abs(self.memory - old) > 0.01:
                self.writes += 1


def run_arm(rows, arm: str, seed: int):
    rng = random.Random(seed)
    losses, test_losses = [], []
    reads = writes = recovers = suppressed = 0
    for user in rows:
        base_memory = sum(r["y"] for r in user["rows"][:CALIBRATION]) / CALIBRATION
        q = base_memory
        policy = DynamicPolicy(rng)
        policy.memory = base_memory
        for row in user["rows"]:
            t, c, y = row["t"], row["context"], row["y"]
            if arm == "no_memory":
                p = sigmoid(0.35 * c)
            elif arm == "full_read":
                reads += 1
                p = 0.5 * base_memory + 0.5 * sigmoid(0.35 * c)
            elif arm == "online_q":
                p = q
                if t >= CALIBRATION:
                    q += 0.12 * (y - q)
            else:
                p = policy.predict(c)
                if t >= CALIBRATION:
                    policy.observe(c, y)
            if t >= CALIBRATION:
                test_losses.append(logloss(p, y))
            else:
                losses.append(logloss(p, y))
        reads += policy.reads
        writes += policy.writes
        recovers += policy.recovers
        suppressed += policy.suppressed
    return {
        "test_logloss": sum(test_losses) / len(test_losses),
        "calibration_logloss": sum(losses) / len(losses),
        "reads": reads, "writes": writes, "recovers": recovers,
        "suppressed": suppressed,
    }


def run():
    conditions = []
    all_results = {}
    for env_shift, user_shift, label in [
        (False, False, "stable"), (True, False, "environment_change"),
        (False, True, "user_change"), (True, True, "both_changes")]:
        rows = make_stream(random.Random(SEED + len(conditions)), env_shift, user_shift)
        arms = {a: run_arm(rows, a, SEED + i) for i, a in enumerate(
            ["no_memory", "full_read", "online_q", "dynamic_separated"])}
        all_results[label] = {"env_shift": env_shift, "user_shift": user_shift,
                              "arms": arms}
        conditions.append(label)
    report = {
        "experiment": "r5_exp06_environment_user_factor",
        "seed": SEED, "n_users": N_USERS, "steps": STEPS,
        "calibration_steps": CALIBRATION, "read_budget": READ_BUDGET,
        "conditions": conditions, "results": all_results,
        "status": "PARTIAL", "evidence": "synthetic_only",
        "blockers": ["no_real_longitudinal_data", "no_causal_intervention",
                     "no_external_holdout", "drift_labels_posthoc_only"],
        "policy_observes": ["context", "outcome", "own_memory_state", "budget"],
        "policy_does_not_observe": ["env_shift", "user_shift", "truth_state"],
    }
    (OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    digest = hashlib.sha256((OUT / "results.json").read_bytes()).hexdigest()
    (OUT / "sha256.txt").write_text(digest + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
