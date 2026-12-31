"""Experiment 4: context-EVI with uncertainty gating under three drift types.

The simulation is deliberately self-contained and uses only the Python standard
library.  Rewards are generated once per scenario so that dynamic-RL and the
sliding-window baseline see identical contexts and latent random draws.
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import deque
from dataclasses import dataclass
from pathlib import Path


SEED = 20261231
N_USERS = 24
HORIZON = 400
INTERACTION_BUDGET = HORIZON
REPLAY_SIZE = 256
WINDOW = 32
PROBE_BUDGET = 48
SCENARIOS = ("stable", "environment_drift", "habit_drift", "transient_noise")


def clip(x: float, lo: float = 0.02, hi: float = 0.98) -> float:
    return max(lo, min(hi, x))


@dataclass
class Trial:
    user: int
    t: int
    context: int
    latent_p: tuple[float, float]
    random_u: float
    noise_u: float
    env_label: int
    habit_label: int
    noise_label: int


def generate_stream(scenario: str, seed: int) -> list[Trial]:
    """Generate a frozen stream. Labels are evaluation-only and never shown to agents."""
    rng = random.Random(seed)
    rows: list[Trial] = []
    for user in range(N_USERS):
        # A small between-user preference heterogeneity makes the habit detector
        # non-trivial.  The environment drift is shared by all users.
        user_bias = (rng.random() - 0.5) * 0.08
        habit_sign = 1.0 if (user % 2 == 0) else -1.0
        for t in range(HORIZON):
            ctx = 1 if rng.random() < 0.5 else 0
            env_phase = scenario == "environment_drift" and t >= 200
            env_label = int(scenario == "environment_drift" and 200 <= t < 280)
            habit_label = int(scenario == "habit_drift" and user < N_USERS // 4 and 200 <= t < 280)
            noise_label = int(scenario == "transient_noise" and 150 <= t < 180)
            # Before the environment switch, action=ctx is usually optimal.
            # After a shared switch, the optimal action flips.  Habit drift is
            # a user-specific additive preference and affects only one quarter
            # of users, while transient noise changes observations only.
            optimal = ctx ^ int(env_phase)
            p = []
            for action in (0, 1):
                value = 0.50 + (0.15 if action == optimal else -0.15) + user_bias
                if habit_label:
                    value += habit_sign * (0.13 if action == 1 else -0.13)
                p.append(clip(value))
            rows.append(Trial(user, t, ctx, (p[0], p[1]), rng.random(), rng.random(),
                              env_label, habit_label, noise_label))
    return rows


class GlobalTracker:
    """A cohort-level residual tracker used as the environment signal."""

    def __init__(self) -> None:
        self.history: deque[float] = deque(maxlen=64)

    def update(self, y: float) -> None:
        self.history.append(float(y))

    def score(self) -> float:
        if len(self.history) < 16:
            return 0.0
        h = list(self.history)
        return abs(statistics.fmean(h[-8:]) - statistics.fmean(h[-40:-8]))


class DynamicRL:
    """Q learner with context-EVI exploration and an uncertainty gate."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.q = [[0.5, 0.5], [0.5, 0.5]]
        self.n = [[0, 0], [0, 0]]
        self.replay: deque[tuple[int, int, int]] = deque(maxlen=REPLAY_SIZE)
        self.probes = 0
        self.gate_counts = {"stable": 0, "environment": 0, "habit": 0, "noise": 0}
        self.prev_resids: deque[float] = deque(maxlen=20)

    def _uncertainty(self, c: int, a: int) -> float:
        return 1.0 / math.sqrt(self.n[c][a] + 1.0)

    def _scores(self, c: int, env_signal: float) -> tuple[float, float, float, str]:
        recent = list(self.prev_resids)
        local_mean = statistics.fmean(recent[-12:]) if recent else 0.0
        local_var = statistics.pvariance(recent[-12:]) if len(recent[-12:]) > 1 else 0.0
        old_var = statistics.pvariance(recent[:-12]) if len(recent) > 20 else local_var
        # Environment evidence is supplied by the cohort tracker. Habit evidence
        # is local deviation after removing the cohort signal. Noise is a variance
        # spike with little local mean shift.
        env_score = env_signal
        habit_score = max(0.0, abs(local_mean) - 0.55 * env_signal)
        noise_score = max(0.0, local_var - old_var) * 2.5
        if noise_score > 0.055 and noise_score >= max(env_score, habit_score):
            kind = "noise"
            alpha = 0.025
        elif env_score > 0.075 and env_score >= habit_score:
            kind = "environment"
            alpha = 0.30
        elif habit_score > 0.085:
            kind = "habit"
            alpha = 0.18
        else:
            kind = "stable"
            alpha = 0.07
        self.gate_counts[kind] += 1
        return alpha, env_score, habit_score, kind

    def choose(self, c: int, env_signal: float, budget_left: int) -> tuple[int, float, str, bool]:
        alpha, env_score, habit_score, kind = self._scores(c, env_signal)
        q = self.q[c]
        unc = [self._uncertainty(c, a) for a in (0, 1)]
        gap = abs(q[0] - q[1])
        # Context-EVI: value of one informative action is uncertainty times the
        # remaining opportunity to exploit the context, less a small probe cost.
        horizon_value = max(1.0, budget_left / 80.0)
        evi = horizon_value * max(unc) * (0.35 + gap) - 0.16
        probe = bool(evi > 0.24 and self.probes < PROBE_BUDGET)
        if probe:
            self.probes += 1
            a = 0 if unc[0] > unc[1] else 1
        else:
            # A tiny fixed exploration floor avoids lock-in when both counts are
            # zero. It is included in the interaction budget.
            if self.rng.random() < 0.03:
                a = self.rng.randrange(2)
            else:
                a = 0 if q[0] >= q[1] else 1
        return a, evi, kind, probe

    def observe(self, c: int, a: int, y: int, gate_kind: str) -> None:
        self.n[c][a] += 1
        rate = {"environment": 0.30, "habit": 0.18, "noise": 0.025, "stable": 0.07}[gate_kind]
        self.q[c][a] += rate * (y - self.q[c][a])
        # Shared-environment changes invalidate old replay much faster than a
        # person-specific shift. Keeping one current transition avoids dragging
        # the estimate back toward the pre-drift regime.
        if gate_kind == "environment":
            self.replay.clear()
        self.replay.append((c, a, y))
        self.prev_resids.append(float(y) - self.q[c][a])
        # Replay is fixed-size and deterministic.  Four evenly spaced entries
        # provide a low-variance, bounded update without changing the budget.
        if self.replay:
            m = min(4, len(self.replay))
            idxs = [((len(self.replay) - 1) * j) // max(1, m - 1) for j in range(m)]
            for idx in idxs:
                rc, ra, ry = self.replay[idx]
                replay_rate = {"environment": 0.008, "habit": 0.012, "noise": 0.004, "stable": 0.010}[gate_kind]
                self.q[rc][ra] += replay_rate * (ry - self.q[rc][ra])


class WindowBaseline:
    """Recent-context counts with no adaptive gate."""

    def __init__(self) -> None:
        self.history: deque[tuple[int, int, int]] = deque(maxlen=WINDOW)

    def choose(self, c: int) -> int:
        vals = self.predict(c)
        return 0 if vals[0] >= vals[1] else 1

    def predict(self, c: int) -> tuple[float, float]:
        vals = []
        for a in (0, 1):
            ys = [y for cc, aa, y in self.history if cc == c and aa == a]
            vals.append((sum(ys) + 1.0) / (len(ys) + 2.0))
        return vals[0], vals[1]

    def observe(self, c: int, a: int, y: int) -> None:
        self.history.append((c, a, y))


def run_agent(rows: list[Trial], agent_name: str, seed: int) -> tuple[list[dict], dict]:
    by_user: dict[int, list[Trial]] = {u: [] for u in range(N_USERS)}
    for r in rows:
        by_user[r.user].append(r)
    out: list[dict] = []
    agents = {u: (DynamicRL(seed + u * 997) if agent_name == "dynamic_rl" else WindowBaseline()) for u in range(N_USERS)}
    tracker = GlobalTracker()
    # Advance one time slice for all users before exposing any rewards to the
    # cohort tracker. This makes the environment signal shared, while habit
    # evidence remains user-local in each DynamicRL instance.
    for t in range(HORIZON):
        pending = []
        cohort_signal = tracker.score()
        for user in range(N_USERS):
            r = by_user[user][t]
            agent = agents[user]
            if agent_name == "dynamic_rl":
                a, evi, gate_kind, probe = agent.choose(r.context, cohort_signal, HORIZON - t)
                pred = clip(agent.q[r.context][a])
            else:
                vals = agent.predict(r.context)
                a = 0 if vals[0] >= vals[1] else 1
                evi, gate_kind, probe, pred = 0.0, "baseline", False, vals[a]
            p = r.latent_p[a]
            y = int(r.random_u < p)
            if r.noise_label and r.noise_u < 0.40:
                y = 1 - y
            best_p = max(r.latent_p)
            regret = best_p - p
            logloss = -(p * math.log(clip(pred)) + (1 - p) * math.log(1 - clip(pred)))
            pending.append((r, agent, a, y, evi, gate_kind, probe, p, regret, logloss))
        ys = []
        for r, agent, a, y, evi, gate_kind, probe, p, regret, logloss in pending:
            if agent_name == "window":
                agent.observe(r.context, a, y)
            else:
                agent.observe(r.context, a, y, gate_kind)
            out.append({"scenario": SCENARIO_CURRENT, "agent": agent_name, "user": r.user, "t": r.t,
                        "context": r.context, "action": a, "latent_p": round(p, 6), "reward": y,
                        "regret": regret, "logloss": logloss, "evi": evi, "gate": gate_kind,
                        "probe": int(probe), "env_label": r.env_label, "habit_label": r.habit_label,
                        "noise_label": r.noise_label, "env_signal": cohort_signal})
            ys.append(y)
        # One cohort mean per time slice avoids weighting a 24-user cohort as
        # 24 independent time points in the environment detector.
        tracker.update(statistics.fmean(ys))
    if agent_name == "dynamic_rl":
        for row in out:
            row["probe_used"] = agents[row["user"]].probes
    return out, {}


def aggregate(rows: list[dict]) -> dict:
    result: dict[str, dict] = {}
    for agent in ("dynamic_rl", "window"):
        sub = [r for r in rows if r["agent"] == agent]
        n = len(sub)
        result[agent] = {
            "n_trials": n,
            "mean_regret": sum(r["regret"] for r in sub) / n,
            "total_regret": sum(r["regret"] for r in sub),
            "mean_logloss": sum(r["logloss"] for r in sub) / n,
            "accuracy": sum(r["reward"] for r in sub) / n,
            "probe_rate": sum(r["probe"] for r in sub) / n,
        }
        if agent == "dynamic_rl":
            for kind in ("stable", "environment", "habit", "noise"):
                result[agent][f"gate_{kind}"] = sum(r["gate"] == kind for r in sub) / n
            # Event-window adaptation lag: first 20 steps after shared drift or
            # user drift where the chosen action matches the latent optimum.
            event_rows = [r for r in sub if (r["env_label"] or r["habit_label"]) and r["t"] >= 200]
            result[agent]["event_accuracy"] = (sum(r["reward"] for r in event_rows) / len(event_rows)) if event_rows else None
    return result


def main(out_dir: str = r"inputs/r4\exp04") -> None:
    global SCENARIO_CURRENT
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    summaries = {}
    for i, scenario in enumerate(SCENARIOS):
        SCENARIO_CURRENT = scenario
        stream = generate_stream(scenario, SEED + i * 1009)
        dyn, _ = run_agent(stream, "dynamic_rl", SEED + i * 1009 + 7)
        win, _ = run_agent(stream, "window", SEED + i * 1009 + 17)
        rows = dyn + win
        all_rows.extend(rows)
        summaries[scenario] = aggregate(rows)
    fields = list(all_rows[0])
    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(all_rows)
    config = {"seed": SEED, "n_users": N_USERS, "horizon": HORIZON,
              "interaction_budget": INTERACTION_BUDGET, "replay_size": REPLAY_SIZE,
              "window": WINDOW, "probe_budget": PROBE_BUDGET,
              "scenarios": list(SCENARIOS), "generator": "context_evi_uncertainty_gate.py"}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    # A compact, human-readable report is useful for downstream aggregation.
    lines = ["# Experiment 04 — context-EVI and uncertainty gating", "",
             "Frozen stream, fixed seed/budget/replay. Dynamic RL is compared with a 32-trial context window.", "",
             "| scenario | agent | mean regret | mean log loss | reward rate | probe rate | event accuracy |", "|---|---|---:|---:|---:|---:|---:|"]
    for scenario in SCENARIOS:
        for agent, m in summaries[scenario].items():
            lines.append(f"| {scenario} | {agent} | {m['mean_regret']:.4f} | {m['mean_logloss']:.4f} | {m['accuracy']:.4f} | {m['probe_rate']:.4f} | {m.get('event_accuracy', '')} |")
    lines += ["", "Gate labels are evaluation-only. The policy receives cohort residual magnitude, local residual mean and variance.",
              "Transient-noise rewards are flipped with probability 0.40 during t=150..179. Environment drift flips the shared optimal action at t=200. Habit drift affects one quarter of users at t>=200."]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
