"""Fixed-point online predictors. An update sees only a completed batch."""
from __future__ import annotations

from collections import Counter, deque

SCALE = 10000
EXPERTS = ("full", "dynamic_q", "window8", "context")
ARMS = ("adaptive", *EXPERTS, "uniform")


def frequency(pair):
    return (pair[0] + 1) * SCALE // (pair[1] + 2)


class Forecast:
    def __init__(self, policy="adaptive"):
        if policy not in ARMS:
            raise ValueError("unknown policy")
        self.policy = policy
        self.required = EXPERTS if policy in ("adaptive", "uniform") else (policy,)
        self.ops = Counter()
        self.total = (0, 0)
        self.q = 5000
        self.window = deque(maxlen=8)
        self.context = [(0, 0), (0, 0)]
        self.risks = [2500] * 4

    def _experts(self, cue):
        if type(cue) is not int or cue not in (0, 1):
            raise ValueError("binary context required")
        out = []
        for name in self.required:
            if name == "full":
                value = frequency(self.total)
            elif name == "dynamic_q":
                value = self.q
            elif name == "window8":
                value = frequency((sum(x for x, _ in self.window),
                                   sum(n for _, n in self.window)))
                self.ops["window_batch_visits"] += len(self.window)
            else:
                value = frequency(self.context[cue])
            out.append(value)
        self.ops["expert_queries"] += len(out)
        return out

    def predict(self, cue):
        """Does not observe batch size or labels, or advance model state."""
        values = self._experts(cue)
        if self.policy != "adaptive":
            return sum(values) // len(values)
        self.ops["weight_evaluations"] += len(values)
        w = [max(1, 10**9 // (250 + e)**2) for e in self.risks]
        return sum(a*b for a, b in zip(w, values)) // sum(w)

    def update(self, batch):
        batch = tuple(batch)
        if not batch or any(type(z) is not int or z not in (0, 1)
                            for pair in batch for z in pair):
            raise ValueError("nonempty binary batch required")
        counts = [[0, 0], [0, 0]]
        for cue, y in batch:
            counts[cue][0] += y
            counts[cue][1] += 1
        wins, n = sum(v[0] for v in counts), len(batch)
        if self.policy == "adaptive":
            errors = [0] * 4
            for cue, (s, m) in enumerate(counts):
                if m:
                    for i, p in enumerate(self._experts(cue)):
                        errors[i] += s*(SCALE-p)**2 + (m-s)*p*p
            self.risks = [(7*e + v//(n*SCALE))//8
                          for e, v in zip(self.risks, errors)]
            self.ops["risk_writes"] += 4
        if "full" in self.required:
            self.total = self.total[0] + wins, self.total[1] + n
        if "dynamic_q" in self.required:
            target = wins * SCALE // n
            rate = 2 if abs(self.q-target) >= 3000 else 8
            self.q = ((rate-1)*self.q + target)//rate
            self.ops["surprise_checks"] += 1
        if "window8" in self.required:
            self.window.append((wins, n))
        if "context" in self.required:
            for cue, (s, m) in enumerate(counts):
                old, seen = self.context[cue]
                self.context[cue] = (old+s, seen+m)
        self.ops["expert_batch_updates"] += len(self.required)
