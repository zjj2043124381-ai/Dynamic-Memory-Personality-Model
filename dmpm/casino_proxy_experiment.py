"""Observational CaSiNo sequence proxy experiment.

This is a prediction-only diagnostic. It compares online estimators of the
next utterance's character length. It does not identify memory interventions,
causal utility, or persistent personality.
"""
from __future__ import annotations
import json, math
from pathlib import Path

def _mean(values):
    return sum(values) / len(values) if values else 0.0

def _score(predictions, targets):
    errors = [p - y for p, y in zip(predictions, targets)]
    return {"n": len(errors), "mae": _mean([abs(e) for e in errors]),
            "mse": _mean([e * e for e in errors])}

def evaluate_dialogue(logs, *, window=3, eta=0.25):
    lengths = [len(str(row.get("text", ""))) for row in logs]
    if len(lengths) < 2:
        return None
    methods = {name: [] for name in ("full_read", "action_window", "fixed_eta", "surprise_eta", "value_eta")}
    targets = []
    fixed = float(lengths[0])
    surprise = float(lengths[0])
    value = float(lengths[0])
    prev_error = 0.0
    for index in range(1, len(lengths)):
        history = lengths[:index]
        target = float(lengths[index])
        targets.append(target)
        methods["full_read"].append(_mean(history))
        methods["action_window"].append(_mean(history[-window:]))
        methods["fixed_eta"].append(fixed)
        methods["surprise_eta"].append(surprise)
        methods["value_eta"].append(value)
        # Updates happen only after the target is observed.
        fixed = fixed + eta * (target - fixed)
        surprise_rate = min(0.9, 0.1 + 0.8 * abs(target - surprise) / max(1.0, surprise))
        surprise = surprise + surprise_rate * (target - surprise)
        # A conservative value proxy gates updates when the previous prediction
        # was poor. This is an online heuristic, not a causal value label.
        value_rate = 0.1 if abs(target - value) <= abs(prev_error) else 0.5
        value = value + value_rate * (target - value)
        prev_error = target - value
    return {name: _score(pred, targets) for name, pred in methods.items()}

def run(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    aggregate = {name: {"n": 0, "mae_sum": 0.0, "mse_sum": 0.0, "dialogues": 0}
                 for name in ("full_read", "action_window", "fixed_eta", "surprise_eta", "value_eta")}
    for dialogue in data:
        result = evaluate_dialogue(dialogue.get("chat_logs", []))
        if result is None:
            continue
        for name, score in result.items():
            out = aggregate[name]
            out["n"] += score["n"]
            out["mae_sum"] += score["mae"] * score["n"]
            out["mse_sum"] += score["mse"] * score["n"]
            out["dialogues"] += 1
    final = {}
    for name, out in aggregate.items():
        final[name] = {"n": out["n"], "dialogues": out["dialogues"],
                       "mae": out["mae_sum"] / out["n"],
                       "mse": out["mse_sum"] / out["n"]}
    return final

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = {"status": "OBSERVATIONAL_ONLY", "endpoint": "next_utterance_character_length",
              "result": run(args.input),
              "interpretation": "No causal memory or personality claim; no paired_future labels."}
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text, end="")

