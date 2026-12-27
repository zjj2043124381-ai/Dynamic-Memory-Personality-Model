"""Exact two-check experiment on discounting, processing and shared evidence.

Condition on a positive old report. Everything is sign-symmetric. All rates
are assumptions in a synthetic task, not estimates for humans or LLMs.
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

SIGNS = (-1, 1)
# After the first read, the observation can agree or conflict with the old +.
POLICIES = ("stop", "once", "conflict", "agreement", "twice")
LABELS = {
    "zh-Hans": ("环境延续率", "同源", "处理误差耦合", "保留", "忽略", "只降权", "按环境校准",
                "策略", "预测损失", "平均读取数", "含成本损失", "合成实验"),
    "zh-Hant": ("環境延續率", "同源", "處理誤差耦合", "保留", "忽略", "只降權", "依環境校準",
                "策略", "預測損失", "平均讀取數", "含成本損失", "合成實驗"),
    "en": ("Persistence", "Same source", "Shared processing error", "Keep", "Ignore",
           "Discount only", "Calibrate", "Rule", "Brier", "Mean reads", "Total loss", "Synthetic"),
    "ja": ("環境の継続率", "同一出典", "処理誤りの共有率", "保持", "無視", "減衰のみ", "環境で補正",
           "規則", "予測損失", "平均参照数", "総損失", "合成実験"),
    "es": ("Persistencia", "Misma fuente", "Error de proceso compartido", "Conservar", "Ignorar",
           "Solo atenuar", "Calibrar", "Regla", "Brier", "Lecturas medias", "Pérdida total", "Simulación"),
}
RULES = {
    "zh-Hans": ("不读", "读一次", "冲突再读", "一致再读", "读两次"),
    "zh-Hant": ("不讀", "讀一次", "衝突再讀", "一致再讀", "讀兩次"),
    "en": ("Stop", "One", "Recheck conflict", "Recheck agreement", "Two"),
    "ja": ("参照なし", "1回", "矛盾時に再確認", "一致時に再確認", "2回"),
    "es": ("Parar", "Una", "Revisar discrepancia", "Revisar coincidencia", "Dos"),
}


def _number(x, *, rate=True):
    if isinstance(x, bool) or not isinstance(x, (int, float, F)):
        raise ValueError("expected a nonnegative number")
    v = F(str(x))
    if v < 0 or (rate and v > 1):
        raise ValueError("rate outside [0,1] or negative cost")
    return v


def _pair(a, b, accuracy, copy):
    """With probability copy, reuse the first sign. Otherwise draw afresh."""
    pa = accuracy if a == 1 else 1 - accuracy
    pb = accuracy if b == 1 else 1 - accuracy
    return pa * (copy * (a == b) + (1 - copy) * pb)


@lru_cache(maxsize=128)
def _likelihood(same_source, coupling):
    # Reports are sources times processing signs, relative to today's truth.
    cells = dict.fromkeys(product(SIGNS, repeat=2), F(0))
    for a, b, u, v in product(SIGNS, repeat=4):
        source = _pair(a, b, F(4, 5), int(same_source))
        process = _pair(u, v, F(9, 10), coupling)
        cells[a*u, b*v] += source * process
    return cells


def _prefix(x, z, rule):
    if rule == "stop":
        return ()
    again = rule == "twice" or rule == ("agreement" if x == 1 else "conflict")
    return (x, z) if again else (x,)


def _score(cells, prior, belief, rule):
    """Select using belief, score under prior. Never condition stop on check 2."""
    bins = {}
    for y, (a, b) in product(SIGNS, cells):
        path = _prefix(y*a, y*b, rule)
        masses = bins.setdefault(path, [F(0), F(0)])
        masses[int(y == 1)] += cells[a, b]
    brier = reads = F(0)
    for path, (neg, pos) in bins.items():
        denom = belief * pos + (1 - belief) * neg
        if not denom:  # impossible under either sign, e.g. conflicting perfect copies
            continue
        p = belief * pos / denom
        brier += (1 - prior) * neg * p**2 + prior * pos * (1 - p)**2
        reads += len(path) * ((1 - prior) * neg + prior * pos)
    return brier, reads


def evaluate(stay=F(3, 4), same_source=False, coupling=0, cost=F(1, 100)):
    """Evaluate all five deterministic trees. Ties prefer fewer expected reads."""
    q, rho, fee = _number(stay), _number(coupling), _number(cost, rate=False)
    if type(same_source) is not bool:
        raise ValueError("same_source must be a bool")
    cells = _likelihood(same_source, rho)
    prior = (1 + 3*q) / 5
    beliefs = {"keep": F(4, 5), "ignore": F(1, 2),
               "discount": max(F(1, 2), prior), "calibrate": prior}
    out = {}
    for name, belief in beliefs.items():
        def planned(rule):
            r, n = _score(cells, belief, belief, rule)
            return r + fee*n, n

        rule = min(POLICIES, key=planned)
        r, n = _score(cells, prior, belief, rule)
        out[name] = dict(rule=rule, brier=float(r), reads=float(n), total=float(r + fee*n),
                         fixed_two_brier=float(_score(cells, prior, belief, "twice")[0]))
    return dict(source="synthetic", stay=float(q), same_source=same_source,
                coupling=float(rho), cost=float(fee), old_accuracy=float(prior), results=out)


def describe(row, lang):
    """Human-readable summary. Default JSON uses language-independent keys."""
    words = LABELS[lang]
    head = [words[11], f"{words[0]}={row['stay']:g}",
            f"{words[1]}={int(row['same_source'])}", f"{words[2]}={row['coupling']:g}",
            f"c={row['cost']:g}"]
    lines = [" · ".join(head), "\t".join(("", *words[7:11]))]
    for label, r in zip(words[3:7], row["results"].values()):
        rule = RULES[lang][POLICIES.index(r["rule"])]
        lines.append(f"{label}\t{rule}\t{r['brier']:.6f}\t{r['reads']:.4f}\t{r['total']:.6f}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stay", type=F, default=F(3, 4))
    parser.add_argument("--same-source", action="store_true")
    parser.add_argument("--coupling", type=F, default=F(0))
    parser.add_argument("--cost", type=F, default=F(1, 100))
    parser.add_argument("--lang", choices=LABELS)
    args = parser.parse_args(argv)
    try:
        row = evaluate(args.stay, args.same_source, args.coupling, args.cost)
    except ValueError as e:
        parser.error(str(e))
    print(describe(row, args.lang) if args.lang else json.dumps(row, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
