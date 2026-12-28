"""Reanalyse overlapping associations using the public Joensen et al. table.

No network, extraction to disk, subject predictions or subject IDs.
Data and design are described in REVERSAL.md#overlap.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.stats import t as student

SOURCE = "https://osf.io/download/3qms4/"
DIGEST = "6940f5cb215b4a96883684c71dc28a8005000439ce0586a7a98b95c1cc1142b5"
SEED = 281229
SHUFFLES = 9999
WEIGHTS = (0., .5, 1., 2.)
COLUMNS = "ABCDKLMNPQRS"
EPS = 1e-10


def decode(content, *, matched=False):
    """Read only the checked archive's three four-column accuracy blocks."""
    if hashlib.sha256(content).hexdigest() != DIGEST:
        raise ValueError("expected unmodified 2LvlDta.xlsx from OSF q2sfv")
    with ZipFile(io.BytesIO(content)) as z:
        book = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = book.findall(".//{*}sheet")
        if len(sheets) != 1 or sheets[0].get("name") != "Sheet7":
            raise ValueError("unexpected workbook")
        cells = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        shared = ET.fromstring(z.read("xl/sharedStrings.xml"))
    strings = ["".join(t.text or "" for t in si.iterfind(".//{*}t")) for si in shared]
    lookup = {c.get("r"): c for c in cells.iterfind(".//{*}c")}

    def read(ref):
        c = lookup[ref]
        if c.find("{*}f") is not None:
            raise ValueError("unexpected formula")
        value = c.findtext("{*}v")
        return strings[int(value)] if c.get("t") == "s" else float(value)

    for start, label in zip(("A", "K", "P"), ("T1", "T2 Not tested", "T2 Tested")):
        if read(start+"2") != label:
            raise ValueError("condition order changed")
    columns = COLUMNS+("FGHIUVWX" if matched else "")
    for j, col in enumerate(columns):
        if read(col+"5") != ("NTMR", "TMR")[j % 2]:
            raise ValueError("cue order changed")
        if j % 2 == 0 and read(col+"4") != ("1st encoded", "2nd encoded")[j//2 % 2]:
            raise ValueError("pair order changed")
    return np.array([[read(c+str(i)) for c in columns] for i in range(6, 35)])


def contrasts(rows):
    """Gain on earlier associations and harm to later ones, positive by convention."""
    if (rows.ndim != 2 or rows.shape[1] != 12 or not np.isfinite(rows).all()
            or (rows < 0).any() or (rows > 1).any()):
        raise ValueError("twelve finite rates in [0, 1] required")
    # Use older and newer presleep performance on OTHER triplets. Pool cue
    # labels here because those labels were determined by baseline scores.
    baseline = rows[:, :4].reshape(-1, 2, 2).mean(axis=2)
    def paired(block):
        return np.column_stack((block[:, 1]-block[:, 0], block[:, 2]-block[:, 3]))
    return baseline, paired(rows[:, 4:8]), paired(rows[:, 8:])


def projection(baseline):
    """One least-squares ridge fit per held-out person. No target data here."""
    n = len(baseline)
    if n < 3:
        raise ValueError("need three or more independent rows")
    design = np.column_stack((np.ones(n), (baseline-.5)*4))
    out = np.zeros((n, n))
    for i, current in enumerate(design):
        use = np.arange(n) != i
        x = design[use]
        out[i, use] = current @ np.linalg.solve(x.T @ x + np.diag([0., 4., 4.]), x.T)
    return out


def interval(x, family):
    n = len(x)
    mean = x.mean()
    se = x.std(ddof=1)/np.sqrt(n)
    radius = student.ppf(1-.025/family, n-1)*se
    return [float(mean), float(mean-radius), float(mean+radius)]


def sign_table(delta):
    # Rows = gain (+, zero, -), columns = harm (+, zero, -).
    idx = np.where(delta > EPS, 0, np.where(delta < -EPS, 2, 1))
    table = np.zeros((3, 3), dtype=int)
    np.add.at(table, tuple(idx.T), 1)
    return table.tolist()


def rules(baseline, delta, shuffles=SHUFFLES):
    n = len(baseline)
    model = projection(baseline)
    constant = (1.-np.eye(n))/(n-1)
    fitted = model @ delta
    controls = constant @ delta
    result = {}
    for w in WEIGHTS:
        y = delta[:, 0]-w*delta[:, 1]
        pred, ref = model @ y, constant @ y
        masks = {"never": np.zeros(n, bool), "always": np.ones(n, bool),
                 "pooled": ref > EPS, "personal": pred > EPS,
                 "guard": (pred > EPS) & (fitted[:, 1] <= EPS),
                 "hindsight": y > EPS}
        result[str(w)] = {
            k: [int(m.sum()), float((y*m).mean()),
                float((delta[:, 0]*m).mean()), float((delta[:, 1]*m).mean())]
            for k, m in masks.items()}
    # A whole person's two outcomes move together. The hat matrices are
    # target-independent. Multiplication refits every training outcome vector.
    y = delta[:, 0]-delta[:, 1]
    rng = np.random.Generator(np.random.PCG64(SEED))
    labels = np.vstack([y]+[rng.permutation(y) for _ in range(shuffles)])
    def score(mat):
        return ((labels @ mat.T > EPS)*labels).mean(axis=1)
    gap = score(model)-score(constant)
    return {"policies": result, "increment": float(gap[0]),
            "p_one_sided": float(np.sum(gap >= gap[0]-EPS)/len(gap)),
            "shuffles": shuffles,
            "pooled_mse": ((controls-delta)**2).mean(0).tolist(),
            "personal_mse": ((fitted-delta)**2).mean(0).tolist()}


def evaluate(rows):
    if rows.shape != (29, 12):
        raise ValueError("wrong cohort shape")
    baseline, main, tested = contrasts(rows)
    gain, harm = main.T
    fields = {"gain": gain, "harm": harm, "interaction": gain+harm,
              "half": gain-.5*harm, "equal": gain-harm, "double": gain-2*harm}
    return {"n": len(rows), "condition_means": rows.mean(axis=0).tolist(),
            "paired": {k: interval(v, len(fields)) for k, v in fields.items()},
            "joint_signs": sign_table(main), "tested_joint_signs": sign_table(tested),
            "tested_gain_harm": tested.mean(0).tolist(),
            "net_signs": [int((gain-harm > EPS).sum()), int((abs(gain-harm) <= EPS).sum()),
                          int((gain-harm < -EPS).sum())],
            "policy": rules(baseline, main)}


def stress(rows):
    """Post-hoc checks. The final eight columns are only for reconciliation."""
    if rows.shape != (29, 20):
        raise ValueError("expected both scoring grids")
    raw, matched = rows[:, :12], rows[:, 12:]
    baseline, delta, _ = contrasts(raw)
    if not np.isfinite(matched).all() or (matched < 0).any() or (matched > 1).any():
        raise ValueError("invalid matched score")
    for values, denom in ((raw, 30), (matched, 28)):
        if np.max(np.abs(values*denom-np.rint(values*denom))) > EPS:
            raise ValueError("unexpected test denominator")

    def t_stat(x):
        spread = x.std(ddof=1)
        return float(x.mean()*np.sqrt(len(x))/spread) if spread > EPS else None

    gain, harm = delta.T
    a, b, c, d, e, f, g, h = matched.T
    check = [t_stat(x) for x in (gain, harm, gain+harm, b+d-a-c, f-e, g-h)]
    # At most one binary result per person can be flipped, not one per cell.
    available = np.rint(30*raw[:, 4:8]).astype(int)
    views = np.vstack([np.zeros(4, dtype=int), np.eye(4, dtype=int), -np.eye(4, dtype=int)])
    options = available[:, None, :]+views[None, :, :]
    valid = ((options >= 0) & (options <= 30)).all(axis=-1)
    early, late = options[..., 1]-options[..., 0], options[..., 2]-options[..., 3]
    def bounds(indicator):
        return [int(np.all(indicator | ~valid, axis=1).sum()),
                int(np.any(indicator & valid, axis=1).sum())]
    joint = bounds((early > 0) & (late > 0))
    positive = bounds(early-late > 0)
    net = early-late
    low = np.where(valid, net, 999).min(1).mean()/30
    high = np.where(valid, net, -999).max(1).mean()/30
    # Separately, one change TOTAL. Every affected training fold is refit.
    matrix = projection(baseline)
    y = net[:, 0].copy()
    values = []
    for i, j in np.argwhere(valid[:, 1:]):
        changed = y.copy()
        changed[i] = net[i, j+1]
        chosen = (matrix @ changed) > EPS
        values.append([chosen.sum(), (chosen*changed).mean()/30])
    return {"paired_t": check, "one_per_person": {
                "both": joint, "net_positive": positive, "net_mean": [low, high]},
            "one_total": {"cases": len(values), "min": np.min(values, axis=0).tolist(),
                          "max": np.max(values, axis=0).tolist()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("--audit", action="store_true", help="also check the adjusted scores and one-answer perturbations")
    args = parser.parse_args()
    x = decode(args.table.read_bytes(), matched=args.audit)
    report = evaluate(x[:, :12])
    if args.audit:
        report["stress"] = stress(x)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
