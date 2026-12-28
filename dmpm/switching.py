"""Frozen cross-task check of signed recovery in a two-mapping task.

Provide the original development archive and the RW_model folder from
OSF wt36f. No downloads, individual scores, rule labels or fitted columns.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from . import quarantine as q
from . import reversal as r


MANIFEST = "ba4152f0a545ed358377bbcc0ca4a59ce711a98384592bcfea193cfc40aa1fb1"
DIRECT = ("recover", "unsigned", "short_pair", "exposure", "full", "cut_store",
          "delete", "Q", "dual", "window", "shared", "linked")
PAIRS = tuple((k, "recover") for k in DIRECT if k != "recover") + (
    ("base", "detail"), ("placebo", "detail"), ("base", "placebo"),
    ("full", "cut_store"), ("cut_store", "delete"), ("full", "neutral"),
    ("neutral", "cut_store"), ("Q", "base"), ("window", "base"),
    ("dual", "base"), ("shared", "base"), ("recover", "base"),
    ("context_q", "recover"), ("context_q", "base"),
)


def decode(data, length=480):
    """Keep only the index, stimulus, coded key and feedback.

    A mapping is the product of signed stimulus and key. Reversing this
    convention only exchanges the two labels. The public table combines
    no-reward and timeout, so the target is the archived key code.
    """
    source = csv.reader(io.StringIO(data.decode("utf-8-sig")))
    header = next(source, [])
    if header[:5] != ["", "Rule", "Stimulus", "Response", "Reward"]:
        raise ValueError("unexpected columns")
    binary = {"0.000": -1., "1.000": 1.}
    out = []
    for i, row in enumerate(source):
        if len(row) != len(header) or row[0] != str(i):
            raise ValueError("misaligned slot")
        try:
            s, a, reward = (binary[row[j]] for j in (2, 3, 4))
        except KeyError as exc:
            raise ValueError("nonbinary observation") from exc
        out.append((s*a, reward, s))
    if len(out) != length:
        raise ValueError("incomplete sequence")
    return r.validate(out)


def cohort(contents):
    files = sorted((hashlib.sha256(b).hexdigest(), b) for b in contents)
    digests = [k for k, _ in files]
    fingerprint = hashlib.sha256("\n".join(digests).encode()).hexdigest()
    if len(files) != 27 or len(set(digests)) != 27 or fingerprint != MANIFEST:
        raise ValueError("expected 27 distinct original RW files")
    return np.stack([decode(b) for _, b in files])


def physical(rows):
    """A matched motor covariate and a context-specific chosen-action Q rival."""
    values = np.zeros((2, 2, len(r.RATES)))
    up, down = np.array(r.RATES).T
    previous = 0.
    for a, reward, s in rows:
        k = int(s > 0)
        yield previous*s, s*(values[k, 1]-values[k, 0])
        key = a*s
        if a:
            v = values[k, int(key > 0)]
            err = reward-v
            v += err*np.where(err >= 0, up, down)
            previous = key


def matrix(panel):
    cues, states, fixed = q.memory_inputs(panel, audit=True)
    motor, separate = zip(*(zip(*physical(x)) for x in panel))
    # Every learner gets the same recent pair summary. No rule or slot number.
    common = np.concatenate((cues, fixed[..., -1:], np.array(motor)[..., None],
                             panel[..., 2:3]), axis=-1)
    states["context_q"] = np.array(separate)
    # Baseline already knows the unsigned mass and the short pair. Residual
    # features test whether exact access to the old direction still helps.
    base = np.concatenate([states[k] for k in ("Q", "dual", "window", "shared",
                                               "short_pair", "delete", "unsigned")], axis=-1)
    states["base"] = base
    states["detail"] = np.concatenate((base, states["recover"]-states["unsigned"]), axis=-1)
    states["placebo"] = np.concatenate((base, states["exposure"]-states["unsigned"]), axis=-1)
    return {k: np.concatenate((common, states[k]), axis=-1)
            for k in (*DIRECT, "neutral", "context_q", "base", "detail", "placebo")}


def predict(dev, test):
    # In the development task the third column describes randomized layout,
    # not the target study's stimulus. Never transfer a layout coefficient.
    # Only the first six behavioral features and shared memory signals carry.
    train = matrix(dev)
    target = matrix(test)
    logits = {}
    for key, z in target.items():
        x = train[key]
        shared = np.r_[0:6, 8:x.shape[-1]]
        prior = np.zeros(z.shape[-1])
        if key == "context_q":
            # There is only one pair of cards in development. Initialize the
            # two target stimulus-specific tables from the ordinary Q slope.
            x = train["Q"]
        prior[shared] = r.ridge(x[..., shared], dev[..., 0], np.zeros(len(shared)), 3.)
        logits[key] = r.calibrate(z, test[..., 0], prior)
    return logits


def evaluate(dev, panel):
    if dev.shape != (24, 160, 3) or panel.shape != (27, 480, 3):
        raise ValueError("wrong study shape")
    pred = predict(dev, panel)
    y = panel[..., 0]
    result = {"people": len(panel), "family": len(PAIRS)}
    for section, span in (("late", slice(240, 480)), ("early", slice(80, 240))):
        loss = {k: r.nll(y[:, span], v[:, span]).mean(1) for k, v in pred.items()}
        out = {"slots": int(y[:, span].size),
               "mean": {k: float(v.mean()) for k, v in loss.items()}}
        if section == "late":
            out["contrasts"] = {a+"-"+b: r.paired(loss[a]-loss[b], len(PAIRS))
                                for a, b in PAIRS}
            # Sensitivity of the score, NOT a correction for missing reaction
            # times. Exclude all rows with coded zero feedback, without
            # changing the history or pretending these are all timeouts.
            for k, condition in (("positive", panel[:, span, 1] > 0),
                                 ("nonpositive", panel[:, span, 1] < 0)):
                if not condition.any(1).all():
                    raise ValueError("empty descriptive stratum")
                out[k] = {"slots": int(condition.sum()), "mean": {
                    name: float(((r.nll(y[:, span], v[:, span])*condition).sum(1)
                                 /condition.sum(1)).mean()) for name, v in pred.items()}}
        result[section] = out
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("rw_folder", type=Path)
    args = parser.parse_args()
    dev = r.load_panel(args.archive)
    files = args.rw_folder.glob("Behavioral_data_subject_*_RW.csv")
    print(json.dumps(evaluate(dev, cohort(p.read_bytes() for p in files)),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
