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


# Exploratory follow-up. Keep the scoring path above separate.
CUBE = tuple(f"{i:03b}" for i in range(8))
READERS = ("full", "cut_store", "recover", "delete")
RIVALS = ("Q", "dual", "window", "shared", "context_q")


def versions(panel):
    """Bits are extra conflict forgetting, dynamic encoding and slow recall."""
    m = matrix(panel)
    result = {k: m[k] for k in (*READERS, *RIVALS, "unsigned")}
    result["111"] = m["linked"]
    for code in CUBE[:-1]:
        options = dict(gate_type=r.GATE if code[0] == "1" else "off",
                       dynamic=code[1] == "1", archive=code[2] == "1")
        v = np.stack([np.stack(list(r.linked(x, **options))) for x in panel])
        result[code] = np.concatenate((m["Q"][..., :8], v), axis=-1)
    return result


def choose(logits, panel, *, split, readers=READERS, parity=False):
    """Shadow readers, never actual erasure. Select before seeing this action."""
    scores = np.zeros((len(panel), 2, len(readers)))
    a = panel[..., 0]
    people = np.arange(len(a))
    picked = np.full(a.shape, -1, dtype=int)
    out = np.zeros_like(a, dtype=float)
    ev = a*panel[..., 1]
    for t in range(r.CUT, a.shape[1]):
        group = ((ev[:, t-1]*ev[:, t-2] < 0) & split).astype(int)
        if parity:
            group = np.full(len(panel), t % 2)
        i = scores[people, group].argmin(axis=1)  # ties use READERS order
        z = np.column_stack([logits[k][:, t] for k in readers])
        picked[:, t] = i
        out[:, t] = z[people, i]
        scores *= .97
        scores[people, group] += r.nll(a[:, t, None], z)*(a[:, t, None] != 0)
    return out, picked


def diagnostics(dev, panel, hints=None):
    """Conditional choice loss. A probe has no observed card choice."""
    train, target = versions(dev), versions(panel)
    y = panel[..., 0]
    guide = None
    if hints is not None:
        if hints.shape != y.shape or (hints*y).any():
            raise ValueError("invalid probe")
        guide = np.array([[v for _, v in q.context(seq, h)]
                          for seq, h in zip(panel, hints, strict=True)])
        del target["context_q"]
    logits = {}
    for name, z in target.items():
        x = train["Q" if name == "context_q" else name]
        active = np.r_[0:6, 8:x.shape[-1]]
        b = r.ridge(x[..., active], dev[..., 0], np.zeros(len(active)), 3.)
        if guide is None:
            prior = np.r_[b[:6], 0., 0., b[6:]]
        else:
            prior = np.r_[b, 2.]
            z = np.concatenate((z[..., active], guide[..., None]), axis=-1)
        logits[name] = r.calibrate(z, y, prior)
    picks = {}
    for name, split in (("global", False), ("local", True)):
        logits[name], picks[name] = choose(logits, panel, split=split)
    logits["equal"], _ = q.mix([logits[k] for k in READERS], y, learn=False)
    for prefix, readers in (("mem", READERS), ("rival", RIVALS[:4])):
        for rule in ("local", "global", "parity", "reverse"):
            key = prefix+"_"+rule
            if prefix == "mem" and rule in picks:
                logits[key] = logits[rule]
                continue
            order = readers[::-1] if rule == "reverse" else readers
            logits[key], _ = choose(logits, panel, split=(rule != "global"),
                                    readers=order, parity=(rule == "parity"))
    return logits, picks


def report(predictions, panel, start, family):
    logits, picks = predictions
    y = panel[:, start:, 0]
    obs = y != 0
    if not obs.any(1).all() or start < r.CUT:
        raise ValueError("invalid evaluation window")
    loss = {k: (r.nll(y, v[:, start:])*obs).sum(1)/obs.sum(1)
            for k, v in logits.items()}
    differences = {k+"-111": loss[k]-loss["111"]
                   for k in (*CUBE[:-1], *RIVALS, "recover", "delete") if k in loss}
    for j, label in enumerate(("forget", "write", "recall")):
        differences[label] = np.mean(
            [loss[k]-loss[k[:j]+"1"+k[j+1:]] for k in CUBE if k[j] == "0"], axis=0)
    for k in (*READERS, "global", "equal", "111"):
        differences[k+"-local"] = loss[k]-loss["local"]
    # Separate follow-up family. Give the four RL and window competitors
    # the same online switch, and check timing and tie-breaking controls.
    extra = [(k, "local") for k in RIVALS[:4]]
    extra.extend([("rival_"+k, "mem_"+k) for k in ("global", "local", "parity", "reverse")])
    extra.extend([("mem_parity", "local"), ("mem_reverse", "local"),
                  ("rival_global", "local"), ("rival_local", "111")])
    return {"choices": int(obs.sum()), "people": len(y),
            "counts": {k: np.bincount(p[:, start:][obs], minlength=4).tolist()
                       for k, p in picks.items()},
            "loss": {k: float(v.mean()) for k, v in loss.items()},
            "matched": {a+"-"+b: r.paired(loss[a]-loss[b], 24) for a, b in extra},
            "contrasts": {k: r.paired(v, family) for k, v in differences.items()}}


def audit(dev, panel, responses, outcomes):
    other, hints, _ = q.cohort(responses, outcomes)
    family = 47
    out = {"switch": report(diagnostics(dev, panel), panel, 240, family),
           "seek": report(diagnostics(dev, other, hints), other, 800, family)}
    if (sum(len(v["contrasts"]) for v in out.values()) != family
            or sum(len(v["matched"]) for v in out.values()) != 24):
        raise AssertionError("incomplete family")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("rw_folder", type=Path)
    parser.add_argument("--audit", nargs=2, type=Path, metavar=("RESPONSES", "OUTCOMES"),
                        help="run the exploratory two-study comparison instead")
    args = parser.parse_args()
    dev = r.load_panel(args.archive)
    files = args.rw_folder.glob("Behavioral_data_subject_*_RW.csv")
    panel = cohort(p.read_bytes() for p in files)
    result = (audit(dev, panel, *(p.read_bytes() for p in args.audit))
              if args.audit else evaluate(dev, panel))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
