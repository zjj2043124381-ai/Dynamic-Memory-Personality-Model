"""Pure parity checks, aggregate-only. No data loading or timing."""
from __future__ import annotations

from statistics import fmean

from dmpm import transfer_memory as ref
from . import compact
from . import fast_controls as fast


def check(data, model):
    """Compare both probability and person-mean loss bits on development.

    The caller supplies a fitted base plus all R63 static heads. For the
    sequential clock also check dynamic Q. Every scored event must already
    be available in the supplied stream. Reject incomplete observations.
    """
    rows, catalog = data["rows"], data["items"]
    if not rows or any(r[2] not in ("fit", "first", "recover") or not r[4] for r in rows):
        raise ValueError("nonempty, scored development rows only")
    indexed = ref.indexed(catalog)
    arms = ref.STATIC if model["frozen"] else (*ref.STATIC, "dynamic_q")
    result = {}
    for arm in arms:
        subset = ref.subset(model, arm)
        if arm == "base":
            scorer, compiled = compact.base_forecasts, compact.compile_model(catalog, subset)
        else:
            scorer, compiled = fast.forecasts, fast.compile_model(catalog, subset, arm)
        count = changed = loss_changed = 0
        maximum = 0.
        for row in rows:
            reference = ref.predict_path(row, indexed, subset, arm)
            candidate = scorer(row, compiled)
            a, b = [], []
            for target, value, event in zip(reference, candidate, row[4], strict=True):
                p, y = target.probability, event[1]
                if y not in (0, 1):
                    raise ValueError("unscored event")
                changed += int(p.hex() != value.hex())
                maximum = max(maximum, abs(value-p))
                count += 1
                a.append((p-y)**2)
                b.append((value-y)**2)
            loss_changed += int(fmean(a).hex() != fmean(b).hex())
        result[arm] = dict(forecasts=count, mismatches=changed, max_abs_diff=maximum,
                           loss_mismatches=loss_changed)
    return dict(status="PARTIAL", release="BLOCKED", frozen=model["frozen"], people=len(rows),
                arms=result, identical=all(not (r["mismatches"] or r["loss_mismatches"])
                                           for r in result.values()))
