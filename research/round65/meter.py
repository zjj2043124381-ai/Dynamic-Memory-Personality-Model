"""R65 nine-arm sequential meter. Process costs only, PARTIAL / BLOCKED.

R50 already rotates by four positions for both phases. R54 validates the
recorded trial and position against that order, and binds packet sizes to
the actual private inputs. A fresh bill cannot authenticate an older run.
"""
import json
from pathlib import Path
import re
from types import SimpleNamespace

from dmpm.activation_cost import encode
from research.round50 import cost
from research.round54 import ledger


MODULE = "research.round65.engine"
ARMS = ("fast", "base", "distill", "hard", "logit", "window", "ema", "equal", "dynamic_q")


def _checked(lock, engine):
    if engine is None:
        from . import engine
    try:
        protocol = lock["protocol"]
        if (not re.fullmatch(r"[a-f0-9]{40}", protocol)
                or protocol != getattr(engine, "REG", protocol)
                or tuple(engine.ARMS) != ARMS or not callable(engine.subset)
                or lock["release"] != "BLOCKED" or lock["status"] != "PARTIAL"
                or lock["development"]["stage"] != "dev"
                or lock["models"]["1"].get("frozen", False) is not False):
            raise ValueError("expected R65 sequential lock and registered nine-arm order")
    except (AttributeError, TypeError, KeyError) as exc:
        raise ValueError("malformed R65 lock or engine") from exc
    return engine


def measure(test, output, lock, *, engine=None):
    """Record 54 fresh workers once. The full private lock stays in memory.

    R50 opens output exclusively. Each service worker gets its own subset
    and each full worker refits. Failed counters do not trigger retries.
    """
    engine = _checked(lock, engine)
    params = SimpleNamespace(read_bytes=lambda: encode(lock) + b"\n")
    cost.measure(test, output, arms=ARMS, module=MODULE, parameters=engine.subset,
                 params_file=params, lock_id=lock["protocol"])
    bill = json.loads(Path(output).read_bytes())
    ledger.check(bill, test, lock, engine)
    return bill


def verify(bill, scores, testpath, lock, *, engine=None, archived_digest=None):
    """Reprice both phases against private inputs and equal-pupil score vectors.

    archived_digest, if given, hashes the canonical bill with one final LF.
    Returns the eight comparator booleans for fast. Cap violations are
    failed comparisons even when the observations themselves are genuine.
    """
    engine = _checked(lock, engine)
    try:
        ledger.check(bill, testpath, lock, engine, archived_digest=archived_digest)
        return cost._verify(bill, scores, bill["test"], lock, arms=ARMS,
                            parameters=engine.subset, lock_id=lock["protocol"])
    except (KeyError, TypeError, OverflowError, AttributeError) as exc:
        raise ValueError("malformed R65 meter evidence") from exc
