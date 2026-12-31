"""Offline six-round diagnostics. Emit only aggregates to standard output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

from . import exp01, exp02, exp03, exp04, exp05, exp06, exp07, exp08, exp09, exp10

EXPERIMENTS = (exp01, exp02, exp03, exp04, exp05, exp06, exp07, exp08, exp09, exp10)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def run(archive=None):
    results, sources = {}, {}
    for module in EXPERIMENTS:
        name = module.__name__.rsplit(".", 1)[1]
        results[name] = module.run(archive) if module is exp07 else module.run()
        if results[name]["status"] not in {"PARTIAL", "BLOCKED"}:
            raise ValueError(name)
        # Normalize checkout line endings. No paths, raw dialogues or system IDs.
        code = Path(module.__file__).read_text(encoding="utf-8")
        sources[name] = sha256(code.encode()).hexdigest()
    return dict(status="PARTIAL", p0_release="BLOCKED",
                python=[platform.python_implementation(), platform.python_version()],
                module_sha256=sources,
                results_sha256=sha256(canonical(results).encode()).hexdigest(),
                results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--casino", type=Path, help="Local, pinned ConvoKit CaSiNo ZIP")
    parser.add_argument("--expect", help="Require the exact aggregate SHA-256 for this runtime")
    args = parser.parse_args()
    report = run(args.casino)
    print(canonical(report))
    if args.casino is not None and report["results"]["exp07"]["status"] == "BLOCKED":
        sys.exit("Archive is missing or does not match the pinned release")
    if args.expect is not None and report["results_sha256"] != args.expect:
        sys.exit("Result digest differs. Inspect the runtime, inputs and per-module results.")


if __name__ == "__main__":
    main()
