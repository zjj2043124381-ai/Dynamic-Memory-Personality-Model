#!/usr/bin/env python3
"""R31 Exp07. Source-version and provenance audit for CaSiNo import."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

STATUS = "PARTIAL"
RELEASE_GATE = "BLOCKED"
SOURCE_URL = "https://convokit.cornell.edu/documentation/casino-corpus.html"
EXPECTED_STATS = {"utterances": 14297, "dialogues": 1030, "speakers": 846}

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def audit(result_path: Path) -> dict:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    load = result.get("load", {})
    archive_sha = load.get("archive_sha256")
    observed = {
        "utterances": load.get("parsed_rows"),
        "dialogues": result.get("audit", {}).get("dialogue_count"),
        "speakers": result.get("audit", {}).get("speaker_count"),
    }
    return {
        "experiment": "R31-exp07-source-version",
        "status": STATUS,
        "release_gate": RELEASE_GATE,
        "source_url": SOURCE_URL,
        "archive_sha256": archive_sha,
        "source_version_identified": False,
        "expected_documented_stats": EXPECTED_STATS,
        "observed_structural_stats": observed,
        "stats_match_documentation": observed == EXPECTED_STATS,
        "license_review": {"declared": "CC BY 4.0", "source_page_reviewed": True, "current_terms_rechecked": False, "license_file_archived": False},
        "provenance": {"raw_archive_retained": False, "raw_text_exported": False, "download_timestamp_recorded": False},
        "limitations": [
            "The archive hash identifies a snapshot but does not establish a publisher version tag.",
            "Current license text and data-card changes require a fresh manual review.",
        ],
    }

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", default=str(Path(__file__).parents[3] / "r30" / "experiments" / "exp07" / "exp07_external_holdout_r30_results.json"))
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    out = audit(Path(args.result))
    text = json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output: Path(args.output).write_text(text, encoding="utf-8")
    else: print(text, end="")

if __name__ == "__main__": main()


