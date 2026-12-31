"""Import CaSiNo into a text-free, pseudonymous observed-future ledger.

This importer never creates execute/skip counterfactual labels. It hashes all
utterance content and emits only observed temporal rows plus public outcomes.
The HMAC key is supplied by the caller and is never written to the output.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib, hmac, json, re
from pathlib import Path
from .public_import import import_observed_rows, validate_observed_records

DATASET_ID = "casino"
CORPUS_VERSION = "main-2021"
LICENSE_ID = "CC-BY-4.0"
SOURCE_URL = "https://github.com/kushalchawla/CaSiNo"
PAPER_URL = "https://aclanthology.org/2021.naacl-main.254/"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

@dataclass(frozen=True)
class CasinoLedgerRow:
    dataset_id: str
    corpus_version: str
    license_id: str
    source_url: str
    paper_url: str
    person_id: str
    event_root: str
    decision_id: str
    source_cluster: str
    paraphrase_cluster: str
    ordinal_index: int
    available_at: int
    label_end: int
    observation_hash: str
    outcome_hash: str
    observed_points: int | None
    satisfaction: str | None
    opponent_likeness: str | None
    preprocessing_hash: str
    input_hash: str
    split_hash: str
    label_status: str = "observed_future"
    synthetic_fixture: bool = False

    def as_dict(self):
        return asdict(self)

def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()

def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")

def _hmac_hex(key: bytes, label: str) -> str:
    if not key:
        raise ValueError("pseudonym key is required")
    return hmac.new(key, label.encode("utf-8"), hashlib.sha256).hexdigest()

def _normalise_text(text: str) -> str:
    return " ".join(text.casefold().split())

def _outcome_info(dialogue: dict, speaker: str) -> dict:
    info = dialogue.get("participant_info", {}).get(speaker, {})
    return info.get("outcomes", {}) if isinstance(info, dict) else {}

def import_casino(path: str | Path, *, pseudonym_key: bytes,
                  preprocessing_version: str = "casino-import-v1",
                  split_spec: str = "person-dialogue-closure-observed-only") -> tuple[CasinoLedgerRow, ...]:
    raw = Path(path).read_bytes()
    raw_sha = _sha_bytes(raw)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("CaSiNo JSON must be a non-empty list")
    preprocessing_hash = _sha_bytes(preprocessing_version.encode("utf-8"))
    split_hash = _sha_bytes(split_spec.encode("utf-8"))
    rows = []
    seen = set()
    for dialogue in data:
        dialogue_id = str(dialogue.get("dialogue_id", ""))
        logs = dialogue.get("chat_logs")
        if not dialogue_id or not isinstance(logs, list) or not logs:
            raise ValueError("dialogue_id and chat_logs are required")
        event_root = _hmac_hex(pseudonym_key, f"dialogue|{dialogue_id}")
        for index, turn in enumerate(logs):
            speaker = str(turn.get("id", ""))
            text = turn.get("text")
            if not speaker or not isinstance(text, str):
                raise ValueError("each chat log needs id and text")
            person_id = _hmac_hex(pseudonym_key, f"person|{dialogue_id}|{speaker}")
            decision_id = _hmac_hex(pseudonym_key, f"turn|{dialogue_id}|{index}|{speaker}")
            key = (person_id, decision_id)
            if key in seen:
                raise ValueError("duplicate pseudonymous decision")
            seen.add(key)
            obs = {"id": speaker, "text": text, "task_data": turn.get("task_data", {})}
            observation_hash = _sha_bytes(_canonical(obs))
            paraphrase_cluster = _hmac_hex(pseudonym_key, f"text|{_normalise_text(text)}")
            outcome = _outcome_info(dialogue, speaker)
            outcome_hash = _sha_bytes(_canonical(outcome))
            points = outcome.get("points_scored")
            if points is not None and type(points) is not int:
                raise ValueError("points_scored must be an integer when present")
            rows.append(CasinoLedgerRow(
                DATASET_ID, CORPUS_VERSION, LICENSE_ID, SOURCE_URL, PAPER_URL,
                person_id, event_root, decision_id, f"casino:{CORPUS_VERSION}",
                paraphrase_cluster, index, index, len(logs) - 1,
                observation_hash, outcome_hash, points,
                outcome.get("satisfaction"), outcome.get("opponent_likeness"),
                preprocessing_hash, raw_sha, split_hash))
    return tuple(rows)

def validate_casino_rows(rows) -> None:
    seen = set()
    for row in rows:
        d = row.as_dict() if isinstance(row, CasinoLedgerRow) else dict(row)
        if d.get("label_status") != "observed_future" or d.get("synthetic_fixture"):
            raise ValueError("CaSiNo rows must remain observed_future and non-synthetic")
        for key in ("person_id", "event_root", "decision_id", "observation_hash", "outcome_hash", "input_hash", "split_hash", "preprocessing_hash"):
            if not _HEX64.fullmatch(d[key]):
                raise ValueError(f"invalid hash field: {key}")
        if d["available_at"] > d["label_end"] or d["ordinal_index"] < 0:
            raise ValueError("invalid observed time window")
        pair = (d["person_id"], d["decision_id"])
        if pair in seen:
            raise ValueError("duplicate observed row")
        seen.add(pair)

def aggregate_person_dialogue(rows):
    """Collapse utterance rows into one observed ledger row per person×dialogue.

    This remains observational. Bundled hashes preserve the turn-level evidence
    without copying public text into the repository.
    """
    groups = {}
    for row in rows:
        d = row.as_dict() if hasattr(row, "as_dict") else dict(row)
        key = (d["person_id"], d["event_root"])
        if key not in groups:
            groups[key] = {k: d[k] for k in (
                "dataset_id", "corpus_version", "license_id", "source_url",
                "paper_url", "person_id", "event_root", "source_cluster",
                "preprocessing_hash", "input_hash", "split_hash", "label_status",
                "synthetic_fixture")}
            groups[key].update({"decision_count": 0, "first_available": d["available_at"],
                                "last_available": d["available_at"], "_obs": [], "_out": set(),
                                "observed_points": d.get("observed_points"),
                                "satisfaction": d.get("satisfaction"),
                                "opponent_likeness": d.get("opponent_likeness")})
        g = groups[key]
        g["decision_count"] += 1
        g["first_available"] = min(g["first_available"], d["available_at"])
        g["last_available"] = max(g["last_available"], d["available_at"])
        g["_obs"].append(d["observation_hash"])
        g["_out"].add(d["outcome_hash"])
    for g in groups.values():
        g["observation_bundle_hash"] = _sha_bytes("".join(g.pop("_obs")).encode("ascii"))
        g["outcome_bundle_hash"] = _sha_bytes("".join(sorted(g.pop("_out"))).encode("ascii"))
    return tuple(sorted(groups.values(), key=lambda g: (g["person_id"], g["event_root"])))

def write_jsonl(rows, path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            d = row.as_dict() if hasattr(row, "as_dict") else dict(row)
            handle.write(json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")

