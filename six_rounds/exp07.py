"""CaSiNo split audit. Only aggregate counts leave the process."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

ARCHIVE_SHA256 = "71448281f192ffcecfa05877e0aecb0b2f7c68db763b8cf8dc5f9d1010ece387"
SEED = 20261231  # Match the importer's dialogue-random baseline.
FRACTION = 0.20


def _first_deals(utterances):
    """Keep the first submission only when its immediate response is observed."""
    conversations = defaultdict(list)
    for row in utterances:
        conversations[row["conversation_id"]].append(row)
    for turns in conversations.values():
        for i, turn in enumerate(turns[:-1]):
            event = re.sub(r"[-_\s]+", "-", turn["text"].strip().lower())
            if event != "submit-deal":
                continue
            reply = turns[i + 1]["meta"].get("data")
            if reply in {"accept_deal", "reject_deal", "walk_away"}:
                prefix = {t["speaker"] for t in turns[:i] if t["speaker"] is not None}
                yield dict(dialogue_id=int(turns[0]["meta"]["dialogue_id"]), person_ids=prefix)
            break


def _read_zip(raw):
    """Read the pinned ConvoKit CaSiNo release in memory without exporting records."""
    if sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected archive")
    with ZipFile(BytesIO(raw)) as archive:
        dialogs = json.loads(archive.read("casino-corpus/conversations.json"))
        speakers = json.loads(archive.read("casino-corpus/speakers.json"))
        lines = archive.read("casino-corpus/utterances.jsonl").splitlines()
    records = list(_first_deals(json.loads(line) for line in lines if line))
    counts = dict(dialogs=len(dialogs), speakers=len(speakers), utterances=len(lines),
                  analyzable_dialogues=len(records))
    return counts, records


def _components(pairs):
    """Label dialogue edges by connected component of their speakers."""
    incident = defaultdict(list)
    for row, speakers in pairs.items():
        for speaker in speakers:
            incident[speaker].append(row)
    labels = {}
    for root in sorted(pairs):
        if root in labels:
            continue
        stack = [root]
        while stack:
            row = stack.pop()
            if row in labels:
                continue
            labels[row] = root
            for speaker in pairs[row]:
                stack.extend(incident.pop(speaker, ()))
    return labels


def _holdout(groups, n, target):
    """Closest attainable smaller fold, breaking ties by size then seeded order."""
    def rank(group):
        return sha256(f"{SEED}/{min(group)}".encode()).digest()

    # One predecessor per reachable size. Each whole group can enter once.
    paths = {0: None}
    for group in sorted(groups, key=rank):
        for old in list(paths):
            new = old + len(group)
            if new <= n // 2:
                paths.setdefault(new, (old, group))
        if target in paths:
            break
    sizes = paths.keys() - {0}
    if not sizes:
        return set()
    size = min(sizes, key=lambda k: (abs(k - target), k))
    held = set()
    while size:
        size, group = paths[size]
        held.update(group)
    return held


def _measure(keys, pairs, components, target):
    groups = defaultdict(list)
    for row, key in keys.items():
        groups[key].append(row)
    test = _holdout(groups.values(), len(pairs), target)
    if not test:
        return dict(status="BLOCKED", groups=len(groups), reason="No nonempty split")
    train = pairs.keys() - test
    seen = {p for row in train for p in pairs[row]}
    held = {p for row in test for p in pairs[row]}

    def overlap(labels):
        return len({labels[i] for i in train} & {labels[i] for i in test})

    return dict(groups=len(groups), train_rows=len(train), holdout_rows=len(test),
                holdout_fraction=len(test) / len(pairs), train_speakers=len(seen),
                holdout_speakers=len(held), shared_speakers=len(seen & held),
                exposed_holdout_rows=sum(not seen.isdisjoint(pairs[i]) for i in test),
                shared_pairs=overlap(pairs), shared_components=overlap(components))


def purged_split(pairs):
    """Assign speakers before outcomes and drop edges across the two pools.

    With independent uniform assignments the expected masses are 1/9 test,
    4/9 train and 4/9 discarded. Do not optimize the seed for coverage.
    """
    def is_test(speaker):
        key = f"purge/{SEED}/{speaker}".encode()
        return int(sha256(key).hexdigest(), 16) * 3 < 2 ** 256

    train, test = [], []
    for speakers in pairs.values():
        sides = {is_test(p) for p in speakers}
        if len(sides) == 1:
            (test if True in sides else train).append(speakers)
    seen = set().union(*train)
    held = set().union(*test)
    retained = len(train) + len(test)
    return dict(status="PARTIAL" if train and test else "BLOCKED",
                train_rows=len(train), holdout_rows=len(test),
                discarded_rows=len(pairs) - retained, retained_fraction=retained / len(pairs),
                holdout_fraction_of_retained=len(test) / retained if retained else None,
                shared_speakers=len(seen & held), train_speakers=len(seen),
                holdout_speakers=len(held))


def audit(records):
    """Use dialogue keys and unordered speaker pairs only. No outcomes or times."""
    pairs = {}
    for row in records:
        key, people = row["dialogue_id"], row["person_ids"]
        if key in pairs or len(people) != 2 or len(set(people)) != 2 or not all(people):
            raise ValueError("Expected unique dialogues with two distinct speakers")
        pairs[key] = frozenset(people)
    if len(pairs) < 2:
        raise ValueError("Insufficient dialogues")
    components = _components(pairs)
    target = max(1, round(FRACTION * len(pairs)))
    schemes = dict(random={i: i for i in pairs}, pair=pairs, component=components)
    splits = {k: _measure(v, pairs, components, target) for k, v in schemes.items()}
    return dict(rows=len(pairs), speakers=len(set().union(*pairs.values())),
                seed=SEED, target_fraction=FRACTION, target_rows=target,
                largest_component_rows=max(Counter(components.values()).values()),
                purged=purged_split(pairs), splits=splits)


def run(archive=None):
    if not archive or not Path(archive).is_file():
        return dict(status="BLOCKED", reason="CaSiNo ZIP required")
    try:
        counts, records = _read_zip(Path(archive).read_bytes())
        result = audit(records)
    except (OSError, ValueError):
        return dict(status="BLOCKED", reason="Archive or dialogue validation failed")
    return dict(status="PARTIAL", evidence="CaSiNo observed first-deal dialogues",
                archive_sha256=ARCHIVE_SHA256, counts=counts,
                paired_future_status="BLOCKED", identity_status="PARTIAL",
                withdrawal_status="PARTIAL/BLOCKED", source_holdout="BLOCKED",
                time_holdout="BLOCKED", **result,
                limits="Archive-local speakers, one source, no reliable event times. "
                       "Exposure means at least one speaker also appears in training.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?")
    print(json.dumps(run(parser.parse_args().archive), sort_keys=True))
