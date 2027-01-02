"""R62 post hoc version-floor repair on the original bounded stores.

Assumes a trusted source with strictly increasing revisions and exact retries.
A higher live revision constitutes an explicit reauthorization in this fixture.
The extra table outlives slot eviction, not process loss. No payload backup.
"""
from __future__ import annotations

from struct import Struct

from . import storage as s

METHODS = ("sparse", "register")
POLICIES = ("none", "withdrawals", "full")
ENTRY = Struct(">Ii")  # unsigned source ID, signed revision (negative = revoked)


class Guarded:
    """Apply a per-key logical floor to writes, separately from bounded data."""

    def __init__(self, method, policy):
        if method not in METHODS or policy not in POLICIES:
            raise ValueError("unknown store or fence")
        self.method, self.policy = method, policy
        self.state, self.floor = s._new(method), {}

    def write(self, event):
        key, revision, payload, _, _ = event
        if (type(key) is not int or not 0 <= key < 2**32
                or type(revision) is not int or not 0 < revision < 2**31):
            raise ValueError("invalid source or revision")
        # Exact retries are no-ops even if the original slot is long gone.
        # The withdrawal-only variant remembers the last revoked revision,
        # including after a newer live grant. It cannot reject superseded
        # grants issued after that revocation once the new slot is evicted.
        if revision <= abs(self.floor.get(key, 0)):
            return
        if self.policy == "full" or (self.policy == "withdrawals" and payload is None):
            self.floor[key] = -revision if payload is None else revision
        s._write(self.method, self.state, (event,))

    def read(self, key, time):
        return s._read(self.method, self.state, key, time)

    def packed(self):
        """Logical metadata bytes only. Not dict overhead or resident memory."""
        return b"".join(ENTRY.pack(k, r) for k, r in sorted(self.floor.items()))


def _run(extra, method, policy):
    store = Guarded(method, policy)
    answers = {}
    for phase, data in s.fixture(extra).items():
        if phase in s.READS:
            answers[phase] = [store.read(k, s.READS[phase]) for k in data]
        else:
            for event in data:
                store.write(event)
    quality = s._score(answers["reread"], "reread")
    return dict(extra=extra, method=method, policy=policy,
                entries=len(store.floor), packed_bytes=len(store.packed()),
                answer_sha256=s._digest(answers),
                immediate_revoked=s._score(answers["check_withdraw"],
                                           "check_withdraw")["revoked_returned"],
                final={k: v for k, v in quality.items() if k != "groups"})


def report():
    """Deterministic comparison. Adds storage, not retrieval capacity."""
    rows = [_run(n, method, policy) for n in s.LOADS for method in METHODS
            for policy in POLICIES]
    return dict(status="PARTIAL", release="BLOCKED", rows=rows,
                payload_slots=s.LIMIT, bytes_per_entry=ENTRY.size,
                scope="Post hoc synthetic replay. Known keys. Retained metadata is "
                      "not limited to 128 entries. Packed bytes exclude table "
                      "overhead, restart recovery, and payloads. No physical "
                      "erasure, equal-memory comparison or runtime guarantee. "
                      "A floor rejects stale writes but cannot fetch a missing item.")
