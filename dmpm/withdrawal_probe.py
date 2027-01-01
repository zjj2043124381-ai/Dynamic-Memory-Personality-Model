"""Synthetic, scoped SQLite WAL deletion experiment. No user database input."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

MARKER = b"R37_CANARY_6D401D0B5C49"
STAGES = ("before_commit", "after_commit", "after_checkpoint")
FILES = ("store.db", "store.db-wal", "store.db-shm", "store.db-journal")


def connect(path):
    db = sqlite3.connect(path, isolation_level=None, timeout=.12)
    if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
        raise RuntimeError("WAL unavailable")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA secure_delete=ON")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA wal_autocheckpoint=0")
    if tuple(db.execute("PRAGMA " + k).fetchone()[0] for k in
             ("synchronous", "secure_delete", "foreign_keys")) != (2, 1, 1):
        raise RuntimeError("storage settings unavailable")
    return db


def checkpoint(db):
    return db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0


def prepare(root):
    path = root / FILES[0]
    with closing(connect(path)) as db:
        db.executescript("""
            CREATE TABLE record(id INTEGER PRIMARY KEY, parent INTEGER
                REFERENCES record(id) ON DELETE CASCADE, body BLOB NOT NULL);
            CREATE INDEX content ON record(body);
            CREATE TABLE withdrawn(id INTEGER PRIMARY KEY);
            CREATE TRIGGER prevent_resurrection BEFORE INSERT ON record
            WHEN EXISTS (SELECT 1 FROM withdrawn WHERE id=NEW.id)
            BEGIN SELECT RAISE(ABORT, 'withdrawn'); END;
        """)
        for i in (1, 2, 3):
            db.execute("INSERT INTO record VALUES(?,?,?)",
                       (i, i-1 or None, MARKER + bytes([i]) * 4096))
        db.execute("INSERT INTO record VALUES(4,NULL,?)", (b"keep",))
        if not checkpoint(db):
            raise RuntimeError("failed to establish initial image")
    if MARKER not in path.read_bytes():
        raise RuntimeError("missing positive control")
    (root / "detached.backup").write_bytes(path.read_bytes())
    return path


def withdraw(db):
    db.execute("BEGIN IMMEDIATE")
    db.execute("""
        WITH RECURSIVE descendants(id) AS (
            SELECT 1 UNION SELECT r.id FROM record r JOIN descendants d ON r.parent=d.id
        ) INSERT OR IGNORE INTO withdrawn SELECT id FROM descendants
    """)
    db.execute("DELETE FROM record WHERE id=1")


def live(db):
    return [i for i, in db.execute("SELECT id FROM record ORDER BY id")]


def residue(root):
    return [f for f in FILES if (root / f).exists() and MARKER in (root / f).read_bytes()]


def crashed_writer(root, stage):
    if stage not in STAGES:
        raise ValueError("stage")
    with closing(connect(root / FILES[0])) as db:
        withdraw(db)
        if stage != "before_commit":
            db.execute("COMMIT")
        if stage == "after_checkpoint" and not checkpoint(db):
            raise RuntimeError("checkpoint busy")
        (root / "ready").touch(exist_ok=False)
        # Parent kills only this dedicated process, without SQL or Python cleanup.
        time.sleep(45)


def crash_trial(stage):
    if stage not in STAGES:
        raise ValueError("stage")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        path = prepare(root)
        child = subprocess.Popen([sys.executable, "-B", "-m", "dmpm.withdrawal_probe",
                                  "--child", str(root), stage])
        try:
            until = time.monotonic() + 15
            while not (root / "ready").exists():
                if child.poll() is not None or time.monotonic() > until:
                    raise RuntimeError("child did not reach kill point")
                time.sleep(.02)
            child.kill()
            if child.wait(timeout=10) == 0:
                raise RuntimeError("unexpected normal exit")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
        pre = residue(root)
        with closing(connect(path)) as db:
            expected = [1, 2, 3, 4] if stage == "before_commit" else [4]
            if live(db) != expected or db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise RuntimeError("recovery failure")
            # Re-apply to test idempotence and resolve any precommit crash.
            withdraw(db)
            db.execute("COMMIT")
            for key in (1, 2, 3):
                try:
                    db.execute("INSERT INTO record VALUES(?,NULL,?)", (key, MARKER))
                except sqlite3.IntegrityError as exc:
                    if "withdrawn" not in str(exc):
                        raise
                else:
                    raise RuntimeError("stale id accepted")
            if live(db) != [4] or not checkpoint(db):
                raise RuntimeError("unresolved withdrawal")
            remaining = residue(root)
        with closing(connect(path)) as db:
            if db.execute("SELECT id,body FROM record").fetchall() != [(4, b"keep")]:
                raise RuntimeError("retained content changed")
        return dict(recovered_ids=expected, before_reopen_hits=pre,
                    after_retry_and_checkpoint_hits=remaining, after_close_hits=residue(root),
                    backup_still_contains_marker=MARKER in (root / "detached.backup").read_bytes())


def stale_reader():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        path = prepare(root)
        with closing(connect(path)) as reader, closing(connect(path)) as writer:
            reader.execute("BEGIN")
            live(reader)
            withdraw(writer)
            writer.execute("COMMIT")
            result = dict(old_reader_ids=live(reader), writer_ids=live(writer),
                          checkpoint_busy=not checkpoint(writer), pinned_hits=residue(root))
            reader.execute("ROLLBACK")
            result.update(retry_checkpoint=checkpoint(writer), refreshed_ids=live(reader),
                          drained_hits=residue(root))
        return result


def probe():
    return dict(status="PARTIAL", release_gate="BLOCKED", physical_erasure="BLOCKED",
                sqlite=sqlite3.sqlite_version, stages={k: crash_trial(k) for k in STAGES},
                stale_reader=stale_reader())


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        crashed_writer(Path(sys.argv[2]), sys.argv[3])
    else:
        print(json.dumps(probe(), indent=2, sort_keys=True))
