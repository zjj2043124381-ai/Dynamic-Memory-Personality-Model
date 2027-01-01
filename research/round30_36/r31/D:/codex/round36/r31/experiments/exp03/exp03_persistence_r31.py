import sqlite3
from ledger_python import *
def sqlite_roundtrip(events, db):
 c=sqlite3.connect(db); c.execute("create table if not exists events (id text primary key, payload text, withdrawn integer)")
 for e in events:
  c.execute("insert or replace into events values (?,?,?)",(e.event_id,canonical_events((e,)).decode(),int(e.withdrawn)))
 c.commit(); rows=c.execute("select payload from events where withdrawn=0 order by id").fetchall(); c.close(); return tuple(rows)

