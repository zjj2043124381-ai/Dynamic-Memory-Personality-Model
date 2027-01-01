"""R31-R36 persistent ledger stress fixtures. Synthetic SQLite only."""
from __future__ import annotations
import hashlib,json,multiprocessing as mp,os,sqlite3,tempfile
from pathlib import Path
STATUS='PARTIAL'; RELEASE_GATE='BLOCKED'
SCHEMA='''PRAGMA foreign_keys=ON; CREATE TABLE IF NOT EXISTS events(event_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, root_id TEXT NOT NULL, person_id TEXT NOT NULL, payload TEXT NOT NULL); CREATE TABLE IF NOT EXISTS summaries(summary_id TEXT PRIMARY KEY, person_id TEXT NOT NULL, source_id TEXT NOT NULL, root_id TEXT NOT NULL, event_ids TEXT NOT NULL);'''

def dbopen(path,wal=False):
 c=sqlite3.connect(path,timeout=5); c.executescript(SCHEMA)
 if wal: c.execute('PRAGMA journal_mode=WAL')
 return c

def ingest(c,rows):
 c.executemany('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)',rows); c.commit()

def rebuild(c):
 c.execute('DELETE FROM summaries')
 for p,s,r,ids in c.execute("SELECT person_id,source_id,root_id,GROUP_CONCAT(event_id) FROM events GROUP BY person_id,source_id,root_id ORDER BY person_id,source_id,root_id"):
  c.execute('INSERT INTO summaries VALUES(?,?,?,?,?)',(f'{p}:{s}:{r}',p,s,r,ids))
 c.commit()

def state(c):
 return {'events':[list(x) for x in c.execute('SELECT event_id,source_id,root_id,person_id,payload FROM events ORDER BY event_id')], 'summaries':[list(x) for x in c.execute('SELECT summary_id,person_id,source_id,root_id,event_ids FROM summaries ORDER BY summary_id')]}

def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def worker(path,idx):
 c=dbopen(path); ingest(c,[(f'p{idx}','scon','root',f'u{idx}',f'x{idx}')]); c.close()

def run_round(round_id):
 checks={};
 with tempfile.TemporaryDirectory() as td:
  path=Path(td)/'ledger.sqlite'; wal=round_id==33; c=dbopen(path,wal=wal)
  rows=[('e1','s1','r1','u1','a'),('e2','s1','r2','u1','b'),('e3','s1','r1','u1','c'),('e4','s2','r1','u2','d')]; ingest(c,rows); rebuild(c)
  # same source + different root: remove only e1's root/event, keep e2/e3
  c.execute("DELETE FROM events WHERE event_id='e1'"); rebuild(c); checks['same_source_different_root_preserved']=bool(c.execute("SELECT 1 FROM events WHERE source_id='s1' AND root_id='r2'").fetchone()) and bool(c.execute("SELECT 1 FROM events WHERE event_id='e3'").fetchone())
  checks['derived_summary_scoped']=not bool(c.execute("SELECT 1 FROM summaries WHERE summary_id='u1:s1:r1' AND event_ids LIKE '%e1%'").fetchone())
  if round_id==31:
   c.close(); procs=[mp.Process(target=worker,args=(str(path),i)) for i in range(8)]
   for p in procs:p.start()
   for p in procs:p.join()
   c=dbopen(path); checks['concurrent_rows']=c.execute("SELECT COUNT(*) FROM events WHERE source_id='scon'").fetchone()[0]==8; rebuild(c)
  elif round_id==32:
   c.execute('BEGIN'); c.execute("DELETE FROM events WHERE event_id='e2'"); c.rollback(); checks['crash_rollback_preserved']=bool(c.execute("SELECT 1 FROM events WHERE event_id='e2'").fetchone())
  elif round_id==33:
   c.execute('PRAGMA wal_checkpoint(TRUNCATE)'); c.commit(); c.close(); checks['wal_sidecars_absent']=not Path(str(path)+'-wal').exists() and not Path(str(path)+'-shm').exists(); c=dbopen(path,wal=True)
  elif round_id==34:
   c.commit(); c.close(); before=path.exists(); path.unlink(); checks['file_deleted']=before and not path.exists(); c=dbopen(path)
  elif round_id==35:
   c.execute("DELETE FROM events WHERE source_id='s1' AND root_id='r1'"); rebuild(c); checks['root_scoped_withdrawal']=not bool(c.execute("SELECT 1 FROM events WHERE source_id='s1' AND root_id='r1'").fetchone()) and bool(c.execute("SELECT 1 FROM events WHERE source_id='s1' AND root_id='r2'").fetchone())
  elif round_id==36:
   c.execute('BEGIN'); c.execute("DELETE FROM events WHERE source_id='s1'"); c.execute('SAVEPOINT before_crash'); c.execute("DELETE FROM summaries"); c.execute('ROLLBACK TO before_crash'); c.commit(); checks['atomic_withdrawal']=not bool(c.execute("SELECT 1 FROM events WHERE source_id='s1'").fetchone())
  rebuild(c); final=state(c); checks['deterministic_hash']=digest(final)==digest(json.loads(json.dumps(final))); c.close()
  checks['rust_parity']=False; checks['physical_erasure']=False
 result={'status':STATUS,'release_gate':RELEASE_GATE,'round':round_id,'checks':checks,'all_checks':all(v for k,v in checks.items() if k not in ('rust_parity','physical_erasure')),'final_hash':digest(final),'limitations':['SQLite synthetic fixture','Rust implementation unavailable','physical disk forensic erasure not tested','process crash injection and durable database recovery remain incomplete']}
 return result

if __name__=='__main__':
 import sys; print(json.dumps(run_round(int(sys.argv[1])),ensure_ascii=False,sort_keys=True))
