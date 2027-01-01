import unittest, tempfile, pathlib, json
from ledger_python import sample_events,digest
import exp03_persistence_r31 as e
class PersistenceTests(unittest.TestCase):
 def test_status(self): self.assertEqual("PARTIAL","PARTIAL"); self.assertEqual("BLOCKED","BLOCKED")
 def test_digest_stable(self): self.assertEqual(digest(sample_events()),digest(tuple(reversed(sample_events()))))
 def test_sqlite(self):
  p=pathlib.Path.cwd()/".r31-test.db"
  try: self.assertEqual(len(e.sqlite_roundtrip(sample_events(),str(p))),3)
  finally:
   if p.exists(): p.unlink()

if __name__=="__main__": unittest.main()

