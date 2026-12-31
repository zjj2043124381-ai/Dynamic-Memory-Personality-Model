import json, subprocess, sys, unittest
from pathlib import Path
class TestRound6Exp05(unittest.TestCase):
 def setUp(self): self.d=Path(__file__).resolve().parent
 def test_run_and_schema(self):
  subprocess.run([sys.executable,'run_exp05.py'],cwd=self.d,check=True)
  r=json.loads((self.d/'results.json').read_text())
  self.assertEqual(r['status'],'PARTIAL'); self.assertEqual(r['evidence'],'synthetic_only'); self.assertEqual(len(r['grid']),5*6*20); self.assertEqual(r['judge_transcript_count'],5*6*600); self.assertTrue((self.d/'judge_transcripts.jsonl.gz').exists()); self.assertEqual(len(r['cost_ledger']),5*6*20)
  self.assertEqual(r['model_id'],'synthetic-agent-protocol-v1'); self.assertEqual(r['judge_transcript_count'],18000)
 def test_replay_determinism(self):
  before=(self.d/'results.json').read_bytes(); subprocess.run([sys.executable,'run_exp05.py'],cwd=self.d,check=True); after=(self.d/'results.json').read_bytes(); self.assertEqual(before,after)
if __name__=='__main__': unittest.main()

