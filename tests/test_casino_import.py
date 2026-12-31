import hashlib, json, tempfile, unittest
from pathlib import Path
from dmpm.casino_import import import_casino, validate_casino_rows, write_jsonl, aggregate_person_dialogue

class CasinoImportTests(unittest.TestCase):
    def make_data(self, root):
        data=[{"dialogue_id":"dlg-1","chat_logs":[{"id":"a","text":"Hello!","task_data":{}},{"id":"b","text":"Hi!","task_data":{}}],"participant_info":{"a":{"outcomes":{"points_scored":3,"satisfaction":"Satisfied","opponent_likeness":"Like"}},"b":{"outcomes":{"points_scored":4,"satisfaction":"Very satisfied","opponent_likeness":"Like"}}},"annotations":{}}]
        p=root/'casino.json'; p.write_text(json.dumps(data), encoding='utf-8'); return p
    def test_import_is_observed_and_hashed(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.make_data(Path(d)); rows=import_casino(p,pseudonym_key=b'test-key')
            self.assertEqual(len(rows),2); self.assertTrue(all(r.label_status=='observed_future' for r in rows))
            self.assertTrue(all(len(r.person_id)==64 and len(r.observation_hash)==64 for r in rows))
            self.assertFalse(any('Hello' in json.dumps(r.as_dict()) for r in rows))
            validate_casino_rows(rows)
    def test_key_changes_pseudonyms(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.make_data(Path(d)); a=import_casino(p,pseudonym_key=b'a'); b=import_casino(p,pseudonym_key=b'b')
            self.assertNotEqual(a[0].person_id,b[0].person_id)
    def test_person_dialogue_aggregation(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.make_data(Path(d)); rows=import_casino(p,pseudonym_key=b"test-key"); agg=aggregate_person_dialogue(rows)
            self.assertEqual(len(agg),2); self.assertEqual(sum(x["decision_count"] for x in agg),2)
            self.assertTrue(all(len(x["observation_bundle_hash"])==64 for x in agg))

    def test_output_and_reject_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.make_data(Path(d)); rows=import_casino(p,pseudonym_key=b'test-key'); out=Path(d)/'rows.jsonl'; write_jsonl(rows,out)
            self.assertEqual(len(out.read_text(encoding='utf-8').splitlines()),2)
            bad=rows[0].as_dict(); bad['synthetic_fixture']=True
            with self.assertRaises(ValueError): validate_casino_rows([bad])
if __name__=='__main__': unittest.main()

