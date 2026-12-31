import importlib.util, json, tempfile, unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('casino_proxy',r'D:\codex\casino_proxy_experiment.py')
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
class ProxyTests(unittest.TestCase):
    def test_online_methods_have_same_targets(self):
        logs=[{'text':'a'},{'text':'bb'},{'text':'ccc'},{'text':'dddd'}]
        result=mod.evaluate_dialogue(logs)
        self.assertEqual({v['n'] for v in result.values()},{3})
        self.assertTrue(all(v['mse']>=0 for v in result.values()))
    def test_short_dialogue_is_skipped(self):
        self.assertIsNone(mod.evaluate_dialogue([{'text':'a'}]))
    def test_run_is_observational(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json'; p.write_text(json.dumps([{'dialogue_id':'d','chat_logs':[{'text':'a'},{'text':'bb'}]}]),encoding='utf-8')
            out=mod.run(p)
            self.assertEqual(out['full_read']['n'],1)
if __name__=='__main__': unittest.main()

