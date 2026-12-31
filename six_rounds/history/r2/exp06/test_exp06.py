import json, subprocess, sys
from pathlib import Path

def test_outputs():
    out=Path(__file__).with_name('results.json')
    if not out.exists(): subprocess.check_call([sys.executable,str(Path(__file__).with_name('run_exp06.py'))],cwd=out.parent)
    d=json.loads(out.read_text())
    assert d['status']=='PARTIAL' and d['synthetic_only'] is True
    assert d['train_persons']==60 and d['test_persons']==60
    assert set(d['arms'])=={'no_memory','full_read_equal_budget','online_q','action_window','dynamic_pause_restore'}
    assert len(d['seed_list'])==3
    assert all(v['mean_reads']<=8.0+1e-9 for v in d['arms'].values())
    assert all('ci_vs_full_read_equal_budget' in r for r in d['per_seed'])
if __name__=='__main__': test_outputs(); print('exp06 tests passed')
