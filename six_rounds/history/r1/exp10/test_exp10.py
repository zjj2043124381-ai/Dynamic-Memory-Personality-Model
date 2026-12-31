import json, subprocess, sys
from pathlib import Path
p=Path(__file__).parent
subprocess.run([sys.executable,str(p/'run_exp10.py')],check=True,cwd=p)
r=json.loads((p/'report.json').read_text(encoding='utf-8'))
assert r['status']=='PARTIAL'
assert r['n_persons']==120
assert r['persistent_personality_identification']['trait_estimate_corr'] > 0.5
assert 'synthetic_only' in r['blockers']
print('exp10 tests passed')
