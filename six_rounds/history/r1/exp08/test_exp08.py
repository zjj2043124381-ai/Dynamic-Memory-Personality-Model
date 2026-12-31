import json, subprocess, sys
from pathlib import Path
p=Path(__file__).parent
subprocess.run([sys.executable,str(p/'run_exp08.py')],check=True,capture_output=True,text=True)
r=json.loads((p/'results.json').read_text(encoding='utf-8'))
assert r['status']=='PARTIAL'
assert len(r['grid'])==12
assert len(r['retraction'])==3
for x in r['grid']:
    assert 0<=x['accuracy']<=1 and 0<=x['trigger_rate']<=1
assert r['retraction'][0]['revocation_leak_rate'] > r['retraction'][-1]['revocation_leak_rate']
print('exp08 tests passed')
