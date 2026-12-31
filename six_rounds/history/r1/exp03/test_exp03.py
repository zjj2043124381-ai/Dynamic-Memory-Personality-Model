import json, subprocess, sys
from pathlib import Path
p=Path(__file__).with_name('summary.json')
s=json.loads(p.read_text())
assert s['status']=='PARTIAL' and s['synthetic_only']
assert s['n_persons']==96 and s['read_budget']==8
assert set(s['arms'])=={'no_memory','full_read','dynamic_q','action_window','context_window','tri_mechanism'}
for row in s['arms'].values(): assert row['mean_reads_test'] <= s['read_budget']
assert s['tuned_context_window'] in (2,4,8,12,16)
print('exp03 tests passed')
