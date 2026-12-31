import json
from pathlib import Path
from build_casino_ledger import build, load_manifest

ROOT=Path(__file__).parent
MANIFEST=Path(r'inputs/casino_observed_manifest.json')

def test_bundle_is_observational_and_partitioned(tmp_path):
    result=build(MANIFEST,tmp_path)
    assert result['status']=='PARTIAL'
    assert result['paired_future_status']=='BLOCKED'
    rows=(tmp_path/'observed_person_ledger.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(rows)==1016
    parsed=[json.loads(x) for x in rows]
    assert all(x['label_status']=='observed' for x in parsed)
    assert all(x['paired_future_status']=='BLOCKED' for x in parsed)
    assert {x['split'] for x in parsed}=={'train','holdout'}

def test_synthetic_withdrawal_has_explicit_lineage_and_status(tmp_path):
    build(MANIFEST,tmp_path)
    fixture=json.loads((tmp_path/'synthetic_withdrawal_fixture.json').read_text(encoding='utf-8'))
    assert fixture['status']=='PARTIAL'
    assert all('event_id' in e and 'parent_id' in e for e in fixture['events'])
    assert [x['kind'] for x in fixture['operations']]==['retain','withdraw','restore']
    assert fixture['limitations']
