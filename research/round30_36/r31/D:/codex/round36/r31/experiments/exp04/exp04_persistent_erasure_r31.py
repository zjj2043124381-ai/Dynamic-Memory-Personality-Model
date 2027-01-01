import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from exp04_persistent_common import run_round
ROUND=31
if __name__ == '__main__':
    print(json.dumps(run_round(ROUND), ensure_ascii=False, sort_keys=True))

