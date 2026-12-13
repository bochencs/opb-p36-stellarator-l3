import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["CHECK_DIR"])
import judge


result = json.loads(Path(sys.argv[1]).read_text().splitlines()[-1])
report, reward = judge.judged(result)
print("Standalone:", result["score"])
print("Judge:", json.dumps(reward))
