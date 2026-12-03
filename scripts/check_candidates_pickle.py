"""Can the app's LLM candidates be sent to a worker process? (offline: no API call)"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import llm  # noqa: E402

cands = llm.candidates_for(("openai", "gpt-5"), [llm.BY_NAME["openai"]])
back = pickle.loads(pickle.dumps(cands))
print(cands, "->", back, "OK" if back == cands else "DIFFERENT")
