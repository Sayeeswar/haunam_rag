"""Send a tiny request to each NVIDIA model in context.py and report time or error.

Run:  python scripts/nvidia_ping.py            (30 s limit per model)
      python scripts/nvidia_ping.py 60         (other limit, in seconds)
"""
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from context import NVIDIA_MODELS  # noqa: E402

load_dotenv(ROOT / ".env")
key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVDIA_BUILD_API_KEY")
if not key:
    sys.exit("No NVIDIA_API_KEY (or NVDIA_BUILD_API_KEY) in .env")
limit = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=key,
                max_retries=0, timeout=limit)

for model in NVIDIA_MODELS:
    print(f"{model:50} ", end="", flush=True)
    start = time.time()
    try:
        resp = client.chat.completions.create(
            model=model, max_tokens=20, temperature=0,
            messages=[{"role": "user", "content": "Reply with the word OK."}])
        text = (resp.choices[0].message.content or "").strip().replace("\n", " ")
        print(f"OK   {time.time() - start:5.1f}s  {text[:40]!r}")
    except Exception as err:  # report every kind of failure
        print(f"FAIL {time.time() - start:5.1f}s  {type(err).__name__}: {str(err)[:120]}")
