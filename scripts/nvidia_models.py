"""List the chat models available with the NVIDIA key in .env (build.nvidia.com).

Run:  python scripts/nvidia_models.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVDIA_BUILD_API_KEY")
if not key:
    sys.exit("No NVIDIA_API_KEY (or NVDIA_BUILD_API_KEY) in .env")

client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=key)
SKIP = ("embed", "rerank", "retriever", "guard", "safety", "reward", "vision", "-vl",
        "clip", "parse", "ocr", "detector", "speech", "asr", "tts")
ids = sorted(m.id for m in client.models.list().data)
chat = [i for i in ids if not any(s in i.lower() for s in SKIP)]
print(f"{len(chat)} likely chat models (of {len(ids)}):")
for i in chat:
    print(" ", i)
