"""List OpenRouter's free models (ids ending in ":free"), largest context first.

Uses the public model list; no API key needed.
Run:  python scripts/free_models.py
"""
import json
import urllib.request

URL = "https://openrouter.ai/api/v1/models"

with urllib.request.urlopen(URL, timeout=30) as resp:
    models = json.load(resp)["data"]

free = [m for m in models if m["id"].endswith(":free")]
free.sort(key=lambda m: m.get("context_length") or 0, reverse=True)
print(f"{len(free)} free models (of {len(models)})\n")
for m in free:
    params = m.get("supported_parameters") or []
    temp = "temp" if "temperature" in params else "    "
    print(f"{m['id']:60} ctx={m.get('context_length') or '?':>8}  {temp}  {m.get('name', '')}")
