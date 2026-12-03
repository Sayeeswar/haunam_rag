"""Estimate the tokens context.py sends and receives (about 4 characters per token)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import context as c  # noqa: E402

recs = [json.loads(l) for l in (ROOT / "data/processed/qa.jsonl").read_text(encoding="utf-8").splitlines()]
by = {r["id"]: r for r in recs}
cand = [r for r in recs if r["same_session_as_prev"] and r["prev_id"] in by]
in_chars = sum(len(c.SYSTEM_PROMPT) + len(c.build_prompt(by[r["prev_id"]], by[r["prev_id"]]["question"], r))
               for r in cand)
out_tokens = sum(len(r["question"]) for r in cand) // 4 + 25 * len(cand)  # rewrite + JSON wrapper
print("calls:", len(cand))
print("input tokens (approx):", in_chars // 4)
print("output tokens (approx, if every question were rewritten):", out_tokens)
