"""Make follow-up questions understandable on their own.

Many questions lean on the one before ("Swami, Then how to gain control of mind?").
Every question asked in the same session as the previous one is checked by an LLM:
does it depend on the previous exchange, and if so, what is a standalone version?
The original wording is kept for display; embed.py embeds the standalone version.

How the work is done:
  - Batches: the questions of one session are sent together (up to --batch-size per
    call) with the dialogue leading up to them, so the model sees whole chains
    (Q148 -> Q149 -> Q150) and far fewer calls are needed.
  - Providers in parallel: one worker per provider (OpenRouter, NVIDIA, OpenAI) takes batches
    from a shared queue at the same time. Each has its own list of models and falls
    back to the next model when one fails. A provider that runs into its rate limit
    hands its batch back and stops; the other carries on.

Input : data/processed/qa.jsonl            (from ingest.py)
Output: data/processed/qa_context.jsonl    same records with these fields filled:
          depends_on_previous  True / False, or None if not checked yet
          standalone_question  the rewrite, only when depends_on_previous is True
Cache : data/processed/context_cache.json  one entry per question; a question is only
        sent again when its text, the previous question/answer or the prompt change.

Keys in .env (a provider without a key is skipped):
  OPENROUTER_API_KEY=...
  NVIDIA_API_KEY=...            (NVDIA_BUILD_API_KEY is accepted too)
  OPENAI_API_KEY=...            (paid: a few cents for the whole task)
Models: the lists below, or OPENROUTER_MODELS / NVIDIA_MODELS / OPENAI_MODELS=a,b in .env.

Run:  python src/context.py --dry-run      show the batches and the first prompt
      python src/context.py --limit 5      send at most 5 batches
      python src/context.py                check everything not cached yet
      python src/context.py --only nvidia  use one provider (e.g. when another's limit is used up)
      python src/context.py --only nvidia --only openai
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from openai import NotFoundError, OpenAI, OpenAIError, RateLimitError

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
QA_PATH = PROC / "qa.jsonl"
OUT_PATH = PROC / "qa_context.jsonl"
CACHE_PATH = PROC / "context_cache.json"

PROMPT_VERSION = 2         # bump when SYSTEM_PROMPT changes in a way that needs a re-run
BATCH_SIZE = 6             # questions checked per call
ANSWER_CHARS = 1200        # longer answers are cut to their start and end
MAX_ATTEMPTS = 2           # per model, before falling back to the next one
MAX_TOKENS = 4096
CALL_TIMEOUT = 120         # seconds; a model that hangs longer counts as failed

# OpenRouter free models, in order of preference (ranked by size and family).
OPENROUTER_MODELS = [
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-26b-a4b-it:free",
    "baidu/ernie-5.5-flash-preview:free",
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "recursive/flint-v1.0:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "liquid/lfm-3-1.7b:free",
    "scaledown/toolcall:free",
]
# NVIDIA (build.nvidia.com, free developer tier) general chat models, in order of
# preference; from `python scripts/nvidia_models.py`, ordered by `scripts/nvidia_ping.py`
# (models that answered directly first). Removed after the ping test: kimi-k3.1-pro and
# glm-5.3-flash (no answer within 30 s), gemma-3-12b-it and gemma-3-4b-it (404).
NVIDIA_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b",
    "minimaxai/minimax-m3.1-flash",
    "mistralai/mistral-large-4-1t-a52b",
    "stepfun-ai/step-5-preview",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
]


# OpenAI (paid): gpt-4o-mini, $0.15 in / $0.60 out per 1M tokens (OpenAI's pricing
# page). The whole task is about 124k tokens in and 11k out: about $0.03.
OPENAI_MODELS = [
    "gpt-4o-mini",
]

DEFAULT_PARAMS = {"temperature": 0, "max_tokens": MAX_TOKENS}


@dataclass
class Provider:
    name: str
    base_url: str | None           # None: the OpenAI default
    key_envs: tuple[str, ...]      # first one set in .env is used
    models_env: str
    models: list[str]
    delay: float                   # seconds between calls (stay under per-minute limits)
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))   # per-call settings


PROVIDERS = [
    # Free models: 20 requests/minute, 50/day (1000/day once >= $10 of credits bought).
    Provider("openrouter", "https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",),
             "OPENROUTER_MODELS", OPENROUTER_MODELS, delay=3.5),
    Provider("nvidia", "https://integrate.api.nvidia.com/v1",
             ("NVIDIA_API_KEY", "NVDIA_BUILD_API_KEY"), "NVIDIA_MODELS", NVIDIA_MODELS, delay=2.0),
    # gpt-4o-mini takes the default settings. Newer OpenAI models (gpt-5 family) reject
    # temperature=0 and max_tokens; for those use params={"max_completion_tokens": MAX_TOKENS}.
    Provider("openai", None, ("OPENAI_API_KEY",), "OPENAI_MODELS", OPENAI_MODELS, delay=0.5),
]

SYSTEM_PROMPT = """\
You prepare questions from a book of spiritual teachings for a search index. The book \
is a dialogue: seekers ask "Swami" questions and receive answers. Some questions only \
make sense after the questions and answers before them.

You get part of one session of the dialogue, in order, and a list of question ids to \
check. For each checked question decide:
1. depends_on_previous: true if the question cannot be fully understood on its own \
(it refers back with words like "then", "so", "that", "it", "this", or it continues \
the earlier topic without naming it). false if it is clear by itself.
2. standalone_question: if true, rewrite the question so it is clear by itself. Keep \
the asker's meaning and wording as far as possible, keep Sanskrit terms as written, add \
only the context needed from the earlier dialogue, do not answer the question, and leave \
out the address "Swami". If false, return an empty string.

Reply with JSON only, one entry per checked question:
{"results": [{"id": "q12", "depends_on_previous": true, "standalone_question": "..."}]}"""

log = logging.getLogger("context")


# ------------------------------------------------------------------------- batches


@dataclass
class Batch:
    dialogue: list[dict]   # records shown, in order; the first is the context before targets[0]
    targets: list[dict]    # records to check
    failed_by: set[str] = field(default_factory=set)   # providers that couldn't do it

    @property
    def label(self) -> str:
        ids = [t["id"] for t in self.targets]
        return ids[0] if len(ids) == 1 else f"{ids[0]}..{ids[-1]}"


def shorten(text: str, limit: int = ANSWER_CHARS) -> str:
    """Keep the start and end of a long answer; a follow-up usually picks up on its end."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half].rstrip() + " [...] " + text[-half:].lstrip()


def session_runs(records: list[dict]) -> list[list[dict]]:
    """Split the questions into runs of consecutive questions from one session."""
    runs: list[list[dict]] = []
    for rec in records:
        if runs and rec["same_session_as_prev"] and rec["prev_id"] == runs[-1][-1]["id"]:
            runs[-1].append(rec)
        else:
            runs.append([rec])
    return runs


def make_batches(records: list[dict], size: int) -> list[Batch]:
    """Every question after the first of its session is a target; chunk them per session."""
    batches = []
    for run in session_runs(records):
        for start in range(1, len(run), size):
            end = min(start + size, len(run))
            batches.append(Batch(dialogue=run[start - 1:end], targets=run[start:end]))
    return batches


def build_prompt(batch: Batch) -> str:
    lines = ["Dialogue (one session, in order):", ""]
    last = batch.dialogue[-1]["id"]
    for rec in batch.dialogue:
        lines.append(f"[{rec['id']}] Question: {rec['question']}")
        if rec["id"] != last:   # the last answer can't matter for any checked question
            lines.append(f"Answer: {shorten(rec['answer'])}")
        lines.append("")
    lines.append("Check these questions: " + ", ".join(t["id"] for t in batch.targets))
    return "\n".join(lines)


def same_question(original: str, rewrite: str) -> bool:
    """True when a 'rewrite' only drops "Swami", punctuation or capitals: not a real rewrite."""
    def norm(text: str) -> str:
        text = re.sub(r"\bswami\b", "", text, flags=re.IGNORECASE)
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return norm(original) == norm(rewrite)


def cache_key(rec: dict, prev: dict) -> str:
    """Depends only on what decides this question's result, not on the batch or model."""
    text = f"{PROMPT_VERSION}\n{prev['question']}\n{shorten(prev['answer'])}\n{rec['question']}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -------------------------------------------------------------------------- calls


def parse_reply(text: str, ids: list[str]) -> dict[str, tuple[bool, str]]:
    """Pull {"results": [...]} (or a bare [...]) out of the reply and check every id is there."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)   # reasoning models
    obj, arr = text.find("{"), text.find("[")
    if arr >= 0 and (obj < 0 or arr < obj):
        items = json.loads(text[arr:text.rfind("]") + 1])
    elif obj >= 0:
        data = json.loads(text[obj:text.rfind("}") + 1])
        items = data.get("results") if isinstance(data, dict) else None
    else:
        raise ValueError(f"no JSON in reply: {text[:200]!r}")
    if not isinstance(items, list):
        raise ValueError(f"no results list in reply: {text[:200]!r}")

    out: dict[str, tuple[bool, str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        qid = str(item.get("id", "")).strip().strip("[]").lower()
        if qid not in ids:
            continue
        depends = item.get("depends_on_previous")
        if not isinstance(depends, bool):
            raise ValueError(f"{qid}: depends_on_previous is not true/false: {item!r}")
        standalone = str(item.get("standalone_question") or "").strip()
        if depends and not standalone:
            raise ValueError(f"{qid}: depends_on_previous is true but no rewrite")
        out[qid] = (depends, standalone)
    missing = [i for i in ids if i not in out]
    if missing:
        raise ValueError(f"no result for {', '.join(missing)}")
    return out


def ask(client: OpenAI, model: str, prompt: str, ids: list[str],
        params: dict | None = None) -> dict[str, tuple[bool, str]]:
    """Call one model, retrying on transient errors and unusable replies.

    Rate limits (429) and unknown models (404) are raised at once: retrying the same
    model won't help, the next model should take over.
    """
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": prompt}],
                **(DEFAULT_PARAMS if params is None else params),
            )
            if not resp.choices:
                raise ValueError("empty response")
            return parse_reply(resp.choices[0].message.content or "", ids)
        except (RateLimitError, NotFoundError):
            raise
        except (OpenAIError, ValueError, json.JSONDecodeError) as err:
            if attempt == MAX_ATTEMPTS:
                raise
            log.warning("%s: attempt %d failed (%s); retrying", model, attempt, err)
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


class AllModelsFailed(Exception):
    def __init__(self, rate_limited: bool):
        super().__init__("all models failed")
        self.rate_limited = rate_limited


def ask_with_fallback(client: OpenAI, models: list[str], start: int, prompt: str,
                      ids: list[str], tag: str, dead: set[str],
                      params: dict | None = None) -> tuple[dict[str, tuple[bool, str]], int]:
    """Try the models in turn, beginning with models[start] (the last one that worked).

    Models the provider doesn't know (404) are added to `dead` and skipped from then on.
    AllModelsFailed.rate_limited is True when no usable model is left this run: every
    remaining one is rate limited, or none remain.
    """
    rate_limited = True
    for step in range(len(models)):
        i = (start + step) % len(models)
        if models[i] in dead:
            continue
        log.info("[%s] sending %s to %s ...", tag, ids[0] if len(ids) == 1
                 else f"{ids[0]}..{ids[-1]}", models[i])
        try:
            return ask(client, models[i], prompt, ids, params), i
        except RateLimitError as err:
            log.warning("[%s] %s: rate limited (%s); trying the next model", tag, models[i], err)
        except NotFoundError as err:
            dead.add(models[i])
            log.warning("[%s] %s: not available (%s); dropped for this run", tag, models[i], err)
        except (OpenAIError, ValueError, json.JSONDecodeError) as err:
            rate_limited = False
            log.warning("[%s] %s: failed (%s); trying the next model", tag, models[i], err)
    raise AllModelsFailed(rate_limited)


# ------------------------------------------------------------------------ workers


class Store:
    """The cache, shared by the workers; saved to disk after every batch."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.lock = threading.Lock()

    def get(self, rec: dict, prev: dict) -> dict | None:
        hit = self.data.get(rec["id"])
        if not hit:
            return None
        # Entries from the earlier one-question-per-call version have no "v"; keep them.
        if "v" not in hit or hit["key"] == cache_key(rec, prev):
            return hit
        return None

    def put(self, batch: Batch, results: dict, by_id: dict, provider: str, model: str) -> None:
        with self.lock:
            for rec in batch.targets:
                depends, standalone = results[rec["id"]]
                self.data[rec["id"]] = {
                    "v": PROMPT_VERSION, "key": cache_key(rec, by_id[rec["prev_id"]]),
                    "provider": provider, "model": model,
                    "depends_on_previous": depends, "standalone_question": standalone}
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1),
                                 encoding="utf-8")


@dataclass
class Shared:
    work: queue.Queue
    store: Store
    by_id: dict
    stop: threading.Event
    limit: int | None
    total: int
    sent: int = 0
    done: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def take_slot(self) -> bool:
        """Count a batch against --limit; False once the limit is used up."""
        with self.lock:
            if self.limit is not None and self.sent >= self.limit:
                return False
            self.sent += 1
            return True


def worker(provider: Provider, client: OpenAI, models: list[str], shared: Shared,
           n_providers: int) -> None:
    current, calls, skipped = 0, 0, 0
    dead: set[str] = set()   # models this provider doesn't have
    while not shared.stop.is_set():
        try:
            batch = shared.work.get_nowait()
        except queue.Empty:
            return
        if provider.name in batch.failed_by:
            # Another provider may still manage it: give it back, unless every provider
            # failed it (then it stays unchecked). Stop once only such batches are left.
            if len(batch.failed_by) < n_providers:
                shared.work.put(batch)
            skipped += 1
            if skipped > shared.work.qsize():
                return
            continue
        skipped = 0
        if not shared.take_slot():
            shared.work.put(batch)
            return
        if calls and shared.stop.wait(provider.delay):
            shared.work.put(batch)
            return
        ids = [t["id"] for t in batch.targets]
        try:
            results, current = ask_with_fallback(client, models, current, build_prompt(batch),
                                                 ids, provider.name, dead, provider.params)
        except AllModelsFailed as err:
            batch.failed_by.add(provider.name)
            shared.work.put(batch)
            if err.rate_limited:
                log.warning("[%s] no usable model left (rate limited: daily limit reached?); "
                            "this provider stops. %s goes back to the queue.",
                            provider.name, batch.label)
                return
            log.warning("[%s] no model could handle %s; leaving it to another provider",
                        provider.name, batch.label)
            continue
        calls += 1
        shared.store.put(batch, results, shared.by_id, provider.name, models[current])
        with shared.lock:
            shared.done += 1
            done = shared.done
        dependent = [f"{q}: {s}" for q, (d, s) in results.items() if d]
        log.info("[%s] %s done with %s (%d/%d batches)%s", provider.name, batch.label,
                 models[current], done, shared.total,
                 "".join(f"\n    {line}" for line in dependent))


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, help="send at most this many batches")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help=f"questions per call (default {BATCH_SIZE})")
    parser.add_argument("--dry-run", action="store_true", help="show the batches and stop")
    parser.add_argument("--only", choices=[p.name for p in PROVIDERS], action="append",
                        help="use only this provider (repeat for several; default: all)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)   # no line per request
    load_dotenv(ROOT / ".env")

    records = [json.loads(line) for line in QA_PATH.read_text(encoding="utf-8").splitlines()]
    by_id = {r["id"]: r for r in records}
    store = Store(CACHE_PATH)
    batches = make_batches(records, args.batch_size)
    targets = [t for b in batches for t in b.targets]
    todo = [b for b in batches
            if any(store.get(t, by_id[t["prev_id"]]) is None for t in b.targets)]
    log.info("%d questions to check in %d batches; %d batches still to do",
             len(targets), len(batches), len(todo))

    if args.dry_run:
        if todo:
            print(f"--- first batch to do: {todo[0].label} ---\nSYSTEM:\n{SYSTEM_PROMPT}"
                  f"\n\nUSER:\n{build_prompt(todo[0])}")
        return

    workers = []
    shared = Shared(work=queue.Queue(), store=store, by_id=by_id, stop=threading.Event(),
                    limit=args.limit, total=len(todo))
    for b in todo:
        shared.work.put(b)
    active = []
    for p in PROVIDERS:
        if args.only and p.name not in args.only:
            log.info("[%s] not used this run (--only)", p.name)
            continue
        key = next((os.environ[k] for k in p.key_envs if os.environ.get(k)), None)
        env_models = [m.strip() for m in os.environ.get(p.models_env, "").split(",") if m.strip()]
        models = env_models or p.models
        if p.name == "openrouter":
            # Free models only: never send a call that OpenRouter would bill.
            paid = [m for m in models if not m.endswith(":free")]
            if paid:
                log.warning("[openrouter] ignoring models that are not free: %s", ", ".join(paid))
            models = [m for m in models if m.endswith(":free")]
        if not key or not models:
            log.warning("[%s] skipped: %s", p.name,
                        "no API key in .env" if not key else f"no models (set {p.models_env})")
            continue
        # No retries inside the client: ask() retries, and a busy model should hand
        # over to the next one at once.
        client = OpenAI(base_url=p.base_url, api_key=key, max_retries=0, timeout=CALL_TIMEOUT)
        log.info("[%s] models, in order: %s", p.name, ", ".join(models))
        active.append((p, client, models))
    if not active:
        sys.exit("No provider available: add OPENROUTER_API_KEY and/or NVIDIA_API_KEY to .env.")

    for p, client, models in active:
        t = threading.Thread(target=worker, args=(p, client, models, shared, len(active)),
                             name=p.name, daemon=True)
        t.start()
        workers.append(t)
    try:
        while any(t.is_alive() for t in workers):
            for t in workers:
                t.join(timeout=0.5)
    except KeyboardInterrupt:
        log.warning("stopped by you (Ctrl+C); finishing the calls in progress...")
        shared.stop.set()
        for t in workers:
            t.join(timeout=60)

    # Write every record, with whatever is in the cache. A "rewrite" that only drops
    # "Swami"/punctuation means the question was clear by itself: count it as standalone.
    checked = dependent = trivial = 0
    target_ids = {t["id"] for t in targets}
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for rec in records:
            rec = dict(rec)
            hit = store.get(rec, by_id[rec["prev_id"]]) if rec["id"] in target_ids else None
            if rec["id"] not in target_ids:
                rec["depends_on_previous"], rec["standalone_question"] = False, None
            elif hit is None:
                rec["depends_on_previous"], rec["standalone_question"] = None, None
            else:
                checked += 1
                depends = hit["depends_on_previous"]
                if depends and same_question(rec["question"], hit["standalone_question"]):
                    depends = False
                    trivial += 1
                dependent += depends
                rec["depends_on_previous"] = depends
                rec["standalone_question"] = hit["standalone_question"] if depends else None
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    log.info("batches sent this run: %d", shared.done)
    log.info("rewrites that only dropped 'Swami'/punctuation, counted as standalone: %d", trivial)
    log.info("checked %d/%d questions, %d depend on the previous one%s", checked,
             len(target_ids), dependent,
             "" if checked == len(target_ids) else " (re-run to continue)")
    log.info("wrote %s", OUT_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
