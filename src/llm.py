"""Answer-LLM providers for the chat app: OpenAI-compatible clients with model fallback.

Same provider idea as context.py: OpenRouter (free models only), NVIDIA build and
OpenAI, each reached through the `openai` client with its own base URL and key.

    candidates = default_candidates(available_providers())
    info = StreamInfo()
    for text in stream_chat(messages, candidates, info=info):
        print(text, end="")
    print(info.used)          # "nvidia / nvidia/nemotron-3-ultra-550b-a55b"

stream_chat() tries the candidates in order and falls over to the next one when a
model fails *before* it produced visible text (rate limit, timeout, not found, server
error, empty reply). <think>...</think> reasoning is removed from the stream.

The app uses only the selected model (OpenAI, or a free NVIDIA / OpenRouter model) for
every step, with no fallback to other models (candidates_for). GPT-5 parameters differ from
chat models (adapt_params), and if the account may not stream it, the reply is fetched
in one piece instead.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]

CALL_TIMEOUT = 180         # seconds; also the longest silence allowed while streaming
                           # (reasoning models think before the first token)
DEFAULT_PARAMS = {"temperature": 0.3, "max_tokens": 2048}

# Reasoning models (GPT-5, o-series) take other parameters: no temperature, and
# max_completion_tokens instead of max_tokens, which must also cover the hidden
# reasoning tokens. adapt_params() translates; callers keep writing DEFAULT_PARAMS.
REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")
REASONING_EFFORT = "low"            # default; a call may pass its own reasoning_effort
REASONING_MIN_TOKENS = 8000         # room for reasoning + the visible answer


@dataclass(frozen=True)
class Provider:
    name: str                       # "nvidia", "openrouter", "openai"
    label: str                      # shown in the sidebar
    base_url: str | None            # None: the OpenAI default
    key_envs: tuple[str, ...]       # the first one set is used
    models: tuple[str, ...]         # in order of preference


PROVIDERS = (
    Provider("openai", "OpenAI", None, ("OPENAI_API_KEY",), ("gpt-5", "gpt-4o-mini")),
    # build.nvidia.com free developer tier; models from scripts/nvidia_models.py,
    # ordered by scripts/nvidia_ping.py (same list as context.py).
    Provider("nvidia", "NVIDIA (free)", "https://integrate.api.nvidia.com/v1",
             ("NVIDIA_API_KEY", "NVDIA_BUILD_API_KEY"),
             ("nvidia/nemotron-3-ultra-550b-a55b", "minimaxai/minimax-m3.1-flash",
              "mistralai/mistral-large-4-1t-a52b", "stepfun-ai/step-5-preview")),
    # OpenRouter: ':free' models only (free_only() refuses anything else).
    Provider("openrouter", "OpenRouter (free)", "https://openrouter.ai/api/v1",
             ("OPENROUTER_API_KEY",),
             ("google/gemma-4-31b-it:free", "nvidia/nemotron-3-ultra-550b-a55b:free",
              "google/gemma-4-26b-a4b-it:free")),
)
BY_NAME = {p.name: p for p in PROVIDERS}

# Every model of every provider, selectable in Settings (only providers with a key are shown).
MODEL_CHOICES = tuple((p.name, m) for p in PROVIDERS for m in p.models)

# Automatic order for scripts (default_candidates). The app does NOT use it: there every
# step uses only the model selected in Settings (candidates_for).
DEFAULT_ORDER = (
    ("openai", "gpt-5"),
    ("openai", "gpt-4o-mini"),
    ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
    ("openrouter", "google/gemma-4-31b-it:free"),
    ("nvidia", "minimaxai/minimax-m3.1-flash"),
    ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free"),
    ("nvidia", "mistralai/mistral-large-4-1t-a52b"),
)

# Providers whose key was rejected (HTTP 401) in this process: their other models are
# skipped instead of failing one by one. A new key needs an app restart anyway.
REJECTED: set[str] = set()

Candidate = tuple[str, str]   # (provider name, model id)


class AllModelsFailed(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("every model failed:\n" + "\n".join(errors) if errors
                         else "no model available")
        self.errors = errors


@dataclass
class StreamInfo:
    """Filled in by stream_chat(): which model answered and what failed before it."""
    used: str | None = None
    errors: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ providers


def load_env() -> None:
    """Read .env into os.environ (values are never printed)."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")


def provider_key(provider: Provider) -> str | None:
    return next((os.environ[k] for k in provider.key_envs if os.environ.get(k)), None)


def available_providers() -> list[Provider]:
    """Providers whose API key is set."""
    return [p for p in PROVIDERS if provider_key(p)]


def free_only(provider: str, model: str) -> bool:
    """OpenRouter: only ':free' models, so nothing is ever billed there."""
    return provider != "openrouter" or model.endswith(":free")


def default_candidates(providers: Iterable[Provider]) -> list[Candidate]:
    names = {p.name for p in providers}
    return [(p, m) for p, m in DEFAULT_ORDER if p in names and free_only(p, m)]


def candidates_for(choice: Candidate | None, providers: Iterable[Provider]) -> list[Candidate]:
    """Only the chosen model: every step (autocorrect/split, drafts, polish) uses it and
    nothing else. No choice (or a provider without a key): no candidates."""
    names = {p.name for p in providers}
    if choice is None or choice[0] not in names or not free_only(*choice):
        return []
    return [choice]


def is_reasoning(model: str) -> bool:
    return model.startswith(REASONING_PREFIXES)


def adapt_params(model: str, params: dict) -> dict:
    """The call parameters this model accepts (see REASONING_PREFIXES)."""
    p = dict(params)
    if is_reasoning(model):
        p.pop("temperature", None)
        p.pop("top_p", None)
        asked = max(p.pop("max_tokens", 0) or 0, p.get("max_completion_tokens") or 0)
        p["max_completion_tokens"] = max(asked, REASONING_MIN_TOKENS)
        p.setdefault("reasoning_effort", REASONING_EFFORT)
    else:
        p.pop("reasoning_effort", None)
    return p


def make_client(provider_name: str):
    from openai import OpenAI
    p = BY_NAME[provider_name]
    # No hidden retries: a busy model should hand over to the next one at once.
    return OpenAI(base_url=p.base_url, api_key=provider_key(p), max_retries=0,
                  timeout=CALL_TIMEOUT)


# ------------------------------------------------------------------ <think>

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks (and an unclosed one, or a leading orphan close)."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL)
    if THINK_CLOSE in text:   # some templates send only the closing tag
        text = text.split(THINK_CLOSE)[-1]
    return text.strip()


def _partial_tag_len(buf: str, tag: str) -> int:
    """Length of the longest end of buf that could be the start of tag."""
    for n in range(min(len(tag) - 1, len(buf)), 0, -1):
        if tag.startswith(buf[-n:]):
            return n
    return 0


class ThinkFilter:
    """Streaming version of strip_think(): feed chunks, get the visible text back."""

    def __init__(self):
        self.buf = ""
        self.in_think = False
        self.started = False    # visible text emitted yet (leading whitespace is dropped)

    def _emit(self, text: str) -> str:
        if not self.started:
            text = text.lstrip()
            self.started = bool(text)
        return text

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        out = []
        while True:
            if self.in_think:
                i = self.buf.find(THINK_CLOSE)
                if i < 0:
                    keep = _partial_tag_len(self.buf, THINK_CLOSE)
                    self.buf = self.buf[len(self.buf) - keep:] if keep else ""
                    break
                self.buf = self.buf[i + len(THINK_CLOSE):]
                self.in_think = False
            else:
                i = self.buf.find(THINK_OPEN)
                if i < 0:
                    keep = _partial_tag_len(self.buf, THINK_OPEN)
                    out.append(self.buf[:len(self.buf) - keep])
                    self.buf = self.buf[len(self.buf) - keep:]
                    break
                out.append(self.buf[:i])
                self.buf = self.buf[i + len(THINK_OPEN):]
                self.in_think = True
        return self._emit("".join(out))

    def flush(self) -> str:
        text = "" if self.in_think else self.buf
        self.buf = ""
        return self._emit(text)


# ------------------------------------------------------------------ streaming


def _chunk_text(chunk) -> str:
    choices = getattr(chunk, "choices", None)
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    return (getattr(delta, "content", None) or "") if delta is not None else ""


def stream_chat(messages: list[dict], candidates: list[Candidate],
                info: StreamInfo | None = None,
                client_factory: Callable[[str], object] = make_client,
                params: dict | None = None) -> Iterator[str]:
    """Stream the answer, falling back to the next candidate on failure.

    A model may be replaced only until it has produced visible text; a failure after
    that ends the answer with a note. Raises AllModelsFailed when nothing worked.
    """
    info = info if info is not None else StreamInfo()
    params = DEFAULT_PARAMS if params is None else params
    clients: dict[str, object] = {}
    for provider, model in candidates:
        tag = f"{provider} / {model}"
        if provider in REJECTED:
            continue
        call = adapt_params(model, params)
        emitted = False
        try:
            if provider not in clients:
                clients[provider] = client_factory(provider)
            create = clients[provider].chat.completions.create
            try:
                stream = create(model=model, messages=messages, stream=True, **call)
            except Exception as err:   # noqa: BLE001
                if not _stream_refused(err):
                    raise
                # e.g. GPT-5 for an organization that is not verified for streaming:
                # same model, whole reply at once.
                text = strip_think(_message_text(create(model=model, messages=messages,
                                                        stream=False, **call)))
                if text:
                    info.used = tag
                    yield text
                    return
                info.errors.append(f"{tag}: empty reply")
                continue
            filt = ThinkFilter()
            for chunk in stream:
                text = filt.feed(_chunk_text(chunk))
                if text:
                    if not emitted:
                        info.used, emitted = tag, True
                    yield text
            text = filt.flush()
            if text:
                if not emitted:
                    info.used, emitted = tag, True
                yield text
            if emitted:
                return
            info.errors.append(f"{tag}: empty reply")
        except Exception as err:   # openai errors, timeouts, connection problems
            if emitted:
                info.errors.append(f"{tag}: stopped mid-answer ({_short(err)})")
                yield f"\n\n*(The answer was cut off: {_short(err)})*"
                return
            if is_auth_error(err):
                REJECTED.add(provider)
                info.errors.append(f"{tag}: API key rejected ({_short(err)})")
            else:
                info.errors.append(f"{tag}: {_short(err)}")
    raise AllModelsFailed(info.errors)


def is_auth_error(err: Exception) -> bool:
    """HTTP 401: the key is missing, wrong, revoked or invalidated (not a passing problem)."""
    return getattr(err, "status_code", None) == 401 or type(err).__name__ == "AuthenticationError"


def _stream_refused(err: Exception) -> bool:
    """The provider refuses to stream this model (but would answer without streaming)."""
    text = str(err).lower()
    return "stream" in text and any(w in text for w in ("verif", "not supported", "unsupported"))


def _message_text(response) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    return (getattr(message, "content", None) or "") if message is not None else ""


def complete_chat(messages: list[dict], candidates: list[Candidate],
                  info: StreamInfo | None = None,
                  client_factory: Callable[[str], object] = make_client,
                  params: dict | None = None) -> str:
    """The whole reply as one string (no <think>), with the same fallback as stream_chat()."""
    return strip_think("".join(stream_chat(messages, candidates, info=info,
                                           client_factory=client_factory, params=params)))


def _short(err: Exception, limit: int = 200) -> str:
    text = f"{type(err).__name__}: {err}".replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."
