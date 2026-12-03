"""Offline check of llm.py's model lists and 401 handling (fake clients, no API calls).

    .venv/Scripts/python.exe scripts/test_llm_fallback.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import llm  # noqa: E402


class AuthenticationError(Exception):
    status_code = 401


class FakeClient:
    def __init__(self, provider):
        self.provider = provider
        self.chat = self
        self.completions = self
        self.calls = []

    def create(self, model, **kw):
        self.calls.append(model)
        if self.provider == "openai":
            raise AuthenticationError("Your API key has been invalidated.")
        chunk = type("C", (), {"choices": [type("Ch", (), {"delta": type("D", (), {"content": f"hi from {model}"})()})()]})()
        return iter([chunk])


providers = [p for p in llm.PROVIDERS]
assert all(llm.free_only(p, m) for p, m in llm.MODEL_CHOICES), "a paid OpenRouter model is listed"
assert all(c in llm.MODEL_CHOICES for c in llm.DEFAULT_ORDER)
assert llm.candidates_for(("openai", "gpt-5"), providers) == [("openai", "gpt-5")], \
    "the app must use only the selected model"
cands = llm.default_candidates(providers)   # stream_chat's fallback mechanics (scripts)
print("candidates:", cands)

clients = {}
def factory(name):
    clients[name] = FakeClient(name)
    return clients[name]

info = llm.StreamInfo()
text = "".join(llm.stream_chat([{"role": "user", "content": "x"}], cands, info=info, client_factory=factory))
print("answer:", text, "| used:", info.used)
print("errors:", info.errors)
assert info.used == "nvidia / nvidia/nemotron-3-ultra-550b-a55b", info.used
assert clients["openai"].calls == ["gpt-5"], "gpt-4o-mini should be skipped after the 401"
assert llm.REJECTED == {"openai"}
# a second call skips OpenAI entirely
info2 = llm.StreamInfo()
"".join(llm.stream_chat([{"role": "user", "content": "x"}], cands, info=info2, client_factory=factory))
assert info2.errors == [], info2.errors
print("OK")
