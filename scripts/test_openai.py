"""Make one small OpenAI API request to check credentials and connectivity.

Run: .venv/Scripts/python.exe scripts/test_openai.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import llm  # noqa: E402
from openai import AuthenticationError, OpenAIError  # noqa: E402

MODEL = "gpt-4o-mini"


def main() -> int:
    llm.load_env()
    provider = llm.BY_NAME["openai"]
    if not llm.provider_key(provider):
        print("OPENAI_API_KEY is not set. Add it to the project .env file.")
        return 1

    client = llm.make_client("openai")
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=8,
            temperature=0,
        )
    except AuthenticationError:
        print("OpenAI authentication failed. Check whether OPENAI_API_KEY is valid.")
        return 1
    except OpenAIError as err:
        print(f"OpenAI request failed ({type(err).__name__}): {err}")
        return 1

    text = response.choices[0].message.content
    if not text or not text.strip():
        print(f"OpenAI returned an empty response for {MODEL}.")
        return 1

    print(f"OpenAI API is working ({MODEL}): {text.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
