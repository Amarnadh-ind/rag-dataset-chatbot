"""Step 6: LLM clients. Groq (hosted open-weight models) or Ollama (fully local)."""
from __future__ import annotations

from typing import Protocol

import requests

from . import config


class LLMClient(Protocol):
    name: str

    def chat(self, system: str, user: str) -> str: ...


class GroqClient:
    def __init__(self, model: str = config.GROQ_MODEL, api_key: str | None = None):
        from groq import Groq

        key = api_key or config.GROQ_API_KEY
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file or the sidebar.")
        self.client = Groq(api_key=key)
        self.model = model
        self.name = f"Groq · {model}"

    def chat(self, system: str, user: str) -> str:
        extra = {}
        if "gpt-oss" in self.model:
            # gpt-oss models reason before answering; a lookup task needs little reasoning,
            # and "low" keeps answers fast and leaves the token budget for the answer.
            extra["reasoning_effort"] = "low"
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=config.TEMPERATURE,
            max_tokens=1024,
            extra_body=extra or None,
        )
        return (resp.choices[0].message.content or "").strip()


_NON_CHAT = ("whisper", "tts", "orpheus", "guard", "safeguard", "compound", "distil")


def list_groq_models(api_key: str | None = None) -> list[str]:
    """Live list of chat models this Groq key can use (Groq retires models often)."""
    from groq import Groq

    key = api_key or config.GROQ_API_KEY
    if not key:
        return []
    models = Groq(api_key=key).models.list().data
    ids = sorted(m.id for m in models if getattr(m, "active", True) and not any(x in m.id for x in _NON_CHAT))
    # Put the recommended defaults first.
    return [m for m in config.GROQ_MODELS if m in ids] + [m for m in ids if m not in config.GROQ_MODELS]


class OllamaClient:
    def __init__(self, model: str = config.OLLAMA_MODEL, url: str = config.OLLAMA_URL):
        self.model = model
        self.url = url.rstrip("/")
        self.name = f"Ollama · {model}"

    def chat(self, system: str, user: str) -> str:
        resp = requests.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False,
                "options": {"temperature": config.TEMPERATURE},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def make_client(provider: str, model: str | None = None, api_key: str | None = None) -> LLMClient:
    if provider == "groq":
        return GroqClient(model or config.GROQ_MODEL, api_key)
    if provider == "ollama":
        return OllamaClient(model or config.OLLAMA_MODEL)
    raise ValueError(f"Unknown provider: {provider}")
