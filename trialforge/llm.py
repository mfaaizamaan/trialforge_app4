"""Optional LLM layer. OFF by default: the app is a deterministic rule-based workflow unless the user
explicitly enables a live model *and* an API key is present.

What a live model may see: the research question text, concept *names* and the protocol schema.
It never sees patient rows. Everything it returns is validated (Pydantic) or filtered (forbidden
phrases) and can only propose; the researcher approves.
"""
from __future__ import annotations

import json
import os
from typing import Any, Protocol as TypingProtocol

from . import config

DEFAULT_MODEL = os.environ.get("TRIALFORGE_LLM_MODEL", "claude-sonnet-5-5")


class LLMProvider(TypingProtocol):
    name: str
    live: bool

    def complete(self, system: str, user: str) -> str | None: ...


class DemoProvider:
    """Deterministic demo mode: no model is called. Labelled as such everywhere in the app."""
    name = "deterministic demo workflow"
    live = False

    def complete(self, system: str, user: str) -> str | None:
        return None


class AnthropicProvider:
    live = True

    def __init__(self, model: str = DEFAULT_MODEL, client: Any = None, max_tokens: int = 4000) -> None:
        self.model = model
        self.name = f"live LLM ({model})"
        self.max_tokens = max_tokens
        if client is None:
            import anthropic  # optional dependency, imported lazily
            client = anthropic.Anthropic()
        self.client = client

    def complete(self, system: str, user: str) -> str | None:
        try:
            msg = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                              messages=[{"role": "user", "content": user}])
            return "".join(getattr(b, "text", "") for b in msg.content)
        except Exception:
            return None


def live_available() -> tuple[bool, str]:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False, "No ANTHROPIC_API_KEY in the environment."
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False, "The optional `anthropic` package is not installed."
    return True, "Live model available."


def get_provider(enable_live: bool = False) -> LLMProvider:
    if enable_live:
        ok, _ = live_available()
        if ok:
            return AnthropicProvider()
    return DemoProvider()


def extract_json(text: str | None) -> dict | None:
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def is_safe_text(text: str) -> bool:
    low = text.lower()
    return not any(p in low for p in config.FORBIDDEN_PHRASES)
