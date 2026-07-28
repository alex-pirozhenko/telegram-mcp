"""Engine registry for voice-note transcription.

Only Gemini is registered today: it returns in seconds, costs a fraction of a
cent per clip (audio bills at ~25 tokens/second), and uses no cluster CPU. A
local model was deliberately not included — running Whisper in-cluster needs
several dedicated cores and, on the sibling instagram-mcp deployment, starved
the health endpoint badly enough to crash-loop the pod.

The registry exists so that adding an engine later — a local model, or
Telegram's own Premium ``messages.transcribeAudio`` — is a new module plus one
``register()`` call, with no change to any caller.

Every engine is an async callable ``(bytes, mime) -> dict`` returning
``transcript``/``engine``/``model``/``language``/``duration_s``.
"""

from __future__ import annotations

import os
from typing import Any, Awaitable, Callable, Dict, Optional

from telegram_mcp import gemini_transcription

DEFAULT_ENGINE = "gemini"

Engine = Callable[[bytes, Optional[str]], Awaitable[Dict[str, Any]]]

ENGINES: Dict[str, Engine] = {}


def register(name: str, fn: Engine) -> None:
    ENGINES[name] = fn


def default_engine() -> str:
    return os.environ.get("TRANSCRIPTION_ENGINE") or DEFAULT_ENGINE


def resolve_engine(engine: Optional[str] = None) -> str:
    """Validate an engine name, failing with the list of real options.

    A typo must not silently fall through to the default — that would cache a
    transcript attributed to an engine that never ran.
    """
    name = engine or default_engine()
    if name not in ENGINES:
        known = ", ".join(sorted(ENGINES)) or "none"
        raise ValueError(f"Unknown transcription engine '{name}'. Available: {known}.")
    return name


async def transcribe(
    audio: bytes,
    mime_type: Optional[str] = None,
    engine: Optional[str] = None,
) -> Dict[str, Any]:
    name = resolve_engine(engine)
    return await ENGINES[name](audio, mime_type)


register("gemini", gemini_transcription.transcribe)
