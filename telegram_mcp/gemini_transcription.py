"""Gemini-backed transcription of Telegram voice notes.

A plain REST call rather than the Google SDK, so this adds no dependency —
``httpx`` is already required by the MCP SDK. Async, because every Telethon
tool in this server is async and a blocking call here would stall the event
loop for the whole transcription (seconds), including the /health route the
Kubernetes probes hit.
"""

from __future__ import annotations

import base64
import logging
import os
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"

# Pinned explicitly rather than using the floating `gemini-flash-latest` alias,
# so behaviour only changes when this env var changes. Note that model names on
# this endpoint do get retired — gemini-2.5-flash no longer exists — so confirm
# with a live ListModels call before bumping rather than guessing.
DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_TIMEOUT = 180

# Telegram voice notes are Opus in an Ogg container and are reported as
# audio/ogg, which Gemini accepts directly. (Instagram's equivalent needed
# rewriting because it mislabels voice notes as video/mp4; Telegram does not.)
FALLBACK_MIME = "audio/ogg"

# Without the explicit no-speech instruction the model will confidently invent
# a transcript for non-speech audio, which then gets cached as if it were real.
PROMPT = (
    "Transcribe this voice message verbatim. Output only the transcript text, "
    "with no commentary, labels, or quotation marks. Preserve the original "
    "language — do not translate. If there is no intelligible speech, output "
    "nothing at all."
)


def _model() -> str:
    return os.environ.get("GEMINI_TRANSCRIPTION_MODEL", DEFAULT_MODEL)


def _api_url() -> str:
    """Resolve the Gemini models base URL, honoring GEMINI_BASE_URL / GOOGLE_GEMINI_BASE_URL."""
    raw = (
        os.environ.get("GEMINI_BASE_URL") or os.environ.get("GOOGLE_GEMINI_BASE_URL") or ""
    ).strip()
    if not raw:
        return GEMINI_API_URL
    base = raw.rstrip("/")
    if base.endswith("/models"):
        return base
    if base.endswith(("/v1beta", "/v1alpha", "/v1")):
        return f"{base}/models"
    return f"{base}/v1beta/models"


def _api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "Transcription needs GEMINI_API_KEY to be set on the server. "
            "Without it, voice notes can be downloaded via read_media but not "
            "transcribed."
        )
    return key


def normalize_mime(mime: Optional[str]) -> str:
    """Coerce a Telegram-reported MIME type into one Gemini accepts."""
    if not mime:
        return FALLBACK_MIME
    if mime.startswith("audio/"):
        return mime
    # Anything that is not audio/* would be rejected outright; a voice note is
    # audio regardless of how the container is labelled.
    return FALLBACK_MIME


def _extract_text(payload: Dict[str, Any]) -> str:
    """Join every text part of the first candidate.

    Parts can legitimately be absent — the model returns nothing for silent
    audio — which is not an error, it means "no speech".
    """
    candidates = payload.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts).strip()


async def transcribe(audio: bytes, mime_type: Optional[str] = None) -> Dict[str, Any]:
    """Transcribe raw audio bytes.

    Returns the dict shape shared by every engine: transcript/engine/model/
    language/duration_s. Language is None — the API does not report it, and
    asking the model to self-report would just be another hallucination
    surface. Duration is filled in by the caller from Telegram's own metadata.
    """
    model = _model()
    url = f"{_api_url()}/{model}:generateContent"
    body = {
        "contents": [
            {
                "parts": [
                    {"text": PROMPT},
                    {
                        "inline_data": {
                            "mime_type": normalize_mime(mime_type),
                            "data": base64.b64encode(audio).decode("ascii"),
                        }
                    },
                ]
            }
        ]
    }

    async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
        response = await client.post(
            url,
            json=body,
            headers={"x-goog-api-key": _api_key(), "Content-Type": "application/json"},
        )

    if response.status_code != 200:
        # Surface the API's own message — it is specific about bad MIME types,
        # quota and model names, which is what someone debugging actually needs.
        raise RuntimeError(
            f"Gemini transcription failed (HTTP {response.status_code}): " f"{response.text[:500]}"
        )

    return {
        "transcript": _extract_text(response.json()),
        "engine": "gemini",
        "model": model,
        "language": None,
        "duration_s": None,
    }
