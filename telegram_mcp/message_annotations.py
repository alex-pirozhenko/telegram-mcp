"""Attach cached voice transcripts to message records.

Split out from the tools module so it can be tested without Telethon or a live
client: it operates purely on the plain dicts ``list_messages`` builds.

Without this, a voice note in a message listing is indistinguishable from an
empty message — it has no text, and nothing in the record says why. That makes
the whole transcription feature undiscoverable to a model reading a chat.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from telegram_mcp import transcript_cache

Lookup = Callable[[Any, List[Any]], Dict[str, Dict[str, Any]]]


def annotate_transcripts(
    chat_id: Any,
    records: List[Dict[str, Any]],
    lookup: Optional[Lookup] = None,
) -> List[Dict[str, Any]]:
    """Add ``transcription`` fields to any record with a cached transcript.

    A single bulk lookup for the whole page, not one query per message.
    Records are mutated in place and also returned, for convenience at call
    sites that read as a pipeline.
    """
    if not records:
        return records

    lookup = lookup or transcript_cache.get_many
    cached = lookup(chat_id, [r.get("id") for r in records if r.get("id") is not None])
    if not cached:
        return records

    for record in records:
        hit = cached.get(str(record.get("id")))
        if not hit:
            continue
        record["transcription"] = hit["transcript"]
        record["transcription_engine"] = hit["engine"]

    return records
