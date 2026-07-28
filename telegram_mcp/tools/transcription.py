"""Voice-note transcription and inline media reading.

Upstream's ``download_media`` writes to the *server's* filesystem and returns a
path, which is useless to a remote MCP client that has no access to that
filesystem — and it is gated behind the MCP Roots allowlist, which defaults to
deny-all for clients that advertise no roots. ``read_media`` here returns the
bytes inline instead, which is the only thing that works over a remote
transport.
"""

from telegram_mcp.runtime import *

import base64
import json

from telegram_mcp import audio_transcription, transcript_cache, transcription_jobs

# A voice note is small (Opus, ~1KB/s) but an attached video is not, and the
# whole payload is base64'd into a JSON response held in memory. Cap it.
MAX_INLINE_MEDIA_BYTES = 8 * 1024 * 1024

# Matches the cap upstream applies to message fetches. Pulling an unbounded
# backlog in one call is what killed the sibling instagram-mcp pod: the fetch
# blocks long enough for the liveness probe to fail and Kubernetes restarts it.
MAX_BATCH_MESSAGES = 200


def _voice_document(msg):
    """Return the voice/audio document for a message, or None.

    Telegram distinguishes a voice note (``msg.voice``) from an attached audio
    file (``msg.audio``); both are transcribable, and both are worth catching
    because people send memos either way depending on their client.
    """
    if msg is None:
        return None
    return getattr(msg, "voice", None) or getattr(msg, "audio", None)


def _media_mime(msg) -> Optional[str]:
    file_obj = getattr(msg, "file", None)
    return getattr(file_obj, "mime_type", None) if file_obj else None


def _media_duration(msg) -> Optional[float]:
    file_obj = getattr(msg, "file", None)
    duration = getattr(file_obj, "duration", None) if file_obj else None
    return float(duration) if duration is not None else None


async def _transcribe_message(cl, entity, msg, chat_id, engine=None) -> dict:
    """Download one voice message and transcribe it, then cache the result.

    Duration comes from Telegram's own metadata rather than the engine, which
    does not report it.
    """
    audio = await cl.download_media(msg, file=bytes)
    if not audio:
        raise RuntimeError(f"Message {msg.id} has no downloadable audio.")

    result = await audio_transcription.transcribe(audio, _media_mime(msg), engine=engine)
    record = transcript_cache.put(
        chat_id=chat_id,
        message_id=msg.id,
        transcript=result["transcript"],
        engine=result["engine"],
        model=result.get("model"),
        language=result.get("language"),
        duration_s=_media_duration(msg),
    )
    return record


@mcp.tool(
    annotations=ToolAnnotations(
        title="Transcribe Voice Message", openWorldHint=True, readOnlyHint=True
    )
)
@with_account(readonly=True)
@validate_id("chat_id")
async def transcribe_voice_message(
    chat_id: Union[int, str],
    message_id: int,
    engine: str = None,
    force: bool = False,
    account: str = None,
) -> str:
    """
    Transcribe a single voice message to text.

    Results are cached, so calling this again for the same message is instant
    and free.

    Args:
        chat_id: The chat ID or username.
        message_id: The ID of the message holding the voice note.
        engine: Transcription engine. Defaults to the server's configured one.
        force: Re-transcribe and overwrite even if a cached transcript exists.
    """
    try:
        if not force:
            cached = transcript_cache.get(chat_id, message_id)
            if cached:
                return json.dumps({**cached, "cached": True}, ensure_ascii=False)

        cl = get_client(account)
        entity = await resolve_entity(chat_id, cl)
        msg = await cl.get_messages(entity, ids=message_id)

        if not _voice_document(msg):
            return f"Message {message_id} does not contain a voice or audio message."

        record = await _transcribe_message(cl, entity, msg, chat_id, engine=engine)
        return json.dumps({**record, "cached": False}, ensure_ascii=False)
    except Exception as e:
        return log_and_format_error(
            "transcribe_voice_message", e, chat_id=chat_id, message_id=message_id
        )


@mcp.tool(
    annotations=ToolAnnotations(
        title="Transcribe Chat Voice Messages", openWorldHint=True, readOnlyHint=True
    )
)
@with_account(readonly=True)
@validate_id("chat_id")
async def transcribe_chat_voice_messages(
    chat_id: Union[int, str],
    limit: int = 50,
    engine: str = None,
    force: bool = False,
    account: str = None,
) -> str:
    """
    Transcribe every voice message in a chat's recent history, in the background.

    Returns a job id immediately; poll get_transcription_job(job_id) for
    progress. Each transcript is cached as it finishes, so an interrupted job
    keeps everything it already did.

    Args:
        chat_id: The chat ID or username.
        limit: How many recent messages to scan for voice notes (max 200).
        engine: Transcription engine. Defaults to the server's configured one.
        force: Re-transcribe messages that already have a cached transcript.
    """
    try:
        limit = max(1, min(int(limit), MAX_BATCH_MESSAGES))
        cl = get_client(account)
        entity = await resolve_entity(chat_id, cl)

        # Validate the engine before scanning, so a typo fails immediately
        # instead of after a job has been created and every item has failed.
        audio_transcription.resolve_engine(engine)

        candidates = []
        async for msg in cl.iter_messages(entity, limit=limit):
            if _voice_document(msg):
                candidates.append(msg)

        if not force:
            cached = transcript_cache.get_many(chat_id, [m.id for m in candidates])
            candidates = [m for m in candidates if str(m.id) not in cached]

        def _work_item(message):
            async def _run() -> None:
                await _transcribe_message(cl, entity, message, chat_id, engine=engine)

            return _run

        job = transcription_jobs.start(chat_id, [_work_item(m) for m in candidates])
        return json.dumps(job, ensure_ascii=False)
    except Exception as e:
        return log_and_format_error(
            "transcribe_chat_voice_messages", e, chat_id=chat_id, limit=limit
        )


@mcp.tool(
    annotations=ToolAnnotations(
        title="Get Transcription Job", openWorldHint=False, readOnlyHint=True
    )
)
async def get_transcription_job(job_id: str) -> str:
    """
    Check the progress of a background transcription job.

    Args:
        job_id: The id returned by transcribe_chat_voice_messages.
    """
    job = transcription_jobs.get_job(job_id)
    if not job:
        return f"No transcription job with id {job_id}. Jobs are lost on restart."
    return json.dumps(job, ensure_ascii=False)


@mcp.tool(
    annotations=ToolAnnotations(
        title="Get Cached Transcripts", openWorldHint=False, readOnlyHint=True
    )
)
@validate_id("chat_id")
async def get_cached_transcripts(chat_id: Union[int, str]) -> str:
    """
    Every transcript already cached for a chat, without contacting Telegram.

    Args:
        chat_id: The chat ID or username.
    """
    try:
        records = transcript_cache.list_for_chat(chat_id)
        return json.dumps(records, ensure_ascii=False)
    except Exception as e:
        return log_and_format_error("get_cached_transcripts", e, chat_id=chat_id)


@mcp.tool(annotations=ToolAnnotations(title="Read Media", openWorldHint=True, readOnlyHint=True))
@with_account(readonly=True)
@validate_id("chat_id")
async def read_media(
    chat_id: Union[int, str],
    message_id: int,
    account: str = None,
) -> str:
    """
    Return a message's media inline as base64, without writing it to disk.

    Use this instead of download_media when talking to a remote server: the
    file never touches a filesystem the caller can reach.

    Args:
        chat_id: The chat ID or username.
        message_id: The message ID containing the media.
    """
    try:
        cl = get_client(account)
        entity = await resolve_entity(chat_id, cl)
        msg = await cl.get_messages(entity, ids=message_id)

        if not msg or not msg.media:
            return "No media found in the specified message."

        size = getattr(getattr(msg, "file", None), "size", None)
        if size and size > MAX_INLINE_MEDIA_BYTES:
            return (
                f"Media is {size} bytes, over the {MAX_INLINE_MEDIA_BYTES}-byte "
                "inline limit. Use download_media to write it to the server "
                "instead."
            )

        data = await cl.download_media(msg, file=bytes)
        if not data:
            return f"Download failed for message {message_id}."

        return json.dumps(
            {
                "chat_id": str(chat_id),
                "message_id": message_id,
                "mime_type": _media_mime(msg),
                "size_bytes": len(data),
                "data_base64": base64.b64encode(data).decode("ascii"),
            },
            ensure_ascii=False,
        )
    except Exception as e:
        return log_and_format_error("read_media", e, chat_id=chat_id, message_id=message_id)
