"""Engine registry, Gemini wire format, message annotation and batch jobs."""

import asyncio
import base64
import json

import pytest

from telegram_mcp import (
    audio_transcription,
    gemini_transcription,
    message_annotations,
    transcription_jobs,
)

# --------------------------------------------------------------------------
# Engine registry
# --------------------------------------------------------------------------


def test_gemini_is_registered_and_is_the_default():
    assert "gemini" in audio_transcription.ENGINES
    assert audio_transcription.default_engine() == "gemini"


def test_transcription_engine_env_var_overrides_the_default(monkeypatch):
    monkeypatch.setenv("TRANSCRIPTION_ENGINE", "custom")
    assert audio_transcription.default_engine() == "custom"


def test_resolve_engine_rejects_unknown_names():
    # A typo must not silently fall through to the default, or the cache ends
    # up attributing a transcript to an engine that never ran.
    with pytest.raises(ValueError, match="Unknown transcription engine 'wisper'"):
        audio_transcription.resolve_engine("wisper")


def test_resolve_engine_error_lists_the_real_options():
    with pytest.raises(ValueError, match="Available: gemini"):
        audio_transcription.resolve_engine("nope")


# --------------------------------------------------------------------------
# Gemini engine
# --------------------------------------------------------------------------


def test_normalize_mime_passes_audio_types_through():
    assert gemini_transcription.normalize_mime("audio/ogg") == "audio/ogg"
    assert gemini_transcription.normalize_mime("audio/mpeg") == "audio/mpeg"


def test_normalize_mime_rewrites_non_audio_and_missing_types():
    assert gemini_transcription.normalize_mime(None) == "audio/ogg"
    assert gemini_transcription.normalize_mime("video/mp4") == "audio/ogg"


def test_extract_text_joins_parts_and_strips():
    payload = {"candidates": [{"content": {"parts": [{"text": " hel"}, {"text": "lo "}]}}]}
    assert gemini_transcription._extract_text(payload) == "hello"


def test_extract_text_treats_missing_parts_as_no_speech():
    # Silent audio legitimately produces no parts. That is an empty transcript,
    # not an error to raise on.
    assert gemini_transcription._extract_text({"candidates": []}) == ""
    assert gemini_transcription._extract_text({"candidates": [{"content": {}}]}) == ""


class _FakeResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


class _FakeAsyncClient:
    """Captures the request the engine builds, so the wire format is asserted."""

    last_request = {}

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, headers=None):
        type(self).last_request = {"url": url, "json": json, "headers": headers}
        return _FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "привет"}]}}]})


def test_transcribe_sends_inline_base64_audio_and_the_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    monkeypatch.setenv("GEMINI_TRANSCRIPTION_MODEL", "gemini-test")
    monkeypatch.setattr(gemini_transcription.httpx, "AsyncClient", _FakeAsyncClient)

    result = asyncio.run(gemini_transcription.transcribe(b"oggdata", "audio/ogg"))

    request = _FakeAsyncClient.last_request
    assert request["url"].endswith("/gemini-test:generateContent")
    assert request["headers"]["x-goog-api-key"] == "test-key"
    inline = request["json"]["contents"][0]["parts"][1]["inline_data"]
    assert inline["mime_type"] == "audio/ogg"
    assert base64.b64decode(inline["data"]) == b"oggdata"

    assert result["transcript"] == "привет"
    assert result["engine"] == "gemini"
    assert result["model"] == "gemini-test"
    # The API reports neither, and asking the model to self-report would just
    # be another hallucination surface.
    assert result["language"] is None
    assert result["duration_s"] is None


def test_transcribe_honors_gemini_base_url_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "lane-token")
    monkeypatch.setenv("GEMINI_TRANSCRIPTION_MODEL", "gemini-test")
    monkeypatch.setenv(
        "GEMINI_BASE_URL", "http://jarvis-gemini-proxy.jarvis.svc.cluster.local:8093/"
    )
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    monkeypatch.setattr(gemini_transcription.httpx, "AsyncClient", _FakeAsyncClient)

    asyncio.run(gemini_transcription.transcribe(b"oggdata", "audio/ogg"))
    assert _FakeAsyncClient.last_request["url"] == (
        "http://jarvis-gemini-proxy.jarvis.svc.cluster.local:8093/v1beta/models/"
        "gemini-test:generateContent"
    )

    monkeypatch.delenv("GEMINI_BASE_URL")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "http://127.0.0.1:8093/v1beta")
    asyncio.run(gemini_transcription.transcribe(b"oggdata", "audio/ogg"))
    assert (
        _FakeAsyncClient.last_request["url"]
        == "http://127.0.0.1:8093/v1beta/models/gemini-test:generateContent"
    )


def test_transcribe_without_an_api_key_explains_what_is_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_transcription.httpx, "AsyncClient", _FakeAsyncClient)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        asyncio.run(gemini_transcription.transcribe(b"x", "audio/ogg"))


def test_transcribe_surfaces_the_api_error_body(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    class _Failing(_FakeAsyncClient):
        async def post(self, url, json=None, headers=None):
            return _FakeResponse(400, text="The video is corrupted or has wrong metadata")

    monkeypatch.setattr(gemini_transcription.httpx, "AsyncClient", _Failing)

    # The API's own message is specific about MIME types, quota and model
    # names, which is exactly what someone debugging needs to see.
    with pytest.raises(RuntimeError, match="HTTP 400.*corrupted"):
        asyncio.run(gemini_transcription.transcribe(b"x", "audio/ogg"))


# --------------------------------------------------------------------------
# Message annotation
# --------------------------------------------------------------------------


def test_annotate_transcripts_adds_cached_text_to_matching_records():
    records = [{"id": 1, "text": ""}, {"id": 2, "text": "hi"}]

    def lookup(chat_id, ids):
        assert chat_id == 42
        assert ids == [1, 2]
        return {"1": {"transcript": "spoken words", "engine": "gemini"}}

    message_annotations.annotate_transcripts(42, records, lookup=lookup)

    assert records[0]["transcription"] == "spoken words"
    assert records[0]["transcription_engine"] == "gemini"
    assert "transcription" not in records[1]


def test_annotate_transcripts_handles_empty_input_without_querying():
    def lookup(chat_id, ids):  # pragma: no cover - must not be called
        raise AssertionError("empty page should not hit the cache")

    assert message_annotations.annotate_transcripts(42, [], lookup=lookup) == []


def test_annotate_transcripts_skips_records_without_an_id():
    records = [{"text": "no id here"}]

    def lookup(chat_id, ids):
        assert ids == []
        return {}

    message_annotations.annotate_transcripts(42, records, lookup=lookup)

    assert records == [{"text": "no id here"}]


# --------------------------------------------------------------------------
# Batch jobs
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_jobs():
    transcription_jobs.reset_for_tests()
    yield
    transcription_jobs.reset_for_tests()


def test_start_runs_every_item_and_reports_completion():
    done = []

    def work_item(n):
        async def _run():
            done.append(n)

        return _run

    async def scenario():
        job = transcription_jobs.start(1, [work_item(n) for n in range(5)])
        # Started, not finished: the tool returns immediately so the MCP client
        # is not left waiting minutes on one call.
        assert job["status"] == "running"
        await asyncio.gather(*transcription_jobs._TASKS.values())
        return job

    job = asyncio.run(scenario())

    assert sorted(done) == [0, 1, 2, 3, 4]
    assert job["status"] == "completed"
    assert job["completed"] == 5
    assert job["failed"] == 0
    assert job["finished_at"]


def test_a_failing_item_does_not_abort_the_rest_of_the_job():
    async def ok():
        return None

    async def boom():
        raise RuntimeError("quota exceeded")

    async def scenario():
        job = transcription_jobs.start(1, [ok, boom, ok])
        await asyncio.gather(*transcription_jobs._TASKS.values())
        return job

    job = asyncio.run(scenario())

    assert job["status"] == "completed"
    assert job["completed"] == 2
    assert job["failed"] == 1
    assert "quota exceeded" in job["errors"][0]


def test_job_errors_are_capped_so_a_long_backlog_stays_pollable():
    async def boom():
        raise RuntimeError("quota exceeded")

    async def scenario():
        job = transcription_jobs.start(1, [boom] * 40)
        await asyncio.gather(*transcription_jobs._TASKS.values())
        return job

    job = asyncio.run(scenario())

    assert job["failed"] == 40
    assert len(job["errors"]) == 10


def test_an_empty_job_completes_immediately_without_a_task():
    job = transcription_jobs.start(1, [])

    assert job["status"] == "completed"
    assert job["total"] == 0
    assert transcription_jobs._TASKS == {}


def test_get_job_returns_none_for_an_unknown_id():
    assert transcription_jobs.get_job("nope") is None


def test_job_records_are_json_serialisable():
    # The tool returns these straight to the MCP client via json.dumps.
    job = transcription_jobs.start(1, [])
    assert json.loads(json.dumps(job))["job_id"] == job["job_id"]
