"""The transcript cache, with emphasis on the per-chat key.

Telegram message IDs are only unique within a chat, so the chat-scoping tests
below are the ones that matter: a single-column key would make this cache serve
one conversation's transcript for another's message.
"""

import pytest

from telegram_mcp import transcript_cache


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_MCP_DATA_DIR", str(tmp_path))
    transcript_cache.reset_for_tests()
    yield
    transcript_cache.reset_for_tests()


def test_put_then_get_round_trips():
    transcript_cache.put(
        chat_id=-100123,
        message_id=42,
        transcript="привет",
        engine="gemini",
        model="gemini-3.6-flash",
        duration_s=12.5,
    )

    record = transcript_cache.get(-100123, 42)

    assert record["transcript"] == "привет"
    assert record["engine"] == "gemini"
    assert record["duration_s"] == 12.5
    assert record["created_at"]


def test_get_returns_none_for_unknown_message():
    assert transcript_cache.get(-100123, 999) is None


def test_same_message_id_in_different_chats_does_not_collide():
    transcript_cache.put(chat_id=1, message_id=7, transcript="from chat one", engine="gemini")
    transcript_cache.put(chat_id=2, message_id=7, transcript="from chat two", engine="gemini")

    assert transcript_cache.get(1, 7)["transcript"] == "from chat one"
    assert transcript_cache.get(2, 7)["transcript"] == "from chat two"


def test_get_many_is_scoped_to_one_chat():
    transcript_cache.put(chat_id=1, message_id=7, transcript="mine", engine="gemini")
    transcript_cache.put(chat_id=2, message_id=7, transcript="theirs", engine="gemini")

    found = transcript_cache.get_many(1, [7])

    assert set(found) == {"7"}
    assert found["7"]["transcript"] == "mine"


def test_get_many_ignores_unknown_ids_and_empty_input():
    transcript_cache.put(chat_id=1, message_id=7, transcript="mine", engine="gemini")

    assert set(transcript_cache.get_many(1, [7, 8, 9])) == {"7"}
    assert transcript_cache.get_many(1, []) == {}


def test_get_many_handles_pages_larger_than_the_sqlite_variable_limit():
    for message_id in range(1200):
        transcript_cache.put(chat_id=1, message_id=message_id, transcript="x", engine="gemini")

    found = transcript_cache.get_many(1, list(range(1200)))

    assert len(found) == 1200


def test_put_overwrites_an_existing_transcript():
    transcript_cache.put(chat_id=1, message_id=7, transcript="first", engine="gemini")
    transcript_cache.put(chat_id=1, message_id=7, transcript="second", engine="other")

    record = transcript_cache.get(1, 7)

    assert record["transcript"] == "second"
    assert record["engine"] == "other"


def test_list_for_chat_returns_only_that_chat():
    transcript_cache.put(chat_id=1, message_id=1, transcript="a", engine="gemini")
    transcript_cache.put(chat_id=1, message_id=2, transcript="b", engine="gemini")
    transcript_cache.put(chat_id=2, message_id=3, transcript="c", engine="gemini")

    transcripts = [r["transcript"] for r in transcript_cache.list_for_chat(1)]

    assert sorted(transcripts) == ["a", "b"]


def test_data_dir_falls_back_when_configured_path_is_unwritable(tmp_path, monkeypatch):
    unwritable = tmp_path / "readonly"
    unwritable.mkdir()
    unwritable.chmod(0o500)
    monkeypatch.setenv("TELEGRAM_MCP_DATA_DIR", str(unwritable))
    monkeypatch.chdir(tmp_path)
    transcript_cache.reset_for_tests()

    try:
        # A missing or read-only PVC must not take down tools unrelated to
        # transcription, so the cache degrades to the working directory.
        assert transcript_cache.data_dir() == tmp_path
    finally:
        unwritable.chmod(0o700)
