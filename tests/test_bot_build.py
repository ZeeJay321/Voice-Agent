"""The voice pipeline module still imports and builds its LLM and tools (fake values only).

This is not a wiring-order test: it checks that configuration, the database and the tool
schemas are accepted by Pipecat's OpenAI service and adapter.
"""

import importlib
import sys

import pytest

FAKE_ENV = {
    "DEEPGRAM_API_KEY": "fake",
    "ELEVENLABS_API_KEY": "fake",
    "ELEVENLABS_VOICE_ID": "fake",
    "LLM_API_KEY": "fake",
    "TELNYX_API_KEY": "fake",
}


@pytest.fixture
def bot(tmp_path, monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    sys.modules.pop("app.bot", None)
    module = importlib.import_module("app.bot")
    yield module
    sys.modules.pop("app.bot", None)


def test_bot_module_starts_with_database(bot, tmp_path):
    assert (tmp_path / "data" / "appointments.db").exists()
    assert bot.MAX_CALL_SECONDS == 600
    for provider in ("telnyx", "twilio"):
        assert bot.transport_params[provider]().session_timeout == 600
    for provider in ("telnyx", "twilio", "webrtc"):
        params = bot.transport_params[provider]()
        assert params.audio_in_filter is not None
        # A fresh filter per call, never shared between streams.
        assert bot.transport_params[provider]().audio_in_filter is not params.audio_in_filter


def test_llm_settings_unchanged_and_tools_convert(bot):
    from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
    from pipecat.processors.aggregators.llm_context import LLMContext

    from app.tools import CallSession, build_tools

    llm = bot.create_llm("test prompt")
    assert llm._settings.model == "gpt-6-luna"
    assert llm._settings.max_completion_tokens == 150
    assert llm._settings.extra == {"reasoning_effort": "none"}

    tools = build_tools(bot.APPOINTMENTS, CallSession(call_id="CA0000"))
    LLMContext(tools=tools)
    converted = llm.get_llm_adapter().to_provider_tools_format(ToolsSchema(standard_tools=tools))
    assert len(converted) == len(tools)
    assert all(t["type"] == "function" for t in converted)


def test_unknown_tts_provider_fails_at_startup(tmp_path, monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TTS_PROVIDER", "bogus")
    sys.modules.pop("app.bot", None)
    with pytest.raises(ValueError, match="Unknown TTS_PROVIDER"):
        importlib.import_module("app.bot")
    sys.modules.pop("app.bot", None)


def test_filler_phrases(bot):
    assert bot.filler_for(["check_availability"]) == "Let me check that."
    assert bot.filler_for(["book_appointment"]) == "One moment while I take care of that."
    assert bot.filler_for(["end_call"]) is None
    # A lookup without both details is rejected at once, so it gets no "let me check".
    assert bot.is_empty_lookup("get_appointment", {"confirmation_code": "", "phone": ""})
    assert bot.is_empty_lookup("get_appointment", {"confirmation_code": "K7RT4M"})
    assert not bot.is_empty_lookup("get_appointment", {"confirmation_code": "K7RT4M",
                                                       "phone": "two oh one"})
    assert not bot.is_empty_lookup("search_doctors", {})


def test_unknown_log_level_fails_at_startup(tmp_path, monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LOG_LEVEL", "chatty")
    sys.modules.pop("app.bot", None)
    with pytest.raises(ValueError, match="Unknown LOG_LEVEL"):
        importlib.import_module("app.bot")
    sys.modules.pop("app.bot", None)


def test_log_level_defaults_to_info(bot):
    assert bot.LOG_LEVEL == "INFO"


def test_elevenlabs_uses_http_service_with_a_session():
    import asyncio

    import aiohttp
    from pipecat.services.elevenlabs.tts import ElevenLabsHttpTTSService

    from app.tts import create_tts_service

    async def build():
        async with aiohttp.ClientSession() as session:
            return create_tts_service("elevenlabs", elevenlabs_api_key="fake",
                                      elevenlabs_voice_id="fake", http_session=session)

    assert isinstance(asyncio.run(build()), ElevenLabsHttpTTSService)
    with pytest.raises(ValueError, match="aiohttp session"):
        create_tts_service("elevenlabs", elevenlabs_api_key="fake", elevenlabs_voice_id="fake")


def test_transcript_shape_never_contains_words():
    from app.bot import transcript_shape
    shape = transcript_shape("My number is plus nine two triple three 846")
    assert shape == "words=9 numbers=8"
    assert "nine" not in shape and "846" not in shape


def test_skip_repeated_sentence_drops_only_immediate_exact_repeats():
    import asyncio

    from app.tts import skip_repeated_sentence

    now = [0.0]
    skip = skip_repeated_sentence(clock=lambda: now[0])

    def say(text, at):
        now[0] = at
        return asyncio.run(skip(text, "sentence"))

    assert say("What's the confirmation number?", 0.0) == "What's the confirmation number?"
    assert say("What's the confirmation number?", 0.4) == ""  # same reply, repeated
    assert say("And the phone number?", 0.8) == "And the phone number?"
    assert say("And the phone number?", 10.0) == "And the phone number?"  # a later turn


def test_final_transcripts_survive_interruptions():
    import asyncio

    from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
    from pipecat.services.deepgram.stt import DeepgramSTTService

    from app.bot import TranscriptKeepingDeepgramSTT

    pushed = []

    async def fake_push(self, frame, direction=None):
        pushed.append(frame)

    stt = TranscriptKeepingDeepgramSTT(api_key="fake-key")
    original = DeepgramSTTService.push_frame
    DeepgramSTTService.push_frame = fake_push
    try:
        asyncio.run(stt.push_frame(TranscriptionFrame("plus nine two", "u", "t")))
        asyncio.run(stt.push_frame(InterimTranscriptionFrame("plus nine", "u", "t")))
    finally:
        DeepgramSTTService.push_frame = original
    assert pushed[0].interruptible is False
    assert pushed[1].interruptible is True  # interims may still be dropped
