"""Clinic receptionist voice bot: Telnyx media stream -> Deepgram STT -> OpenAI LLM (with
appointment tools) -> ElevenLabs or Kokoro TTS.

Runs under Pipecat's development runner (``python -m app.bot -t telnyx -x <public-host>``),
which serves the TeXML webhook at ``POST /`` and the media WebSocket at ``/ws``.
``-t twilio`` still works too: both providers share the same pipeline.

Configuration is read from environment variables supplied by the process entrypoint
(``docker run --env-file .env``); this module never loads ``.env`` itself.
"""

import os
import re
import sys
import uuid
from pathlib import Path

import aiohttp
from loguru import logger

from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import EndFrame, TranscriptionFrame, TTSSpeakFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from app.appointment_service import AppointmentService
from app.db import DB_FILENAME
from app.prompts import build_system_prompt, greeting_parts
from app.tools import END_CALL_TOOL, WRITE_TOOLS, CallSession, build_tools
from app.tts import create_tts_service, validate_tts_provider

# Validated at import so an unsupported value stops the process at startup, not on the first call.
TTS_PROVIDER = validate_tts_provider(os.getenv("TTS_PROVIDER", "elevenlabs"))

# INFO by default: Pipecat's DEBUG output includes every LLM request (the whole conversation)
# and tool arguments (names, phone numbers). Use LOG_LEVEL=DEBUG only with fake data.
LOG_LEVELS = ("TRACE", "DEBUG", "INFO", "WARNING", "ERROR")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
if LOG_LEVEL not in LOG_LEVELS:
    raise ValueError(f"Unknown LOG_LEVEL {LOG_LEVEL!r}. Expected one of: {', '.join(LOG_LEVELS)}")
_logging_configured = False


def configure_logging() -> None:
    """Apply LOG_LEVEL once. Pipecat's runner main() resets loguru to DEBUG after this module is
    imported, so this runs from bot(), when the first session starts."""
    global _logging_configured
    if not _logging_configured:
        logger.remove()
        logger.add(sys.stderr, level=LOG_LEVEL)
        _logging_configured = True

# SQLite store in a mounted data directory (the Docker image sets DATA_DIR=/data). Opened at
# import so a missing or unwritable directory fails at startup; schema and seed are created here.
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
APPOINTMENTS = AppointmentService(DATA_DIR / DB_FILENAME)

# Hard cap on call length; the idle timeout (from the runner) still applies as well.
MAX_CALL_SECONDS = 600

# Stricter than Pipecat's defaults (0.7 / 0.2 s / 0.6) so background voices, TV or typing are
# less likely to count as the caller speaking and cut the bot off. Very quiet speakers may need
# to speak up; barge-in takes ~0.1 s longer.
VAD_PARAMS = VADParams(confidence=0.8, start_secs=0.3, min_volume=0.7)

# Longest silence before a turn ends even if the turn detector thinks the caller is mid-sentence
# (Pipecat's default is 3.0). Slow dictation may arrive as two messages; the prompt joins them.
TURN_SILENCE_SECS = 2.0


def telephony_params() -> FastAPIWebsocketParams:
    return FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        session_timeout=MAX_CALL_SECONDS,
        # RNNoise removes steady background noise before VAD and speech-to-text hear it.
        # A new filter per call: it keeps per-stream state.
        audio_in_filter=RNNoiseFilter(),
    )


# The runner detects the provider from the stream's "start" message, calls the matching lambda,
# then adds the serializer itself: TelnyxFrameSerializer (needs TELNYX_API_KEY to hang up) or
# TwilioFrameSerializer (needs TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN). This dict replaces
# Pipecat's defaults, so a provider missing here cannot connect.
# "webrtc" is the browser test client (-t webrtc, then open /client). It has no session_timeout
# setting, so only the idle timeout bounds a browser session.
transport_params = {
    "telnyx": telephony_params,
    "twilio": telephony_params,
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True, audio_out_enabled=True, audio_in_filter=RNNoiseFilter()
    ),
}


def create_llm(system_instruction: str) -> OpenAILLMService:
    return OpenAILLMService(
        # Passed explicitly so OPENAI_API_KEY never needs to be set.
        api_key=os.environ["LLM_API_KEY"],
        settings=OpenAILLMService.Settings(
            # gpt-6-luna: OpenAI's fastest tier. Reasoning off ("none") for latency, and
            # because Chat Completions only allows function calling on it with "none".
            model=os.getenv("LLM_MODEL", "gpt-6-luna"),
            max_completion_tokens=150,  # short spoken replies (max_tokens is deprecated)
            extra={"reasoning_effort": "none"},  # merged into chat.completions.create(...)
            system_instruction=system_instruction,
        ),
    )


def filler_for(function_names: list[str]) -> str | None:
    """Short phrase spoken while tools run, so the caller is not left in silence.

    None for end_call alone: the tool speaks its own goodbye.
    """
    if set(function_names) <= {END_CALL_TOOL}:
        return None
    if WRITE_TOOLS.intersection(function_names):
        return "One moment while I take care of that."
    return "Let me check that."



def is_empty_lookup(name: str, arguments) -> bool:
    """get_appointment called before the caller gave both details. The tool rejects it at once
    and the model asks for what is missing, so no "let me check" should play for it."""
    args = arguments or {}
    return name == "get_appointment" and not all(
        str(args.get(key) or "").strip() for key in ("confirmation_code", "phone"))


_NUMBER_WORDS = re.compile(
    r"\b(zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple|plus)\b|\d")


def transcript_shape(text: str) -> str:
    """Word and number counts only, so logs show whether digits were heard without
    containing what the caller said."""
    return f"words={len(text.split())} numbers={len(_NUMBER_WORDS.findall(text.lower()))}"


class TranscriptKeepingDeepgramSTT(DeepgramSTTService):
    """Deepgram STT whose final transcripts survive interruptions.

    An interruption clears the frames still queued in each processor. When a turn is started
    by a transcript (an interim arriving just after the previous turn ended), the final
    transcript queued right behind that interim was cleared too, so the caller's words (often
    a phone number at the end of a long sentence) never reached the model. Uninterruptible
    frames are kept when a queue is cleared.
    """

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        if isinstance(frame, TranscriptionFrame):
            frame.interruptible = False
        await super().push_frame(frame, direction)


class TranscriptShapeLogger(BaseObserver):
    """Logs the shape of each final speech-to-text result, to tell a transcript the
    speech service never sent apart from one the pipeline lost."""

    def __init__(self):
        super().__init__(observe_every_push=False)

    async def on_push_frame(self, data: FramePushed):
        if isinstance(data.frame, TranscriptionFrame):
            logger.debug(f"STT final: {transcript_shape(data.frame.text)}")

async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    # Provider call id (Telnyx call_control_id or Twilio CallSid), parsed by create_transport.
    call_data = runner_args.call_data
    call_id = (call_data.call_id if call_data and call_data.call_id else None) or f"local-{uuid.uuid4()}"
    logger.info(f"Starting bot for call {call_id}")

    stt = TranscriptKeepingDeepgramSTT(api_key=os.environ["DEEPGRAM_API_KEY"])

    # One HTTP session per call for ElevenLabs, closed when the call ends.
    http_session = aiohttp.ClientSession() if TTS_PROVIDER == "elevenlabs" else None
    tts = create_tts_service(
        TTS_PROVIDER,
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY"),
        elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID"),
        http_session=http_session,
    )

    # Built per call so the prompt carries today's date in the clinic's timezone.
    llm = create_llm(build_system_prompt(APPOINTMENTS.clinic, APPOINTMENTS.now()))

    # At most one filler per caller turn: the model often chains tools (find doctor, then
    # check availability), and each batch would otherwise say "Let me check that." again.
    filler_played = False

    @llm.event_handler("on_function_calls_started")
    async def on_function_calls_started(service, function_calls):
        nonlocal filler_played
        names = [f.function_name for f in function_calls
                 if not is_empty_lookup(f.function_name, f.arguments)]
        filler = filler_for(names) if names else None
        if filler and not filler_played:
            filler_played = True
            await tts.queue_frame(TTSSpeakFrame(filler))

    session = CallSession(call_id=call_id)
    context = LLMContext(tools=build_tools(APPOINTMENTS, session))
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VAD_PARAMS),
            # A turn (and so an interruption) starts only once a word is recognised, so
            # background noise picked up by the voice detector cannot cut the bot off.
            user_turn_strategies=UserTurnStrategies(
                start=[MinWordsUserTurnStartStrategy(min_words=1)],
                # Pipecat's default turn detector, with a shorter silence limit: when it judges a
                # short closing like "No, thank you" incomplete, the caller waited the full 3 s.
                stop=[TurnAnalyzerUserTurnStopStrategy(
                    turn_analyzer=LocalSmartTurnAnalyzerV3(
                        params=SmartTurnParams(stop_secs=TURN_SILENCE_SECS)))],
            ),
        ),
    )

    @user_aggregator.event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator, strategy):
        nonlocal filler_played
        filler_played = False
        session.user_turn_started()  # consent: the caller has spoken since the read-back

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        # Consent: a read-back counts only if it played to the end without an interruption.
        session.assistant_turn_stopped(message.content, message.interrupted)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,  # TTFB + processing time per service
            enable_usage_metrics=True,  # LLM tokens, TTS characters
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
        observers=[TranscriptShapeLogger()],
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        # Spoken directly (no LLM round trip, so it starts sooner). The automated-assistant
        # disclosure is uninterruptible so it always plays; the question after it stops if the
        # caller starts talking. Both are added to the context as heard.
        disclosure, question = greeting_parts(APPOINTMENTS.clinic["name"])
        hello = TTSSpeakFrame(disclosure)
        hello.interruptible = False
        await worker.queue_frames([hello, TTSSpeakFrame(question)])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    @transport.event_handler("on_session_timeout")
    async def on_session_timeout(transport, websocket):
        logger.info(f"Call {call_id} reached the {MAX_CALL_SECONDS} s limit; ending it")
        # EndFrame lets the goodbye play, then the provider's serializer hangs up the call.
        await worker.queue_frames([
            TTSSpeakFrame("We've reached the time limit for this call. Please call back if you "
                          "need anything else. Goodbye."),
            EndFrame(),
        ])

    try:
        await runner.run()
    finally:
        if http_session is not None:
            await http_session.close()


async def bot(runner_args: RunnerArguments):
    configure_logging()
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
