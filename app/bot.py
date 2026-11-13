"""Clinic receptionist voice bot: Twilio Media Streams -> Deepgram STT -> OpenAI LLM (with
appointment tools) -> ElevenLabs or Kokoro TTS.

Runs under Pipecat's development runner (``python -m app.bot -t twilio -x <public-host>``),
which serves the Twilio TwiML webhook at ``POST /`` and the media WebSocket at ``/ws``.

Configuration is read from environment variables supplied by the process entrypoint
(``docker run --env-file .env``); this module never loads ``.env`` itself.
"""

import os
import uuid
from pathlib import Path

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import EndFrame, LLMRunFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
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
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

from app.appointment_service import AppointmentService
from app.db import DB_FILENAME
from app.prompts import build_system_prompt, greeting
from app.tools import WRITE_TOOLS, CallSession, build_tools
from app.tts import create_tts_service, validate_tts_provider

# Validated at import so an unsupported value stops the process at startup, not on the first call.
TTS_PROVIDER = validate_tts_provider(os.getenv("TTS_PROVIDER", "elevenlabs"))

# SQLite store in a mounted data directory (the Docker image sets DATA_DIR=/data). Opened at
# import so a missing or unwritable directory fails at startup; schema and seed are created here.
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
APPOINTMENTS = AppointmentService(DATA_DIR / DB_FILENAME)

# Hard cap on call length; the idle timeout (from the runner) still applies as well.
MAX_CALL_SECONDS = 600

# Twilio only. The runner calls this lambda once it detects a Twilio "start" message,
# then builds a TwilioFrameSerializer from TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN.
transport_params = {
    "twilio": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        session_timeout=MAX_CALL_SECONDS,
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


def filler_for(function_names: list[str]) -> str:
    """Short phrase spoken while tools run, so the caller is not left in silence."""
    if WRITE_TOOLS.intersection(function_names):
        return "One moment while I take care of that."
    return "Let me check that."


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    # Twilio CallSid, parsed from the stream's start message by create_transport.
    call_data = runner_args.call_data
    call_id = (call_data.call_id if call_data and call_data.call_id else None) or f"local-{uuid.uuid4()}"
    logger.info(f"Starting bot for call {call_id}")

    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])

    tts = create_tts_service(
        TTS_PROVIDER,
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY"),
        elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID"),
    )

    # Built per call so the prompt carries today's date in the clinic's timezone.
    llm = create_llm(build_system_prompt(APPOINTMENTS.clinic, APPOINTMENTS.now()))

    @llm.event_handler("on_function_calls_started")
    async def on_function_calls_started(service, function_calls):
        await tts.queue_frame(TTSSpeakFrame(filler_for([f.function_name for f in function_calls])))

    session = CallSession(call_id=call_id)
    context = LLMContext(tools=build_tools(APPOINTMENTS, session))
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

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
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        context.add_message({
            "role": "developer",
            "content": f"Greet the caller with exactly: {greeting(APPOINTMENTS.clinic['name'])}",
        })
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    @transport.event_handler("on_session_timeout")
    async def on_session_timeout(transport, websocket):
        logger.info(f"Call {call_id} reached the {MAX_CALL_SECONDS} s limit; ending it")
        # EndFrame lets the goodbye play, then the Twilio serializer hangs up the call.
        await worker.queue_frames([
            TTSSpeakFrame("We've reached the time limit for this call. Please call back if you "
                          "need anything else. Goodbye."),
            EndFrame(),
        ])

    await runner.run()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
