"""Voice agent bot: Twilio Media Streams -> Deepgram STT -> OpenAI LLM -> ElevenLabs TTS.

Runs under Pipecat's development runner (``python -m app.bot -t twilio -x <public-host>``),
which serves the Twilio TwiML webhook at ``POST /`` and the media WebSocket at ``/ws``.

Configuration is read from environment variables supplied by the process entrypoint
(``docker run --env-file .env``); this module never loads ``.env`` itself.
"""

import os

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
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

from app.tts import create_tts_service, validate_tts_provider

# Validated at import so an unsupported value stops the process at startup, not on the first call.
TTS_PROVIDER = validate_tts_provider(os.getenv("TTS_PROVIDER", "elevenlabs"))

# Twilio only. The runner calls this lambda once it detects a Twilio "start" message,
# then builds a TwilioFrameSerializer from TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN.
transport_params = {
    "twilio": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])

    tts = create_tts_service(
        TTS_PROVIDER,
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY"),
        elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID"),
    )

    llm = OpenAILLMService(
        # Passed explicitly so OPENAI_API_KEY never needs to be set.
        api_key=os.environ["LLM_API_KEY"],
        settings=OpenAILLMService.Settings(
            # gpt-6-luna: OpenAI's fastest tier. Reasoning off ("none") for latency, and
            # because Chat Completions only allows function calling on it with "none".
            model=os.getenv("LLM_MODEL", "gpt-6-luna"),
            max_completion_tokens=150,  # short spoken replies (max_tokens is deprecated)
            extra={"reasoning_effort": "none"},  # merged into chat.completions.create(...)
            system_instruction=(
                "You are a helpful assistant in a voice conversation. Your responses will be "
                "spoken aloud, so avoid emojis, bullet points, or other formatting that can't be "
                "spoken. Respond in one or two short sentences."
            ),
        ),
    )

    context = LLMContext()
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
        context.add_message(
            {"role": "developer", "content": "Please introduce yourself to the user."}
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
