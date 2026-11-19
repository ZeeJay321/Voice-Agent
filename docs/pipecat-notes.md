# Pipecat 1.15.0 reference notes

API details this project depends on, verified against the Pipecat source at tag `v1.15.0`.
Re-check them before upgrading Pipecat.

**Twilio example.** There is no dedicated Twilio example any more. Every example runs on Twilio via the dev runner:
`python bot.py -t twilio -x <ngrok-host>`. The runner provides:
- `POST /` → TwiML `<Response><Connect><Stream url="wss://<host>/ws"></Stream></Connect></Response>`
- `WS /ws` (and `/ws/{token}`) → reads the handshake, builds the transport, calls the example's `bot(runner_args)`

**Imports used** (all verified):

| Piece | Import |
|---|---|
| Pipeline | `pipecat.pipeline.pipeline.Pipeline` |
| Worker (was `PipelineTask`) | `pipecat.pipeline.worker.PipelineWorker`, `PipelineParams`, `ProcessorUnusablePolicy` |
| Runner (was `PipelineRunner`) | `pipecat.workers.runner.WorkerRunner` |
| Context | `pipecat.processors.aggregators.llm_context.LLMContext` |
| Aggregators | `pipecat.processors.aggregators.llm_response_universal.LLMContextAggregatorPair`, `LLMUserAggregatorParams` |
| VAD | `pipecat.audio.vad.silero.SileroVADAnalyzer` (model bundled, no download) |
| STT | `pipecat.services.deepgram.stt.DeepgramSTTService` |
| LLM | `pipecat.services.openai.llm.OpenAILLMService` (Anthropic alternative: `pipecat.services.anthropic.llm.AnthropicLLMService`) |
| TTS | `pipecat.services.elevenlabs.tts.ElevenLabsTTSService` (WebSocket; `ElevenLabsHttpTTSService` also exists) |
| Transport | `pipecat.transports.websocket.fastapi.FastAPIWebsocketTransport`, `FastAPIWebsocketParams` |
| Serializer | `pipecat.serializers.twilio.TwilioFrameSerializer` |
| Handshake | `pipecat.runner.utils.parse_telephony_websocket` |
| Kickoff | `pipecat.frames.frames.LLMRunFrame` |

**Constructor arguments.**
- Services take a `Settings` object: `ElevenLabsTTSService(api_key=..., settings=ElevenLabsTTSService.Settings(voice=...))`.
  The `model=`, `params=` and `live_options=` arguments are deprecated.
- Defaults: Deepgram `nova-3-general` with language `en`; ElevenLabs `eleven_flash_v2_5`; OpenAI `gpt-4.1` with no token cap
  (Anthropic: `claude-sonnet-4-6`, `max_tokens=4096`).
- OpenAI LLM as we use it:
  ```python
  OpenAILLMService(
      api_key=os.environ["LLM_API_KEY"],          # explicit; otherwise it falls back to OPENAI_API_KEY
      settings=OpenAILLMService.Settings(
          model=os.getenv("LLM_MODEL", "gpt-6-luna"),
          max_completion_tokens=150,              # max_tokens is deprecated
          extra={"reasoning_effort": "none"},     # merged into chat.completions.create(...)
          system_instruction="...",
      ),
  )
  ```
  The service calls Chat Completions with `stream=True` and `stream_options={"include_usage": True}`, so usage metrics include tokens.
  `extra` is how parameters without their own `Settings` field are sent; the installed `openai` SDK (3.46.0) accepts `reasoning_effort`.
- **Model choice: `gpt-6-luna`.** OpenAI's model docs list it as "fastest and most cost-effective" ($0.10 / $0.50 per million tokens in / out).
  It is a reasoning model, and its default effort is `medium`, which adds latency, so we set `reasoning_effort` to `"none"`.
  That setting is also required for function calling: Chat Completions supports tools on `gpt-6-luna` only when `reasoning_effort` is `none`.
  `gpt-6.1-terra` was ruled out because tool calling on it requires the Responses API, which Pipecat's `OpenAILLMService` doesn't use.
  Override it with `LLM_MODEL`.
- VAD is configured on the **user aggregator** (`LLMUserAggregatorParams(vad_analyzer=...)`), not on the transport.
- `TwilioFrameSerializer(stream_sid, call_sid, account_sid, auth_token, params=TwilioFrameSerializer.InputParams(...))`.
  `InputParams` has `twilio_sample_rate=8000` and `auto_hang_up=True` by default. `account_sid`/`auth_token` are used to hang up the call through Twilio's REST API.
  For telephony the runner sets `add_wav_header=False`.
- `PipelineParams(enable_metrics=True, enable_usage_metrics=True)` turns on TTFB, processing time, LLM tokens and TTS characters.
- `PipelineWorker(idle_timeout_secs=...)` defaults to 300 s (the runner passes 300). `FastAPIWebsocketParams(session_timeout=N)`
  fires `on_session_timeout` after N seconds, which we can use as a max call duration.

**Handshake.** `parse_telephony_websocket(websocket)` reads the first two messages (`connected`, `start`),
detects Twilio by `start.streamSid` + `start.callSid`, and returns `("twilio", call_data)` with
`call_data.stream_id`, `call_data.call_id` and `call_data.body` (= Twilio `start.customParameters`).
The result is cached on the websocket, so calling it twice is safe.

**Auth.** The runner's own `/ws` auth (`--ws-auth token`) expects an HMAC token from its `POST /start`.
That flow is meant for browser clients; for Twilio, pass a token with `<Parameter>` and read it from `customParameters`.

**Testing.** `pipecat.tests.utils.run_test` is shipped in the package.

**Dependencies.** Only the `openai` LLM extra is requested; `anthropic` is not installed.
The `openai` SDK is a core dependency of `pipecat-ai` 1.15.0 either way.

## Kokoro TTS (local, optional)

Selected with `TTS_PROVIDER=kokoro`; the factory is `app/tts.py:create_tts_service`. ElevenLabs remains the default.

- **Extra:** `pipecat-ai[kokoro]`, which pulls in `kokoro-onnx>=0.5.0,<1` (0.6.1 installed) and `requests`.
- **Import:** `from pipecat.services.kokoro.tts import KokoroTTSService`
- **Constructor:**
  ```python
  KokoroTTSService(
      model_path=None,     # default: ~/.cache/pipecat/kokoro-onnx/kokoro-v1.0.onnx
      voices_path=None,    # default: ~/.cache/pipecat/kokoro-onnx/voices-v1.0.bin
      settings=KokoroTTSService.Settings(voice="af_heart", language=Language.EN, speed=1.0),
  )
  ```
  `voice` has **no default**. The constructor raises if it is missing or not in the voices file.
  `voice_id=` and `params=` are deprecated. `language` defaults to `Language.EN`, which maps to `en-us`, and `speed` defaults to `1.0`.
- **Model files:** if the files are missing, the constructor downloads them synchronously from the GitHub release
  `thewh1teagle/kokoro-onnx` `model-files-v1.0`: `kokoro-v1.0.onnx` (326 MB) and `voices-v1.0.bin` (28 MB).
  The Docker build runs the constructor as the non-root `agent` user, so the files sit in `/home/agent/.cache/pipecat/kokoro-onnx`.
  The release also has `kokoro-v1.0.int8.onnx` (92 MB) and `kokoro-v1.0.fp16.onnx` (178 MB).
- **Model load:** the ONNX session is created inside the constructor, synchronously. The bot builds services per call,
  so each Kokoro call pays the load time (about 1 s on this machine) before the greeting.
- **Synthesis:** `run_tts` calls `kokoro_onnx.Kokoro.create_stream(text, voice, lang, speed)`. Inference runs in a thread executor.
  Text is split into batches of at most 510 phonemes, so one sentence is **one audio chunk**, and time to first audio equals the full synthesis time of that sentence.
- **Audio:** output is 24000 Hz float32. Pipecat converts it to int16 and resamples it to the pipeline's output rate.
- **Metrics:** `can_generate_metrics()` returns `True`. TTFB stops on the first chunk, and TTS usage (characters) is reported, so the existing
  `PipelineParams(enable_metrics=True, enable_usage_metrics=True)` covers both providers.
- **Speed on this machine:** `scripts/benchmark_kokoro.py` measures it with no keys:
  `docker run --rm -v "$PWD/scripts:/srv/scripts:ro" --entrypoint python voice-agent -m scripts.benchmark_kokoro`.
  On an Intel i7-9750H Docker VM (12 CPUs, 7.65 GiB):
  - Real-time factor: 0.53–0.67, so it keeps up.
  - Time to first audio: 1.1 s for a 29-character sentence and 3.7 s for a 98-character one, well above the 150–300 ms phone budget.
  - The int8 model was slower on this CPU (real-time factor 0.76–0.91).

## Function calling (appointment tools)

Used by `app/tools.py` and `app/bot.py`. Verified against `vendor/pipecat` v1.15.0.

- **Schema:** `from pipecat.adapters.llm.schemas.function_schema import FunctionSchema`.
  The old path `pipecat.adapters.schemas.function_schema` is a deprecated alias (since 1.14.0).
  ```python
  FunctionSchema(name="check_availability", description="...",
                 properties={"doctor_id": {"type": "string"}, ...}, required=["doctor_id", "date"],
                 handler=check_availability)
  ```
  When `handler=` is set, listing the schema in `LLMContext(tools=[...])` registers the handler automatically.
  `llm.register_function(name, handler, cancel_on_interruption=..., timeout_secs=...)` remains available.
- **Handler:** `async def handler(params: FunctionCallParams)` (`from pipecat.services.llm_service import FunctionCallParams`).
  It reads `params.arguments` (a dict) and replies with `await params.result_callback(result_dict)`. `params.function_name` is also available.
- **Per-tool options:** `from pipecat.adapters.llm.schemas.direct_function import tool_options`.
  Use it as `@tool_options(cancel_on_interruption=False, timeout_secs=None)`.
  The precedence is: explicit `register_function` argument, then the decorator, then the default (`cancel_on_interruption=True`).
- **Interruptions and write tools:** `cancel_on_interruption=False` makes a call **asynchronous**.
  - The context gets a "started" message, and the LLM may keep talking.
  - The final result arrives later as a developer message.
  - Pipecat adds standing `ASYNC_TOOL_INSTRUCTIONS` to the system instruction, telling the model to deliver a result that has arrived on the next turn, even if the conversation has moved on.
  - Synchronous tools (the default) put an `IN_PROGRESS` tool message in the context and are cancelled on interruption.
- **Timeouts:** a per-tool `timeout_secs`, or the service's `function_call_timeout_secs`, cancels the handler.
  On a timeout Pipecat settles the call as cancelled and runs the LLM again (`_timeout_function_call`, `llm_service.py`).
  - Read tools use `@tool_options(timeout_secs=8)`.
  - The write tools set none on purpose: a cancelled `await asyncio.to_thread(...)` doesn't stop the thread, so the database could commit while the model is told the call didn't complete.
  - Instead, `app/tools.py` waits for a write with `asyncio.wait_for(asyncio.shield(task), 12)`. If that gives up, or the write raises unexpectedly, `AppointmentService.reconcile` reads this call's own token: done means the stored result is returned, otherwise the reply is `outcome_unknown`.
- **Filler speech:** `@llm.event_handler("on_function_calls_started")` receives a list of `FunctionCallFromLLM`, each with `.function_name` and `.tool_call_id`.
  `await tts.queue_frame(TTSSpeakFrame("Let me check that."))` speaks while the tool runs. This follows the upstream examples.
- **Model:** `gpt-6-luna` supports Chat Completions tools only with `reasoning_effort: "none"`, which the bot already sends through `Settings(extra=...)`.
- **Adapter check:** `llm.get_llm_adapter().to_provider_tools_format(ToolsSchema(standard_tools=tools))` converts the schemas to OpenAI's format.
  `ToolsSchema` is in `pipecat.adapters.llm.schemas.tools_schema`. `tests/test_bot_build.py` uses this conversion to catch malformed schemas offline.

## Call identity, duration and ending

- **Call ID:** after `create_transport(runner_args, ...)`, `runner_args.call_data` holds the parsed start message. `call_data.call_id` is the Telnyx `call_control_id` or the Twilio CallSid.
- **Max call duration:** `FastAPIWebsocketParams(session_timeout=600)` fires the transport event `on_session_timeout(transport, websocket)`.
  The bot queues `TTSSpeakFrame(goodbye)` and then `EndFrame()`. On `EndFrame`, the provider's serializer (with `auto_hang_up=True`, the default) ends the call through its REST API.
  Telnyx needs `TELNYX_API_KEY`; Twilio needs `TWILIO_ACCOUNT_SID` and `TWILIO_AUTH_TOKEN`. Without them the serializer raises at call start.
- **Idle timeout:** `PipelineWorker(idle_timeout_secs=runner_args.pipeline_idle_timeout_secs)`. The runner passes 300 s.

## Telnyx

The bot runs on Telnyx by default (`-t telnyx`); `-t twilio` still works with the same pipeline.

- **Webhook:** the runner answers `POST /` with TeXML: `<Connect><Stream url="wss://<proxy>/ws" bidirectionalMode="rtp">`. Point a Telnyx TeXML Application's voice webhook at `https://<proxy>/`.
- **Detection:** `parse_telephony_websocket` recognises Telnyx by a top-level `stream_id` plus `start.call_control_id`. `call_data` has `stream_id`, `call_id` (the `call_control_id`), `outbound_encoding` (from `start.media_format.encoding`), `from` and `to`.
- **Serializer:** `create_transport` builds `TelnyxFrameSerializer(stream_id, call_control_id, outbound_encoding, inbound_encoding="PCMU", api_key=TELNYX_API_KEY)`. Audio is 8 kHz; the default encodings are PCMU.
- **`transport_params`:** the bot's dict replaces Pipecat's defaults, so it needs a `"telnyx"` entry. Both providers share `telephony_params()`, which sets `session_timeout`.
- **Not yet checked on a live call:** the encoding Telnyx actually sends, and Telnyx webhook signature validation (Telnyx signs with Ed25519, unlike Twilio's HMAC).

## Turn events used for consent

Verified in `processors/aggregators/llm_response_universal.py` (v1.15.0).

- **`@user_aggregator.event_handler("on_user_turn_started")`** receives `(aggregator, strategy)`. The bot counts caller turns here.
  - It uses turn *started* rather than `on_user_turn_stopped(aggregator, strategy, message)`: with speculative inference the LLM can run before the stop event.
- **`@assistant_aggregator.event_handler("on_assistant_turn_stopped")`** receives `(aggregator, message)`. `message` is an `AssistantTurnStoppedMessage` with `.content` (the aggregated spoken text) and `.interrupted`.
  - A read-back counts as heard only if the turn was not interrupted and its content contains "Is that correct?".
- **Write rule:** a write needs the latest proposal's token, a heard read-back, and a caller turn started after it (`CallSession.consent_given`).

## Turn detection

- **Default stop strategy:** `TurnAnalyzerUserTurnStopStrategy(LocalSmartTurnAnalyzerV3())` (`turns/user_turn_strategies.py`).
- **Silence limit:** when the analyzer says `INCOMPLETE`, the turn still ends after `SmartTurnParams.stop_secs` of silence (default 3.0). The log shows `End of Turn complete due to stop_secs`.
- **The bot's setting:** `LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=2.0))`, passed as `UserTurnStrategies(stop=[...])`.
  - Imports: `pipecat.audio.turn.smart_turn.base_smart_turn.SmartTurnParams`, `pipecat.audio.turn.smart_turn.local_smart_turn_v3.LocalSmartTurnAnalyzerV3`, `pipecat.turns.user_stop.TurnAnalyzerUserTurnStopStrategy`.

## Prompt caching (OpenAI)

- **Source:** OpenAI's prompt caching guide (developers.openai.com/api/docs/guides/prompt-caching), checked on 2026-11-19.
- **Defaults:** caching is on by default for supported models.
  - For GPT-5.6 and later the minimum cacheable prompt is 1,024 tokens.
  - The guide doesn't name `gpt-6-luna`.
  - It is written around the Responses API; Chat Completions isn't covered explicitly.
- **What it caches:** the reusable prefix can include instructions, tool definitions and conversation history. The whole prefix must match.
  - The guide's advice: put timestamps and other changing content at the end. That is why the prompt ends with TODAY and the calendar.
  - Changing tool definitions or their order breaks the prefix.
- **Lifetime:** at least 30 minutes for GPT-5.6 and later; for earlier models, about 5 to 10 minutes of inactivity, up to an hour.
- **Cost:** cached reads cost 0.1 times the normal input rate (0.05 times for some GPT-6.x models). The guide promises lower latency but gives no numbers.
- **Observed on this bot (Chat Completions, `gpt-6-luna`):** Pipecat logs `prompt tokens: 5346 ... cache read input tokens: 5286` with `LOG_LEVEL=DEBUG`, so caching applies here.
