# Voice Agent Build Plan: Pipecat + Twilio + Deepgram + LLM + ElevenLabs

Purpose: a learning build to understand the voice stack underneath platforms like Vapi/Retell, and to get real latency and cost numbers to talk about. Fake data only, never real patient info.

Note: Pipecat changes fast. The code below is a sketch of the shape, not copy-paste truth. Always check the current `pipecat-ai/pipecat` examples (look for the Twilio example under `examples/`) and fix imports and class names to match.

---

## 1. What we're building

A phone number you can call. An AI agent answers, talks naturally, handles interruptions, and can look up and book appointments in a fake records API.

```
Caller <-> Twilio <-> WebSocket <-> FastAPI + Pipecat pipeline
                                      |- Deepgram (STT)
                                      |- LLM (Claude or OpenAI)
                                      |- ElevenLabs (TTS)
                                      |- fake patient records API
```

---

## 2. What we're using and why

| Piece | Choice | Role | Why |
|---|---|---|---|
| Phone line | Twilio number + Media Streams | Gets call audio in and out over a WebSocket | Industry standard, what the job posting names |
| Framework | Pipecat | Wires the pipeline, handles interruptions, VAD, tool calling | Lets us focus on the agent, not socket plumbing |
| STT | Deepgram (streaming) | Speech to text | Fast, handles 8kHz phone audio well |
| LLM | Claude or OpenAI | Decides what to say, calls tools | Either works, pick one with low first-token latency |
| TTS | ElevenLabs (Flash-type model) | Text to speech | Good voices, multilingual (Spanish), streaming |
| Server | FastAPI + uvicorn | Webhook and WebSocket endpoints | Job asks for Python + FastAPI |
| Tunnel | ngrok | Exposes localhost to Twilio | Needed for local dev |
| Storage | SQLite | Fake patients/appointments and per-turn metrics | Simple, no setup |
| Config | `.env` file | API keys | Never commit keys |

Accounts needed: Twilio (trial is OK, only calls verified numbers), Deepgram, ElevenLabs, one LLM provider.

---

## 3. Project layout

```
voice-agent/
  .env
  requirements.txt
  server.py        # FastAPI: /incoming webhook + /ws websocket
  bot.py           # builds and runs the Pipecat pipeline per call
  tools.py         # find_patient, get_appointments, book_appointment
  db.py            # SQLite fake records + metrics table
  prompts.py       # system prompt
  tests/           # text-level and audio-level tests
```

---

## 4. How the pieces connect

1. Twilio gets a call and hits `POST /incoming`.
2. `/incoming` returns TwiML that opens a stream to your server:
   ```xml
   <Response><Connect><Stream url="wss://YOUR_NGROK/ws"/></Connect></Response>
   ```
3. Twilio opens a WebSocket to `/ws` and sends a `start` event (contains `streamSid` and `callSid`) followed by audio frames.
4. `server.py` accepts the socket, reads the `start` event, then hands the socket and IDs to `bot.py`.
5. `bot.py` builds a Pipecat pipeline and runs it until the call ends.

Pipeline order:

```
transport.input() -> STT -> user context aggregator -> LLM -> TTS -> transport.output() -> assistant context aggregator
```

Pipecat's Twilio serializer handles mulaw conversion and the `clear` message on interruptions for you.

---

## 5. Sketch of the code (verify against current Pipecat docs)

`server.py`

```python
import json
from fastapi import FastAPI, WebSocket, Response
from bot import run_bot

app = FastAPI()

@app.post("/incoming")
async def incoming():
    xml = '<Response><Connect><Stream url="wss://YOUR_NGROK/ws"/></Connect></Response>'
    return Response(xml, media_type="text/xml")

@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    # Twilio sends a "connected" message first, then "start"
    await websocket.receive_text()
    start = json.loads(await websocket.receive_text())
    stream_sid = start["start"]["streamSid"]
    call_sid = start["start"]["callSid"]
    await run_bot(websocket, stream_sid, call_sid)
```

`bot.py` (shape only, class names and arguments change between Pipecat versions)

```python
# Typical pieces, check the current Twilio example for exact imports:
#   FastAPIWebsocketTransport + TwilioFrameSerializer   (transport)
#   DeepgramSTTService                                  (STT)
#   OpenAILLMService or AnthropicLLMService             (LLM)
#   ElevenLabsTTSService                                (TTS)
#   SileroVADAnalyzer                                   (voice activity detection)
#   Pipeline, PipelineTask, PipelineRunner              (wiring)

async def run_bot(websocket, stream_sid, call_sid):
    transport = ...   # websocket transport with Twilio serializer, VAD on
    stt = ...         # Deepgram, mulaw 8kHz, language en (later: multi)
    llm = ...         # register tools here
    tts = ...         # ElevenLabs voice_id, Flash model
    context = ...     # system prompt + messages

    pipeline = Pipeline([
        transport.input(), stt, context_aggregator.user(),
        llm, tts, transport.output(), context_aggregator.assistant(),
    ])
    task = PipelineTask(pipeline, params=...)  # interruptions enabled
    await PipelineRunner().run(task)
```

---

## 6. Implementation phases

### Phase 0: Setup (half day)
- Create accounts, get keys, put them in `.env`.
- Buy/claim a Twilio number, install ngrok, install Python deps.
- Done when: a call to your number hits `/incoming` and `/ws` logs `start`.

### Phase 1: Run the official example (half day)
- Clone Pipecat, run its Twilio example as is.
- Swap in Deepgram + ElevenLabs + your LLM.
- Done when: you call and have a basic back-and-forth.

### Phase 2: Move it into your own project (half day)
- Recreate the example in `server.py` + `bot.py`.
- Write a short voice-first system prompt: "You are a clinic scheduling assistant. Reply in 1 or 2 short sentences. Never read lists."
- Done when: it works from your own code.

### Phase 3: Tools and safe writes (1 day)
- Add `find_patient`, `get_appointments`, `book_appointment` against SQLite.
- Identity check first: name + date of birth before sharing anything.
- Write rule: the agent reads details back, the caller says yes, then the write runs. Enforce this in code (a `confirmed` flag your code sets), not just in the prompt.
- Add timeouts and a spoken fallback if a tool is slow or fails.
- Done when: a booking works end to end, and a "no" or correction prevents the write.

### Phase 4: Interruptions and silence (1 day)
- Tune VAD sensitivity and the stop-speaking threshold so "uh-huh" does not cut the agent off, but real interruptions do.
- Handle caller silence: prompt once after about 6 to 8 seconds, then end politely.
- Test on a bad line: speakerphone, noise, walking outside.
- Done when: interruptions feel natural and the agent never talks over itself.

### Phase 5: Metrics (1 day)
- Log per turn: time from end of caller speech to first audio out, LLM time to first token, tokens in/out, TTS characters, whether interrupted.
- Store in SQLite, write a small query for p50/p95 latency.
- Compute cost per minute: Twilio + Deepgram + LLM + ElevenLabs.
- Try 2 or 3 optimizations (shorter prompt, faster model, shorter replies) and record before/after.
- Done when: you have a before/after table with real numbers.

### Phase 6: Testing and monitoring (1 to 2 days)
- Text-level tests: fake caller scripts against the agent logic, assert on tool calls.
- Audio-level tests: generated caller audio with noise, Spanish, interruptions, long silence.
- Save transcripts and logs per call so any bad call can be replayed.
- Simple dashboard or SQL report for latency, interruption rate, tool failures, fallback rate, cost per call.
- Debug habit: for every bad call write the hypothesis, find the log line that proves it, then change code.

### Phase 7: Compare with your hand-rolled approach (optional, 1 day)
- Note what Pipecat did for you (mulaw conversion, `clear` on interruption, VAD, context handling).
- Note what it hides and where you would want more control.
- This comparison is the best material for explaining how you think.

---

## 7. Latency budget to aim for

| Stage | Typical |
|---|---|
| End-of-turn detection | 200 to 400ms |
| LLM first token | 300 to 600ms |
| TTS first audio | 150 to 300ms |
| Network | 50 to 150ms |
| **Total target** | **about 800 to 1200ms** |

---

## 8. Pitfalls to expect

- Version mismatches: Pipecat examples go stale, match your installed version.
- Garbled audio: usually a wrong encoding or sample rate setting.
- False interruptions from echo or noise.
- LLM replies too long for voice (tell it to be brief, enforce a token limit).
- Blocking calls in async code stalling the whole server.
- Trial Twilio only reaches verified numbers.
- Logs containing names and birthdates: redact them even in practice.

---

## 9. If this were real (production notes)

- HIPAA: signed BAAs with every vendor touching audio or text (Twilio, STT, TTS, LLM), encryption, access controls, audit logs.
- Provider outage fallbacks and graceful call handoff.
- Concurrency testing with 5 to 10 simultaneous calls.
- Per-customer config (voice, language, prompt, tools).

---

## 10. Checklist

- [ ] Accounts and keys ready
- [ ] Official Pipecat Twilio example running
- [ ] Own project running the same pipeline
- [ ] Tools with confirm-before-write
- [ ] Interruptions and silence tuned
- [ ] Per-turn metrics and cost per minute
- [ ] Before/after optimization table
- [ ] Tests and replayable call logs
- [ ] Notes on Pipecat vs hand-rolled
