# Voice Agent

An AI phone agent for clinic scheduling. Callers dial a Twilio number and talk to an assistant
that listens, replies in short spoken sentences, and handles interruptions naturally.

```
Caller ⇄ Twilio Media Streams ⇄ WebSocket ⇄ Pipecat pipeline
                                              ├─ Deepgram        speech-to-text
                                              ├─ OpenAI          language model
                                              └─ ElevenLabs      text-to-speech
```

Built on [Pipecat](https://github.com/pipecat-ai/pipecat) 1.15.0. Only synthetic test data is used, never real patient information.

## Project structure

```
.
├── app/
│   ├── bot.py              # pipeline: transport, STT, LLM, TTS, VAD, metrics
│   └── tts.py              # TTS provider factory (ElevenLabs or Kokoro)
├── scripts/
│   └── benchmark_kokoro.py # Kokoro speed test (not part of the image)
├── docs/
│   ├── implementation-plan.md
│   └── pipecat-notes.md    # verified Pipecat 1.15.0 APIs used here
├── Dockerfile
├── requirements.txt        # pinned dependencies
└── .env.example            # required configuration (names only)
```

## Requirements

- Docker. The image targets `linux/amd64` because `pipecat-ai` 1.x needs `onnxruntime>=1.24.3`, which has no Intel-macOS builds.
- [ngrok](https://ngrok.com/), or any public HTTPS tunnel, for local development.
- Accounts with Twilio, Deepgram, ElevenLabs and OpenAI.

## Configuration

Copy `.env.example` to `.env` and fill in the values. `.env` is git-ignored and is never copied into the image.

| Variable | Description |
|---|---|
| `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN` | Twilio credentials, used to end calls through the REST API |
| `DEEPGRAM_API_KEY` | Deepgram speech-to-text |
| `TTS_PROVIDER` | `elevenlabs` (default) or `kokoro`. Kokoro runs locally, needs no key, and its model is baked into the image |
| `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID` | ElevenLabs text-to-speech and the voice to use (required when `TTS_PROVIDER=elevenlabs`) |
| `LLM_PROVIDER` | `openai` (default) |
| `LLM_API_KEY` | API key for the LLM provider |
| `LLM_MODEL` | Optional. Default `gpt-6-luna` |
| `PUBLIC_URL` | Public HTTPS URL that Twilio can reach |

The process reads its configuration only from the environment. Pass it in once, at the entrypoint (`docker run --env-file .env`). The code never loads `.env` itself.

## Running locally

```bash
docker build -t voice-agent .

ngrok http 7860                       # note the public host, e.g. abc123.ngrok-free.app

docker run --rm -p 7860:7860 --env-file .env voice-agent -x <public-host>
```

In the Twilio console, set the phone number's **A call comes in** webhook to `https://<public-host>/` with method `POST`. Then call the number.

## Smoke checks

- The call connects and the agent greets the caller.
- Replies are one or two short sentences.
- Speaking over the agent stops it mid-sentence.
- Hanging up ends the session (the log shows `Client disconnected`).
- The logs show metrics for time to first byte, LLM tokens and TTS characters.
