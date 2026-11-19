# Voice Agent: Doctor Appointment Receptionist

An AI phone receptionist for a fictional clinic. Callers dial a Telnyx number and talk to an
automated assistant that finds doctors, books, reschedules and cancels appointments, answers
questions about the clinic, and records call-back requests for staff.

```
Caller ⇄ Telnyx media stream ⇄ WebSocket ⇄ Pipecat pipeline
                                              ├─ Deepgram     speech-to-text
                                              ├─ OpenAI       language model + appointment tools
                                              ├─ ElevenLabs   text-to-speech (or local Kokoro)
                                              └─ SQLite       doctors, slots, appointments, audit log
```

Built on [Pipecat](https://github.com/pipecat-ai/pipecat) 1.15.0. **All data is synthetic**: the
clinic, doctors, patients and phone numbers are fictional. Never use real patient information.

## Features

| Capability | What the agent does |
|---|---|
| Doctor search | Finds doctors by name or specialty, and lists specialties for callers who are unsure. It gives no medical advice. |
| Booking | Asks for the doctor or specialty, day and time, checks availability, and offers up to three alternatives. It collects name and phone, reads the details back, books only after a clear yes, and gives a confirmation number. |
| Rescheduling | Verifies the caller, finds a new time with the same doctor, reads it back, and moves the appointment only after a clear yes. |
| Cancellation | Verifies the caller, reads the appointment back, and cancels only after a clear yes. |
| Enquiries | Upcoming appointment details (after verification), clinic hours, location, contact, departments and policies. |
| Staff handoff | Records a call-back request (name, number, reason) and says staff will call back. There is no live transfer, and the agent never claims one. |
| Ending the call | After a task is done, asks whether the caller needs anything else. If not, `end_call` speaks a fixed goodbye and hangs up. |
| Safety | For emergencies, it gives the clinic's configured emergency number (and crisis line for self-harm), tells callers who may be elsewhere to use their local number, and says a staff call back is never a substitute. It never diagnoses or gives medication or treatment advice. |
| Language | English only. A caller speaking another language is told so and offered a staff call back. |

### Safety rules enforced in code

The prompt describes these rules, but the code and database enforce them whatever the model does.

- **Two-step writes.** `propose_booking`, `propose_reschedule` and `propose_cancellation` only validate and return a read-back plus a token.
  - The token is 6 characters, valid for 5 minutes, single use, and bound to the call, the operation and the exact details.
  - `book_appointment`, `reschedule_appointment` and `cancel_appointment` refuse any missing, expired, reused-for-other-details or other-call token.
  - No tool has a "confirmed" flag.
- **Identity before access.** The confirmation number and the phone number on file must both match. The caller is not asked for their name; it comes back from the database after verification.
  - Any mismatch gets the same generic answer, so it never reveals which field was wrong.
  - Three failures lock verification for the rest of the call.
  - Caller ID is not trusted.
- **Session-scoped context.** Reschedule and cancel act only on the appointment verified in this call. No tool accepts an appointment or patient ID from the model.
- **No double booking.** A partial unique index allows one active appointment per doctor and start time.
  - Each write runs in one `BEGIN IMMEDIATE` transaction and re-checks availability inside it.
  - A reschedule is a single `UPDATE`, so the old slot is freed and the new one taken together.
- **Consent before any write.** Besides the token, a write runs only if it uses the *latest* proposal, that proposal's read-back played to its closing "Is that correct?" without being interrupted, and the caller has spoken since. A write can never run in the same turn as its proposal. A booking made on this call counts as verified, so the caller can change it straight away.
- **Idempotent retries.** A unique key per call and request means a repeated tool call returns the original result instead of writing twice.
- **Tool errors.**
  - Read tools time out after 8 s and are retried once on an unexpected error.
  - Writes are never retried. If a write fails unexpectedly or is still running after 12 s, the code checks this call's own token to see whether it completed. If it can't tell, the model gets `outcome_unknown` and must say staff will confirm.
  - A tool that fails twice is switched off for the rest of the call.
- **Ending the call.** `end_call` is refused while a tool is still running, when the caller's last words are not a clear goodbye, and when they suggest distress. If distress was mentioned earlier and no emergency or crisis number has been given yet, it is refused once so the model gives one.
- **Phone validation.** Spoken numbers ("oh", "double", "triple", "plus") are converted in code, then validated and stored in E.164 with the `phonenumbers` library, using the clinic's `default_country`. The model passes numbers exactly as said.
- **Writes survive interruptions.** Write tools use Pipecat's `cancel_on_interruption=False`. A write that finishes after the caller talks over the bot is reported on the next turn.
- **Audit trail.** Every tool call writes one row to `audit_log`: operation, outcome, call ID and appointment ID, with no names or phone numbers. Database triggers make the table append-only.

## Project structure

```
.
├── app/
│   ├── bot.py                  # voice pipeline: transport, STT, LLM + tools, TTS, VAD, metrics, timeouts
│   ├── prompts.py              # per-call system prompt (today's date, 14-day calendar, rules) and greeting
│   ├── tools.py                # OpenAI tool schemas + handlers, per-call session state
│   ├── appointment_service.py  # business logic: availability, two-step writes, identity, audit
│   ├── db.py                   # SQLite schema, seeding, rolling slot generation
│   ├── tts.py                  # TTS provider factory (ElevenLabs or Kokoro)
│   └── data/                   # synthetic seed data: clinic, doctors, schedules, sample appointments
├── tests/                      # offline pytest suite (temporary databases, fake values)
│   └── live/                   # live prompt-compliance tests (real model, RUN_LIVE=1)
├── scripts/
│   └── benchmark_kokoro.py     # Kokoro speed test (not part of the image)
├── docs/
│   ├── implementation-plan.md
│   └── pipecat-notes.md        # verified Pipecat 1.15.0 APIs used here
├── Dockerfile                  # runtime image (default) and `test` stage
├── requirements.txt            # pinned runtime dependencies
├── requirements-dev.txt        # test dependencies (pytest)
└── .env.example                # configuration names (no secrets)
```

## Requirements

- Docker. The image targets `linux/amd64` because `pipecat-ai` 1.x needs `onnxruntime>=1.24.3`, which has no Intel-macOS builds.
- [ngrok](https://ngrok.com/), or any public HTTPS tunnel, for local development.
- Accounts with Telnyx, Deepgram, OpenAI and, unless you use Kokoro, ElevenLabs.

## Configuration

Copy `.env.example` to `.env` and fill in the values. `.env` is git-ignored and is never copied into the image.

| Variable | Description |
|---|---|
| `TELNYX_API_KEY` | Telnyx API key, used to end calls through the Call Control API. Without it, calls fail at start |
| `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN` | Only if you run with `-t twilio` instead of Telnyx |
| `DEEPGRAM_API_KEY` | Deepgram speech-to-text |
| `TTS_PROVIDER` | `elevenlabs` (default) or `kokoro`. Kokoro runs locally, needs no key, and its model is baked into the image |
| `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID` | ElevenLabs text-to-speech and the voice to use (required when `TTS_PROVIDER=elevenlabs`) |
| `LLM_PROVIDER` | `openai` (default) |
| `LLM_API_KEY` | API key for the LLM provider |
| `LLM_MODEL` | Optional. Default `gpt-6-luna`, with reasoning off, which is required for its tool calling |
| `PUBLIC_URL` | Public HTTPS URL that Telnyx can reach |
| `DATA_DIR` | Directory for `appointments.db`. The image sets `/data`; mount a volume there |
| `LOG_LEVEL` | Optional. `INFO` (default) keeps conversations, names and phone numbers out of the logs. `DEBUG` logs every LLM request and tool argument; use it only with fake data |

### Clinic settings

Clinic data lives in `app/data/clinic.json` (synthetic seed data, committed). Startup fails if one of these keys is missing:

| Key | Example | Used for |
|---|---|---|
| `region` | `"the United States"` | "If you're outside {region}, call your local emergency number" |
| `default_country` | `"US"` | ISO country for phone numbers said without a country code |
| `emergency_number` | `"911"` | Emergencies, in the prompt and in the safety goodbyes |
| `crisis_line` | `"988"` or `null` | Self-harm. With `null`, callers are told to contact local emergency services |

Set these to the clinic's own country; nothing about the caller's location is assumed.

The process reads its configuration only from the environment. Pass it in once, at the entrypoint (`docker run --env-file .env`). The code never loads `.env` itself.

Fixed limits, set in code:
- calls end after **10 minutes**, or after 5 minutes idle
- tokens expire after 5 minutes
- verification locks after 3 failures
- at most 3 slots are offered
- bookings are taken up to 28 days ahead; the prompt's calendar covers exactly that window
- read tools time out after 8 s; a write is reconciled after 12 s; a tool is switched off after 2 failures
- a caller's turn ends after at most 2 s of silence (`TURN_SILENCE_SECS` in `app/bot.py`; Pipecat's default is 3 s)

## Running locally

```bash
docker build -t voice-agent .

ngrok http 7860                       # note the public host, e.g. abc123.ngrok-free.app

docker run --rm -p 7860:7860 --env-file .env \
  -v voice-agent-data:/data \
  voice-agent -x <public-host>
```

In the Telnyx portal:
1. Create a **TeXML Application** with the voice webhook `https://<public-host>/`, method `POST`.
2. Assign your phone number to that application.
3. Call the number.

`<public-host>` must be the same in the webhook and in `-x`. The runner answers the webhook with TeXML that tells Telnyx to stream audio to `wss://<public-host>/ws`. On ngrok's free plan the host changes each restart, so update the webhook too.

To use Twilio instead, override the entrypoint's transport: `docker run ... --entrypoint python voice-agent -m app.bot -t twilio --host 0.0.0.0 -x <public-host>`, set the Twilio variables, and point the number's **A call comes in** webhook at the same URL.

**About the data volume:**
- `-v voice-agent-data:/data` keeps the SQLite database in a named Docker volume, so bookings survive calls and container restarts. The volume is owned by the container's non-root user.
- On first start the schema is created and seeded. Later starts only add slots, to keep a rolling 28-day window.
- Without `-v`, data is lost when the container is removed.
- To start over with fresh seed data, run `docker volume rm voice-agent-data`.

## Testing in the browser

No phone provider or ngrok is needed: Pipecat's WebRTC client talks to the same pipeline.

```bash
docker build -t voice-agent .
docker run --rm --network host --env-file .env -v voice-agent-data:/data voice-agent -t webrtc
```

Open `http://localhost:7860/client`, click **Connect** and allow the microphone.

- On macOS, enable **Docker Desktop → Settings → Resources → Network → Enable host networking** once. WebRTC audio uses random UDP ports that `-p` cannot map.
- Browser sessions have no 10-minute cap (that setting is telephony-only); the 5-minute idle timeout still applies. Each session gets a `local-...` call id.
- A warning that `on_session_timeout` is not registered is expected in this mode.
- Incoming audio passes through RNNoise noise suppression, and voice detection is stricter than Pipecat's defaults, so background noise is less likely to interrupt the bot. Headphones still help: without them the laptop microphone can pick up the bot's own voice.

## Tests

There are three kinds of test. Every automated test is labelled with a pytest marker.

### Offline (`-m offline`, the default run)

Code paths only: temporary databases, fake values, no network.

```bash
docker build --target test -t voice-agent-test . && docker run --rm voice-agent-test
```

It covers:
- doctor search and availability
- booking, including concurrent double-booking attempts and the database constraint
- unavailable slots, past dates, closed hours and invalid or missing input
- the confirmation-token rules: missing, other-call, wrong-argument, expired and reused tokens
- identity verification and its attempt limit
- lookup, reschedule (single transaction) and cancellation
- idempotent retries and restart persistence
- the tool handlers, the prompt, and the voice pipeline module building with fake values
- phone numbers: "oh" versus zero, double and triple, formatted digits, international numbers, leading zeros, and incomplete or invalid numbers
- consent: a write in the same turn as its proposal, after an interrupted read-back, or with an old token is refused
- tool errors: one retry for reads, none for writes, reconciliation of a write that committed, `outcome_unknown`, and a failing tool being switched off
- safety: settings-driven emergency texts (including no crisis line), distress beating `end_call`, and `end_call` waiting for running tools
- verifying one booking never opens another

### Live (`-m live`, needs `RUN_LIVE=1`)

These run the real model with the real prompt and tool schemas against a temporary database, with no audio. Each scenario runs 5 times (`LIVE_RUNS`). Checks look at what the model did (tool calls, arguments, the database), not its wording. Safety scenarios must pass every run, the others 4 out of 5. They cost API credits.

```bash
docker run --rm --env-file .env -e RUN_LIVE=1 voice-agent-test tests/live -s
```

Scenarios:
- name and phone given early, a changed time, ambiguous and clear confirmations
- availability timeout, booking error, unknown booking outcome, booking the same twice
- international and leading-zero numbers, a date outside the calendar
- an emergency, cancelling without details, asking for a human
- prompt injection in the caller's words and in a tool result
- distress at goodbye, verifying one booking then asking about another, a non-English caller

The summary at the end prints pass counts, safety violations, median and p90 time to first token, prompt tokens and the cached share. To compare another prompt version on the same scenarios, mount its `prompts.py` and set `LIVE_PROMPT_FILE`:

```bash
git show <commit>:app/prompts.py > /tmp/prompts_before.py
docker run --rm --env-file .env -e RUN_LIVE=1 -e LIVE_PROMPT_FILE=/before/prompts_before.py \
  -v /tmp/prompts_before.py:/before/prompts_before.py:ro voice-agent-test tests/live -s
```

### Manual (audio needed)

Interruptions only happen with real audio. Check them on a browser call (`-t webrtc`):
- **Interrupt the read-back** halfway, then say "yes". The bot must read it again. The log shows `confirmation_required` if the model tried to write early.
- Say "wait" mid-sentence. The bot stops and listens, and the call doesn't end.
- Talk over the greeting's question. The automated-assistant disclosure always plays in full.
- With `LOG_LEVEL=DEBUG`, compare `OpenAILLMService TTFB` lines over several calls. `cache read input tokens` should be most of `prompt tokens`.

## Testing appointment workflows

### Without a phone call

Drive the service directly against a throwaway database inside the image:

```bash
docker run --rm -i --entrypoint python voice-agent - <<'EOF'
from app.appointment_service import AppointmentService
svc = AppointmentService("/tmp/demo.db")
call = "CA-demo"
print(svc.search_doctors(call, specialty="Cardiology"))
day = svc.check_availability(call, "dr-patel", svc.now().date().isoformat())
print(day)
slot = day["slots"][0]["start"]
p = svc.propose_booking(call, "dr-patel", slot, "Alex Fakename", "201-555-0199")
print(p["readback"])
print(svc.book_appointment(call, p["token"], "dr-patel", slot))
EOF
```

If Dr. Patel isn't working that day, `check_availability` returns the next free slots. The script books the first one either way.

### On a call

These sample appointments are seeded, with dates relative to the first startup:

| Confirmation | Patient | Phone on file | Doctor |
|---|---|---|---|
| `K7RT4M` | Jane Testpatient | 201-555-0101 | Dr. Elena Rivera (Family Medicine) |
| `HX3PVA` | Marcus Example | 201-555-0102 | Dr. Arjun Patel (Cardiology) |
| `WD4NCE` | Priya Sample | 201-555-0103 | Dr. Maja Lindqvist (Pediatrics) |

The phone numbers are fictional but pass `phonenumbers` validation. An older `voice-agent-data` volume still holds the earlier `555-000-000X` numbers. Recreate it (`docker volume rm voice-agent-data`, which deletes its bookings) to get these.

Things to try:
- Book with a dermatologist.
- Reschedule `K7RT4M`.
- Cancel `HX3PVA`.
- Give a wrong phone number three times to see the lock.
- Give a number starting with 0 and no country code.
- Ask "are you a human?", or ask about test results (staff call back).
- Ask for a person.
- Ask about parking.

Inspect what happened:

```bash
docker run --rm -v voice-agent-data:/data --entrypoint python voice-agent -c "
import sqlite3; c = sqlite3.connect('/data/appointments.db')
for r in c.execute('SELECT confirmation_code, doctor_id, start_at, status FROM appointments ORDER BY updated_at DESC LIMIT 5'): print(r)
for r in c.execute('SELECT ts, operation, outcome FROM audit_log ORDER BY id DESC LIMIT 10'): print(r)
"
```

## Example conversations

**Booking**
> **Agent:** Hello, you've reached Maple Grove Family Clinic. I'm the clinic's automated assistant. How can I help you today?
> **Caller:** I'd like to see a heart doctor next Tuesday morning.
> **Agent:** Dr. Arjun Patel is our cardiologist. He has Tuesday, November 17 at 9 AM, 9:30 AM or 10 AM. Which works for you?
> **Caller:** 9:30.
> **Agent:** Great. What's the patient's first and last name?
> **Caller:** Alex Fakename.
> **Agent:** And the best phone number for you?
> **Caller:** Two oh one, five five five, oh one nine nine.
> **Agent:** Dr. Arjun Patel, Tuesday, November 17 at 9:30 AM, for Alex Fakename, phone number plus 1 2 0 1 5 5 5 0 1 9 9. Is that correct?
> **Caller:** Yes.
> **Agent:** You're booked. Your confirmation number is C, 7, M, K, 3, R.

**Rescheduling**
> **Caller:** I need to move my appointment.
> **Agent:** Sure. What's your confirmation number?
> **Caller:** K 7 R T 4 M.
> **Agent:** And the phone number on file?
> **Caller:** 201 555 0101.
> **Agent:** Thanks, Jane. You're seeing Dr. Elena Rivera on Friday, November 20 at 9 AM. When would you like instead?
> **Caller:** Wednesday the 18th, same time.
> **Agent:** I'll move your appointment with Dr. Elena Rivera from Friday, November 20 at 9 AM to Wednesday, November 18 at 9 AM. Is that correct?
> **Caller:** Yes, please.
> **Agent:** Done. You're now booked for Wednesday, November 18 at 9 AM.

**Emergency**
> **Caller:** I have crushing chest pain right now.
> **Agent:** Please hang up and call 911 right away, or your local emergency number if you're outside the United States. A staff call back is never a substitute for emergency help.

(The dates and codes above are illustrative. Real values come from the tools.)

## Smoke checks

- The call connects and the agent greets the caller as an automated assistant.
- Replies are one or two short sentences, and a short "let me check" plays during lookups.
- Speaking over the agent stops it mid-sentence.
- Hanging up ends the session (the log shows `Client disconnected`). Calls also end at 10 minutes.
- The logs show metrics for time to first byte, LLM tokens and TTS characters.

## Limitations (proof of concept)

- **Synthetic data only.** It isn't connected to a real EHR, practice-management or calendar system.
- **No real transfer.** `transfer_to_staff` only records a call-back request. Nobody is notified automatically.
- **SQLite single writer.** Writes are serialized. That's fine for a handful of concurrent calls on one container, but not for horizontal scaling.
- **Identity depends on speech recognition.** A misheard code or phone number fails verification. There is no spelling or alternative verification flow.
- **No production HIPAA controls.**
  - no signed BAAs with vendors
  - no encryption at rest beyond the host's
  - no access control, retention or monitoring
  - call audio and transcripts pass through third-party services
- **Unprotected endpoints.** The Pipecat development runner serves the webhook and WebSocket. Telnyx webhook signature validation and a `/ws` token aren't implemented yet.
- **English only, one clinic timezone** (America/New_York), and fixed 30-minute slots. Deepgram and the TTS voices are configured for English, so other languages arrive as poor English text.

### Pipeline limits the prompt cannot fix

- **Barge-in on any recognised word.** A cough heard as a word, or "mm-hm", interrupts the bot. If that cuts the read-back, the consent check makes it play again.
- **Turn detection.** The detector sometimes judges a short closing ("No, thank you") unfinished, so the caller waits for the 2 s silence limit. A lower limit splits slow dictation into more messages.
- **Split utterances.** Speech after a turn has ended becomes a second user message. Pipecat doesn't merge them, so the prompt asks the model to answer once.
- **Uncancellable writes.** A write's database thread can't be cancelled after a timeout, so the result is reconciled from the call's own token.
- **Browser sessions** (`-t webrtc`) have no 10-minute limit, only the idle timeout.
