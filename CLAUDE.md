# Voice agent learning build: ground rules

A phone number answered by a Pipecat pipeline (Twilio + Deepgram + LLM + ElevenLabs). This is a learning project. Read `docs/implementation-plan.md` for the plan.

## Secrets and data (hard rules)

- **Never read, open, print, or summarize `.env`.** It holds real keys. Work from `.env.example` (names only).
- Never hardcode a secret, put one in a log, a test, a fixture, a commit, or a chat message.
- Only `app/config.py` reads environment variables. Everything else receives a `Settings` object.
- Startup must fail fast listing the *names* of missing variables, never their values.
- Fake data only. No real patient information, ever. Test phone numbers and SIDs are obviously fake (`+15550000000`, `CA000...`, `MZ000...`).
  Phone numbers that go through validation (`phonenumbers`) must use fictional ranges that validate: `+1 201-555-01XX`, `+44 7400 123456`, `+92 301 2345678`. `+1555...` fails validation.
- Logs mask phone numbers to the last 4 digits and never print keys or full transcripts of real calls.
- `.env`, `.venv/`, `__pycache__/`, `*.db`, `vendor/`, `recordings/` stay git-ignored. Check `git status` before any commit.

## How to work

- Plan first and wait for approval before writing code. Work one phase at a time, in small steps, each with tests.
- Pipecat's API changes often. Before writing pipeline code, check the installed version's docs and the matching upstream example in `vendor/pipecat`. Do not rely on memory or on the sketch in the plan markdown. If unsure about an import, class name or argument, say so and verify.
- Pin dependencies. Do not upgrade Pipecat without being asked.
- Explain what each new file does and why, briefly. The goal is for me to understand it.
- Prefer small, boring code. No new services, queues or abstractions unless a current need is shown.
- Commit after each working step with a clear message. Never commit secrets.

## Tests

- `pytest` must pass offline using fake environment values only.
- Keep tests that catch real bugs: config validation, Twilio handshake parsing, TwiML and signature checks, prompt guards, and (from Phase 3) write-safety rules.
- Do not write tests that only check framework wiring order, since they break on upgrades.
- Live provider checks are optional and run only when `RUN_LIVE=1`.

## Safety and cost guards for the live server

- Validate Twilio request signatures on `/incoming` once a first call works (it may be disabled for early local testing via `VALIDATE_TWILIO_SIGNATURE`).
- Protect `/ws`: require a short-lived token passed from the TwiML and checked at the start event (verify Twilio's current mechanism).
- Enforce a maximum call duration and an idle timeout so no call runs unbounded.
- Enable Pipecat's built-in metrics (time to first byte, usage) if available, so latency and cost numbers exist from the first call.

## Design rules for later phases (build toward these)

1. **The LLM never writes.** It may only request a tool. Code validates arguments, checks identity, and checks a confirmation flag that *code* sets after a complete read-back, then executes. Tools take patient context from the session, never from model-provided arguments.
2. **Ledger every write.** Before any write, record intent (operation, natural key, status). Then check-before-write, write, re-read to verify, and update status. If the outcome is uncertain, mark it `unknown` and reconcile; never blindly retry a write. Never tell the caller "booked" before verification passes.
3. **Generation IDs on responses.** Each response gets an incrementing generation number. On interruption, bump it; drop any audio, LLM output or read results from an older generation. Write results are always applied to state even if their generation is stale.
4. **History matches what was heard.** After an interruption, store only the text that actually played.
5. **A "yes" counts only after the full read-back played.** Otherwise confirm again.

## Current scope

Phases 1 and 2 only: run the official Pipecat Twilio example with our providers, then rebuild it as our own `app/server.py` and `app/bot.py` with a short voice-first prompt. No database, no tools yet (Phase 3).
