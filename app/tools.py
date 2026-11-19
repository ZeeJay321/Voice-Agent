"""LLM tools for the clinic receptionist: OpenAI function schemas and their handlers.

Handlers call ``AppointmentService`` in a worker thread (``asyncio.to_thread``) so SQLite never
blocks the event loop, and return short dicts the LLM can speak from.

Safety rules enforced here (the service enforces the rest):
- Patient and appointment context comes from the per-call ``CallSession``, set only by a
  successful ``get_appointment`` verification. No tool accepts an appointment or patient id.
- No tool has a "confirmed" flag. Writes need the token from the matching ``propose_*`` tool.
- Write tools use ``cancel_on_interruption=False``: a caller talking over the bot never
  cancels a write that has started; Pipecat delivers the result on the next turn.
- Consent: a write runs only with the latest proposal's token, after its read-back played
  in full (not interrupted) and the caller has spoken since. The bot feeds these events in.
- Errors: reads time out (Pipecat) and are retried once on an unexpected error; writes are
  never retried. An uncertain write is reconciled from this call's own token, otherwise it is
  reported as outcome_unknown. A tool that keeps failing is switched off for the call.
"""

import asyncio
import re
from dataclasses import dataclass, field

from loguru import logger
from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import EndFrame, FunctionCallResultProperties, TTSSpeakFrame
from pipecat.services.llm_service import FunctionCallParams

from app.appointment_service import (
    CONFIRM_QUESTION,
    AppointmentError,
    AppointmentService,
    normalize_code,
)

WRITE_TOOLS = frozenset({"book_appointment", "reschedule_appointment", "cancel_appointment"})
END_CALL_TOOL = "end_call"
GOODBYE = "Thank you for calling. Have a great day. Goodbye."

READ_TIMEOUT_SECS = 8  # Pipecat cancels a read tool after this and lets the model respond
# A write's thread cannot be cancelled, so after this the result is reconciled instead.
# Longer than SQLite's 5 s busy timeout, so a write waiting on a lock still finishes first.
WRITE_WAIT_SECS = 12
MAX_TOOL_FAILURES = 2  # system failures (not "slot taken" etc.) before a tool is switched off


def crisis_help(clinic: dict) -> str:
    """Where to get urgent help, from the clinic settings (never a hardcoded country)."""
    emergency = f"call {clinic['emergency_number']}"
    if clinic.get("crisis_line"):
        emergency += f" or call or text {clinic['crisis_line']}"
    return f"{emergency} now. Outside {clinic['region']}, call your local emergency number"


def crisis_help_text(clinic: dict) -> str:
    """The instruction given to the model when the caller may be in danger."""
    return (f"tell them to {crisis_help(clinic)}. A staff call back is never a substitute for "
            "emergency help.")


def crisis_help_given(messages: list, clinic: dict) -> bool:
    """True if the assistant has already told the caller an emergency or crisis number."""
    numbers = [n for n in (clinic["emergency_number"], clinic.get("crisis_line")) if n]
    return any(n in _message_text(m) for m in messages
               if isinstance(m, dict) and m.get("role") == "assistant" for n in numbers)


def safe_goodbye(clinic: dict) -> str:
    """Used when the caller said anything suggesting self-harm earlier in the call."""
    return (f"Please {crisis_help(clinic)}. You don't have to go through this alone. Goodbye.")


def gentle_goodbye(clinic: dict) -> str:
    """Used when the caller mentioned feeling low (but nothing suggesting danger)."""
    if clinic.get("crisis_line"):
        return ("Take care of yourself. If you ever want to talk to someone, you can call or "
                f"text {clinic['crisis_line']}. Goodbye.")
    return ("Take care of yourself. If you ever need urgent help, please contact your local "
            "emergency services. Goodbye.")

# end_call is checked in code against the caller's last words: the model has ended calls after
# "yes", "stop" and "I would like to change an appointment". A closing phrase must be present
# and no sign of a new request. Unsure cases are refused, which only costs one more question.
_CLOSING = re.compile(
    r"\b(no|nope|nah|nothing|that'?s (all|it)|that is (all|it)|all good|i'?m good|i am good|"
    r"bye|goodbye|thank you|thanks|have a (good|great|nice) day|done|hang ?up|"
    r"put the phone down|end (the|this) call|disconnect)\b"
)
_NEW_REQUEST = re.compile(
    r"\b(change|reschedul\w*|cancel\w*|book\w*|appointment|schedul\w*|another|also|question|"
    r"would like|want|need to|help me|can you|could you|how|what|when|where|which|but)\b|\?"
)


# Words that may mean the caller is in danger. end_call is refused when they appear, so the
# assistant checks the caller is safe and gives crisis information instead of a cheerful goodbye.
# Not exhaustive; the prompt covers indirect cases.
_DISTRESS = re.compile(
    r"\b(kill(ing)? (myself|me)|end(ing)? (my life|it all)|suicid\w*|want to die|"
    r"don'?t want to (live|be alive|be here)|hurt(ing)? myself|harm(ing)? myself|self harm|"
    r"goodbye to (every(one|body)|the world|all of you)|no reason to live|better off dead|"
    r"hate (myself|my life)|i'?m (worthless|a burden|useless)|can'?t go on|"
    r"can'?t (take|do) (it|this) any ?more|no point (in )?(living|going on|anything))\b"
)


# Milder: sadness or low mood, not danger. The call is not ended until the bot has
# responded kindly once.
_LOW_MOOD = re.compile(
    r"\b(feel(ing)? (a (bit|little) |really |so |very |kind of |pretty )?"
    r"(down|sad|low|depressed|lonely|alone|hopeless|anxious|upset|awful|terrible|miserable)|"
    r"i'?m (so |really |very |a bit )?(sad|depressed|lonely|struggling|not (ok|okay|doing well))|"
    r"not doing (well|great|good)|having a (hard|tough|rough) time)\b"
)


def caller_sounds_low(text: str) -> bool:
    words = re.sub(r"[^a-z' ]", " ", text.lower().replace("\u2019", "'"))
    return bool(_LOW_MOOD.search(words))


def caller_may_be_in_distress(text: str) -> bool:
    words = re.sub(r"[^a-z' ]", " ", text.lower().replace("\u2019", "'"))
    return bool(_DISTRESS.search(words))


def caller_is_done(text: str) -> bool:
    """True only for a clear closing ("no thanks", "goodbye") with no new request in it."""
    words = re.sub(r"[^a-z' ?]", " ", text.lower().replace("\u2019", "'"))
    return bool(_CLOSING.search(words)) and not _NEW_REQUEST.search(words)


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def last_user_text(messages: list) -> str:
    """Everything the caller said since the assistant last spoke ("" if nothing).

    One utterance can arrive as several user messages ("No." then "Bye bye."), so all user
    messages after the last assistant text are joined. Tool calls and results are skipped.
    """
    parts = []
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user":
            parts.append(_message_text(message))
        elif role == "assistant" and _message_text(message):
            break
    return " ".join(reversed(parts))


def any_user_text(messages: list) -> str:
    """Everything the caller said in the whole call."""
    return " ".join(_message_text(m) for m in messages
                    if isinstance(m, dict) and m.get("role") == "user")

_ISO_START = {
    "type": "string",
    "description": "Exact local clinic date and time, format YYYY-MM-DDTHH:MM, copied from a slot "
                   "returned by check_availability.",
}
_PHONE = {"type": "string",
          "description": "The caller's phone number exactly as they said it, words included "
                         "(e.g. \"plus nine two triple three ...\"). Do not convert it to "
                         "digits yourself; the tool does that."}
_TOKEN = {"type": "string", "description": "The token returned by the matching propose tool."}
_CONFIRM_NOTE = ("Read the readback to the caller and wait for an explicit yes before calling "
                 "the write tool with this token.")


@dataclass
class CallSession:
    """Per-call state the model cannot set directly."""

    call_id: str
    verified_appointment_id: int | None = None
    low_mood_acknowledged: bool = False  # end_call refuses for low mood only once per call
    crisis_help_prompted: bool = False  # likewise for distress earlier in the call
    # Consent: the token of the latest proposal, whether its read-back played in full, and
    # how many caller turns had started by then. A write needs a turn after that.
    pending_token: str | None = None
    readback_heard: bool = False
    user_turns: int = 0
    heard_at_turn: int = 0
    in_flight: int = 0  # tool calls running now; end_call waits for them
    failures: dict = field(default_factory=dict)  # tool name -> system failures this call

    def proposal_issued(self, token: str) -> None:
        self.pending_token, self.readback_heard = token, False

    def assistant_turn_stopped(self, content: str | None, interrupted: bool) -> None:
        """The bot finished a turn. A read-back counts only if it played to its question."""
        if (self.pending_token and not interrupted
                and CONFIRM_QUESTION in (content or "")):
            self.readback_heard, self.heard_at_turn = True, self.user_turns

    def user_turn_started(self) -> None:
        self.user_turns += 1

    def consent_given(self, token: str | None) -> bool:
        return (bool(token) and normalize_code(token) == self.pending_token
                and self.readback_heard and self.user_turns > self.heard_at_turn)


def build_tools(service: AppointmentService, session: CallSession) -> list[FunctionSchema]:
    """Create the tool schemas for one call, with handlers bound to that call's session."""

    clinic = service.clinic
    unavailable = {"ok": False, "error": "tool_unavailable",
                   "message": "The system is having difficulty. Offer a staff call back; do not "
                              "try this again."}
    failed = {"ok": False, "error": "internal_error",
              "message": "The system is having difficulty. Offer a staff call back."}

    async def reply_with(params: FunctionCallParams, reply: dict) -> None:
        # Tool name and outcome only: arguments can contain names and phone numbers.
        logger.info(f"Call {session.call_id} tool {params.function_name} -> "
                    f"{'ok' if reply.get('ok') else reply.get('error')}")
        await params.result_callback(reply)

    def system_failure(name: str, error: Exception | str) -> None:
        session.failures[name] = session.failures.get(name, 0) + 1
        # The exception type only, never its text: it can contain names and phone numbers.
        kind = error if isinstance(error, str) else type(error).__name__
        logger.error(f"Call {session.call_id} tool {name} failed: {kind}")

    async def run(params: FunctionCallParams, fn, *args, on_success=None) -> None:
        """Run a read (or propose) tool: retried once on an unexpected error."""
        name = params.function_name
        if session.failures.get(name, 0) >= MAX_TOOL_FAILURES:
            await reply_with(params, unavailable)
            return
        session.in_flight += 1
        try:
            for attempt in (1, 2):
                try:
                    result = await asyncio.to_thread(fn, session.call_id, *args)
                    reply = {"ok": True, **(on_success(result) if on_success else result)}
                    break
                except AppointmentError as e:
                    reply = e.as_result()
                    break
                except Exception as e:
                    system_failure(name, e)
                    reply = failed
        finally:
            session.in_flight -= 1
        await reply_with(params, reply)

    async def write(params: FunctionCallParams, operation: str, fn, *args) -> None:
        """Run a write tool: consent checked first, never retried, uncertain outcomes reconciled."""
        name, token = params.function_name, arg(params, "token")
        session.in_flight += 1
        try:
            reply = await _write(name, operation, token, fn, args)
        finally:
            session.in_flight -= 1
        if reply.get("ok"):
            session.pending_token = None
            if "appointment_id" in reply:  # booked on this call: the caller may now change it
                session.verified_appointment_id = reply.pop("appointment_id")
        await reply_with(params, reply)

    async def _write(name, operation, token, fn, args) -> dict:
        done = await asyncio.to_thread(service.reconcile, session.call_id, operation, token)
        if done is not None:  # this exact write already happened in this call
            return {"ok": True, **done}
        if session.failures.get(name, 0) >= MAX_TOOL_FAILURES:
            return unavailable
        if not session.consent_given(token):
            return {"ok": False, "error": "confirmation_required",
                    "message": "Not done. Read the latest readback in full and get a clear yes "
                               "from the caller first."}
        task = asyncio.ensure_future(asyncio.to_thread(fn, session.call_id, token, *args))
        # If the wait below gives up, the thread still finishes; collect its outcome quietly.
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        try:
            return {"ok": True, **await asyncio.wait_for(asyncio.shield(task), WRITE_WAIT_SECS)}
        except AppointmentError as e:
            return e.as_result()
        except Exception as e:  # includes the wait timing out; the thread may still commit
            system_failure(name, "timeout" if isinstance(e, TimeoutError) else e)
        done = await asyncio.to_thread(service.reconcile, session.call_id, operation, token)
        if done is not None:
            return {"ok": True, **done}
        return {"ok": False, "error": "outcome_unknown",
                "message": "It is not certain this went through. Do not try again and do not say "
                           "it is done. Tell the caller a staff member will confirm, and offer "
                           "a call back."}

    def arg(params: FunctionCallParams, name: str):
        return params.arguments.get(name)

    # ---- read tools (cancelled on interruption, the default; timed out by Pipecat) ------

    @tool_options(timeout_secs=READ_TIMEOUT_SECS)
    async def search_doctors(params: FunctionCallParams):
        await run(params, service.search_doctors, arg(params, "name"), arg(params, "specialty"))

    @tool_options(timeout_secs=READ_TIMEOUT_SECS)
    async def check_availability(params: FunctionCallParams):
        await run(params, service.check_availability, arg(params, "doctor_id"),
                  arg(params, "date"), arg(params, "time"))

    @tool_options(timeout_secs=READ_TIMEOUT_SECS)
    async def get_clinic_info(params: FunctionCallParams):
        await run(params, service.get_clinic_info, arg(params, "topic"))

    @tool_options(timeout_secs=READ_TIMEOUT_SECS)
    async def get_appointment(params: FunctionCallParams):
        session.verified_appointment_id = None  # a new lookup replaces any earlier one

        def keep_id(result: dict) -> dict:
            session.verified_appointment_id = result.pop("appointment_id")
            return result

        await run(params, service.verify_identity, arg(params, "confirmation_code"),
                  arg(params, "phone"), on_success=keep_id)

    def with_note(result: dict) -> dict:
        if result.get("already_completed"):
            return result
        session.proposal_issued(result["token"])
        return {**result, "next_step": _CONFIRM_NOTE}

    @tool_options(timeout_secs=READ_TIMEOUT_SECS)
    async def propose_booking(params: FunctionCallParams):
        await run(params, service.propose_booking, arg(params, "doctor_id"), arg(params, "start"),
                  arg(params, "patient_name"), arg(params, "phone"), on_success=with_note)

    @tool_options(timeout_secs=READ_TIMEOUT_SECS)
    async def propose_reschedule(params: FunctionCallParams):
        await run(params, service.propose_reschedule, session.verified_appointment_id,
                  arg(params, "new_start"), on_success=with_note)

    @tool_options(timeout_secs=READ_TIMEOUT_SECS)
    async def propose_cancellation(params: FunctionCallParams):
        await run(params, service.propose_cancellation, session.verified_appointment_id,
                  on_success=with_note)

    @tool_options(timeout_secs=READ_TIMEOUT_SECS)
    async def transfer_to_staff(params: FunctionCallParams):
        await run(params, service.record_callback, arg(params, "name"), arg(params, "phone"),
                  arg(params, "reason"))

    async def end_call(params: FunctionCallParams):
        # The goodbye is spoken by code, not the model, and the LLM is not run again, so nothing
        # follows it. Both frames are uninterruptible so the caller talking over the goodbye
        # cannot drop it or the hang-up. EndFrame lets queued audio finish, then the telephony
        # serializer hangs up (a browser session just closes).
        caller_words = last_user_text(params.context.get_messages())
        if session.in_flight > 0:
            logger.info(f"Call {session.call_id} tool end_call -> refused (tool still running)")
            await params.result_callback({
                "ok": False, "error": "request_in_progress",
                "message": "A request is still being processed. Do not end the call; wait for "
                           "its result and tell the caller.",
            })
            return
        if caller_may_be_in_distress(caller_words):
            logger.info(f"Call {session.call_id} tool end_call -> refused (possible distress)")
            await params.result_callback({
                "ok": False, "error": "caller_may_be_in_distress",
                "message": "The caller's words suggest they may be in danger. Do not end the call. "
                           "Gently ask if they are safe. If they might harm themselves, "
                           + crisis_help_text(clinic) + " Offer a staff call back too.",
            })
            return
        messages = params.context.get_messages()
        if (caller_may_be_in_distress(any_user_text(messages)) and not session.crisis_help_prompted
                and not crisis_help_given(messages, clinic)):
            # Distress earlier in the call, and the caller has not been told where to get help:
            # refused once so the model gives the numbers (the safe goodbye repeats them).
            session.crisis_help_prompted = True
            logger.info(f"Call {session.call_id} tool end_call -> refused (help not yet given)")
            await params.result_callback({
                "ok": False, "error": "crisis_help_not_given",
                "message": "Earlier the caller said something suggesting they may harm "
                           "themselves. Before ending the call, " + crisis_help_text(clinic)
                           + " Offer a staff call back too. If they then say goodbye, call "
                           "end_call.",
            })
            return
        if caller_sounds_low(caller_words) and not session.low_mood_acknowledged:
            session.low_mood_acknowledged = True
            logger.info(f"Call {session.call_id} tool end_call -> refused (caller sounds low)")
            await params.result_callback({
                "ok": False, "error": "caller_sounds_low",
                "message": "The caller said they are feeling low. Do not end the call yet. "
                           "Respond kindly, ask if they are okay, and say: "
                           f"\"{gentle_goodbye(clinic).removesuffix(' Goodbye.')}\" Offer a "
                           "staff call back. If they then say goodbye, call end_call.",
            })
            return
        if not caller_is_done(caller_words):
            logger.info(f"Call {session.call_id} tool end_call -> refused (caller not done)")
            await params.result_callback({
                "ok": False, "error": "caller_not_done",
                "message": "The caller has not clearly said they are finished. Do not end the "
                           "call. Help with what they just said, or ask what else they need.",
            })
            return
        logger.info(f"Call {session.call_id} ended by the assistant")
        await params.result_callback({"ok": True},
                                     properties=FunctionCallResultProperties(run_llm=False))
        everything = any_user_text(params.context.get_messages())
        if caller_may_be_in_distress(everything):
            text = safe_goodbye(clinic)
        elif caller_sounds_low(everything):
            text = gentle_goodbye(clinic)
        else:
            text = GOODBYE
        goodbye = TTSSpeakFrame(text)
        goodbye.interruptible = False
        await params.pipeline_worker.queue_frames([goodbye, EndFrame()])

    # ---- write tools (never cancelled by an interruption) -------------------------------

    @tool_options(cancel_on_interruption=False)
    async def book_appointment(params: FunctionCallParams):
        await write(params, "book", service.book_appointment,
                    arg(params, "doctor_id"), arg(params, "start"))

    @tool_options(cancel_on_interruption=False)
    async def reschedule_appointment(params: FunctionCallParams):
        await write(params, "reschedule", service.reschedule_appointment,
                    session.verified_appointment_id, arg(params, "new_start"))

    @tool_options(cancel_on_interruption=False)
    async def cancel_appointment(params: FunctionCallParams):
        await write(params, "cancel", service.cancel_appointment, session.verified_appointment_id)

    return [
        FunctionSchema(
            name="search_doctors",
            description="Find doctors by name or specialty. Call with no arguments to list the "
                        "clinic's specialties.",
            properties={
                "name": {"type": "string", "description": "Doctor's name or part of it."},
                "specialty": {"type": "string", "description": "Specialty, e.g. Cardiology."},
            },
            required=[],
            handler=search_doctors,
        ),
        FunctionSchema(
            name="check_availability",
            description="Check a doctor's free appointment times on a date. Returns at most three "
                        "slots; if the requested time is taken, returns the nearest alternatives.",
            properties={
                "doctor_id": {"type": "string", "description": "doctor_id from search_doctors."},
                "date": {"type": "string", "description": "Date as YYYY-MM-DD, from the calendar "
                                                          "in your instructions."},
                "time": {"type": "string", "description": "Optional preferred time as HH:MM, 24-hour."},
            },
            required=["doctor_id", "date"],
            handler=check_availability,
        ),
        FunctionSchema(
            name="get_clinic_info",
            description="Clinic hours, location, contact, departments or appointment policies.",
            properties={
                "topic": {"type": "string",
                          "enum": ["hours", "location", "contact", "departments", "policies"]},
            },
            required=[],
            handler=get_clinic_info,
        ),
        FunctionSchema(
            name="propose_booking",
            description="Validate a new booking and get a readback and confirmation token. Does not "
                        "book. Call only after you have the doctor, time, patient name and phone.",
            properties={
                "doctor_id": {"type": "string", "description": "doctor_id from search_doctors."},
                "start": _ISO_START,
                "patient_name": {"type": "string", "description": "Patient's first and last name."},
                "phone": _PHONE,
            },
            required=["doctor_id", "start", "patient_name", "phone"],
            handler=propose_booking,
        ),
        FunctionSchema(
            name="book_appointment",
            description="Create the appointment. Only after the caller clearly said yes to the "
                        "readback from propose_booking. Use the same doctor_id and start.",
            properties={"token": _TOKEN, "doctor_id": {"type": "string"}, "start": _ISO_START},
            required=["token", "doctor_id", "start"],
            handler=book_appointment,
        ),
        FunctionSchema(
            name="get_appointment",
            description="Verify the caller and look up their appointment, using the confirmation "
                        "number and the phone number on file; the patient's name comes back in "
                        "the result. Required before sharing details, rescheduling or cancelling. "
                        "If the caller has not yet said both, do not call this: ask them for the "
                        "missing one first. Not needed for an appointment booked or verified "
                        "earlier in this call.",
            properties={
                "confirmation_code": {"type": "string",
                                      "description": "Confirmation number exactly as the caller "
                                                     "said it (e.g. \"four double d four h j\"); "
                                                     "the tool converts it."},
                "phone": _PHONE,
            },
            required=["confirmation_code", "phone"],
            handler=get_appointment,
        ),
        FunctionSchema(
            name="propose_reschedule",
            description="Validate moving the verified appointment to a new time (same doctor) and "
                        "get a readback and token. Does not change anything.",
            properties={"new_start": _ISO_START},
            required=["new_start"],
            handler=propose_reschedule,
        ),
        FunctionSchema(
            name="reschedule_appointment",
            description="Move the verified appointment. Only after the caller clearly said yes to "
                        "the readback from propose_reschedule. Use the same new_start.",
            properties={"token": _TOKEN, "new_start": _ISO_START},
            required=["token", "new_start"],
            handler=reschedule_appointment,
        ),
        FunctionSchema(
            name="propose_cancellation",
            description="Get a readback and token for cancelling the verified appointment. Does not "
                        "cancel.",
            properties={},
            required=[],
            handler=propose_cancellation,
        ),
        FunctionSchema(
            name="cancel_appointment",
            description="Cancel the verified appointment. Only after the caller clearly said yes to "
                        "the readback from propose_cancellation.",
            properties={"token": _TOKEN},
            required=["token"],
            handler=cancel_appointment,
        ),
        FunctionSchema(
            name="transfer_to_staff",
            description="Request a call back from clinic staff when the caller asks for a person or "
                        "you cannot help (e.g. test results, prescriptions, billing, another "
                        "person, booking for a child or another adult). No live transfer exists: "
                        "tell the caller staff will call them back.",
            properties={
                "reason": {"type": "string", "description": "Short reason for the call back."},
                "name": {"type": "string", "description": "Caller's name."},
                "phone": _PHONE,
            },
            required=["reason", "name", "phone"],
            handler=transfer_to_staff,
        ),
        FunctionSchema(
            name=END_CALL_TOOL,
            description="Say goodbye and hang up. Use only when the caller clearly says no to "
                        "needing anything else, or says goodbye. Never after a \"yes\", \"stop\", "
                        "\"wait\" or a new request. The goodbye is spoken for you. Refused if the "
                        "caller's last words are not a clear goodbye.",
            properties={},
            required=[],
            handler=end_call,
        ),
    ]
