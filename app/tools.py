"""LLM tools for the clinic receptionist: OpenAI function schemas and their handlers.

Handlers call ``AppointmentService`` in a worker thread (``asyncio.to_thread``) so SQLite never
blocks the event loop, and return short dicts the LLM can speak from.

Safety rules enforced here (the service enforces the rest):
- Patient and appointment context comes from the per-call ``CallSession``, set only by a
  successful ``get_appointment`` verification. No tool accepts an appointment or patient id.
- No tool has a "confirmed" flag. Writes need the token from the matching ``propose_*`` tool.
- Write tools use ``cancel_on_interruption=False``: a caller talking over the bot never
  cancels a write that has started; Pipecat delivers the result on the next turn.
"""

import asyncio
import re
from dataclasses import dataclass

from loguru import logger
from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import EndFrame, FunctionCallResultProperties, TTSSpeakFrame
from pipecat.services.llm_service import FunctionCallParams

from app.appointment_service import AppointmentError, AppointmentService

WRITE_TOOLS = frozenset({"book_appointment", "reschedule_appointment", "cancel_appointment"})
END_CALL_TOOL = "end_call"
GOODBYE = "Thank you for calling. Have a great day. Goodbye."
# Used instead when the caller said anything suggesting self-harm earlier in the call.
SAFE_GOODBYE = ("Please call 911 or 988 right now. You don't have to go through this alone. "
                "Goodbye.")
# Used when the caller mentioned feeling low (but nothing suggesting danger).
GENTLE_GOODBYE = ("Take care of yourself. If you ever want to talk to someone, you can call or "
                  "text 988. Goodbye.")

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


def build_tools(service: AppointmentService, session: CallSession) -> list[FunctionSchema]:
    """Create the tool schemas for one call, with handlers bound to that call's session."""

    async def run(params: FunctionCallParams, fn, *args, on_success=None) -> None:
        try:
            result = await asyncio.to_thread(fn, session.call_id, *args)
            if on_success is not None:
                result = on_success(result)
            reply = {"ok": True, **result}
        except AppointmentError as e:
            reply = e.as_result()
        except Exception as e:  # never log arguments: they can contain names and phone numbers
            logger.error(f"Tool {params.function_name} failed: {type(e).__name__}")
            reply = {"ok": False, "error": "internal_error",
                     "message": "Sorry, something went wrong on my side."}
        # Tool name and outcome only: arguments can contain names and phone numbers.
        logger.info(f"Call {session.call_id} tool {params.function_name} -> "
                    f"{'ok' if reply.get('ok') else reply.get('error')}")
        await params.result_callback(reply)

    def arg(params: FunctionCallParams, name: str):
        return params.arguments.get(name)

    # ---- read tools (cancelled on interruption, the default) ----------------------------

    async def search_doctors(params: FunctionCallParams):
        await run(params, service.search_doctors, arg(params, "name"), arg(params, "specialty"))

    async def check_availability(params: FunctionCallParams):
        await run(params, service.check_availability, arg(params, "doctor_id"),
                  arg(params, "date"), arg(params, "time"))

    async def get_clinic_info(params: FunctionCallParams):
        await run(params, service.get_clinic_info, arg(params, "topic"))

    async def get_appointment(params: FunctionCallParams):
        session.verified_appointment_id = None  # a new lookup replaces any earlier one

        def keep_id(result: dict) -> dict:
            session.verified_appointment_id = result.pop("appointment_id")
            return result

        await run(params, service.verify_identity, arg(params, "confirmation_code"),
                  arg(params, "phone"), on_success=keep_id)

    def with_note(result: dict) -> dict:
        return result if result.get("already_completed") else {**result, "next_step": _CONFIRM_NOTE}

    async def propose_booking(params: FunctionCallParams):
        await run(params, service.propose_booking, arg(params, "doctor_id"), arg(params, "start"),
                  arg(params, "patient_name"), arg(params, "phone"), on_success=with_note)

    async def propose_reschedule(params: FunctionCallParams):
        await run(params, service.propose_reschedule, session.verified_appointment_id,
                  arg(params, "new_start"), on_success=with_note)

    async def propose_cancellation(params: FunctionCallParams):
        await run(params, service.propose_cancellation, session.verified_appointment_id,
                  on_success=with_note)

    async def transfer_to_staff(params: FunctionCallParams):
        await run(params, service.record_callback, arg(params, "name"), arg(params, "phone"),
                  arg(params, "reason"))

    async def end_call(params: FunctionCallParams):
        # The goodbye is spoken by code, not the model, and the LLM is not run again, so nothing
        # follows it. Both frames are uninterruptible so the caller talking over the goodbye
        # cannot drop it or the hang-up. EndFrame lets queued audio finish, then the telephony
        # serializer hangs up (a browser session just closes).
        caller_words = last_user_text(params.context.get_messages())
        if caller_may_be_in_distress(caller_words):
            logger.info(f"Call {session.call_id} tool end_call -> refused (possible distress)")
            await params.result_callback({
                "ok": False, "error": "caller_may_be_in_distress",
                "message": "The caller's words suggest they may be in danger. Do not end the call. "
                           "Gently ask if they are safe. If they might harm themselves, tell them "
                           "to call or text 988 (US) or their local emergency number now, and "
                           "offer a staff call back.",
            })
            return
        if caller_sounds_low(caller_words) and not session.low_mood_acknowledged:
            session.low_mood_acknowledged = True
            logger.info(f"Call {session.call_id} tool end_call -> refused (caller sounds low)")
            await params.result_callback({
                "ok": False, "error": "caller_sounds_low",
                "message": "The caller said they are feeling low. Do not end the call yet. "
                           "Respond kindly, ask if they are okay, mention they can call or text "
                           "988 any time to talk, and offer a staff call back. If they then say "
                           "goodbye, call end_call.",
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
            text = SAFE_GOODBYE
        elif caller_sounds_low(everything):
            text = GENTLE_GOODBYE
        else:
            text = GOODBYE
        goodbye = TTSSpeakFrame(text)
        goodbye.interruptible = False
        await params.pipeline_worker.queue_frames([goodbye, EndFrame()])

    # ---- write tools (never cancelled by an interruption) -------------------------------

    @tool_options(cancel_on_interruption=False)
    async def book_appointment(params: FunctionCallParams):
        await run(params, service.book_appointment, arg(params, "token"),
                  arg(params, "doctor_id"), arg(params, "start"))

    @tool_options(cancel_on_interruption=False)
    async def reschedule_appointment(params: FunctionCallParams):
        await run(params, service.reschedule_appointment, arg(params, "token"),
                  session.verified_appointment_id, arg(params, "new_start"))

    @tool_options(cancel_on_interruption=False)
    async def cancel_appointment(params: FunctionCallParams):
        await run(params, service.cancel_appointment, arg(params, "token"),
                  session.verified_appointment_id)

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
            description="Verify the caller and look up their appointment. Needs the confirmation "
                        "number and the phone number on file; the patient's name comes back in "
                        "the result. Required before sharing details, rescheduling or cancelling. "
                        "Call only after the caller has given both; never call it with missing values.",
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
                        "you cannot help. No live transfer exists: tell the caller staff will call "
                        "them back.",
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
