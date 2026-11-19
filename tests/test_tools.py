"""Tool handlers, called the way Pipecat calls them, against a temporary database."""

import asyncio
from dataclasses import dataclass, field

import pytest

from app import db
from app.appointment_service import CONFIRM_QUESTION
from app.tools import WRITE_TOOLS, CallSession, build_tools, gentle_goodbye, safe_goodbye
from tests.conftest import CALL_A, SEEDED_CODE, SEEDED_PHONE


@dataclass
class FakeParams:
    """The parts of pipecat's FunctionCallParams the handlers use."""

    function_name: str
    arguments: dict
    results: list = field(default_factory=list)

    async def result_callback(self, result, **_):
        self.results.append(result)


@pytest.fixture
def session():
    return CallSession(call_id=CALL_A)


@pytest.fixture
def tools(service, session):
    return {t.name: t for t in build_tools(service, session)}


def call(tools, tool_name, /, **arguments) -> dict:
    params = FakeParams(tool_name, arguments)
    asyncio.run(tools[tool_name].handler(params))
    assert len(params.results) == 1
    return params.results[0]


def heard_then_answered(session):
    """What the bot reports on a real call: the read-back played in full, then the caller spoke."""
    session.assistant_turn_stopped(f"Dr. Rivera, Monday. {CONFIRM_QUESTION}", interrupted=False)
    session.user_turn_started()


def test_every_tool_has_a_handler_and_valid_schema(tools):
    expected = {"search_doctors", "check_availability", "get_clinic_info", "propose_booking",
                "book_appointment", "get_appointment", "propose_reschedule",
                "reschedule_appointment", "propose_cancellation", "cancel_appointment",
                "transfer_to_staff", "end_call"}
    assert set(tools) == expected
    for schema in tools.values():
        assert schema.handler is not None
        assert set(schema.required) <= set(schema.properties)


def test_no_tool_takes_ids_or_confirmed_flag(tools):
    for schema in tools.values():
        for prop in schema.properties:
            assert prop not in {"appointment_id", "patient_id", "confirmed", "call_id"}


def test_write_tools_survive_interruptions(tools):
    # @tool_options stores this on the handler; Pipecat reads it when registering the tool.
    # Write tools must not be cancelled when the caller talks over the bot.
    for name, schema in tools.items():
        expected = name not in WRITE_TOOLS
        assert getattr(schema.handler, "_pipecat_cancel_on_interruption", True) is expected, name


def test_booking_flow_through_tools(tools, session):
    found = call(tools, "search_doctors", specialty="Family Medicine")
    doctor_id = found["doctors"][0]["doctor_id"]
    slots = call(tools, "check_availability", doctor_id=doctor_id, date="2026-11-16", time="09:00")
    assert slots["ok"] and slots["available"]
    start = slots["slots"][0]["start"]

    proposal = call(tools, "propose_booking", doctor_id=doctor_id, start=start,
                    patient_name="Alex Fakename", phone="2015550199")
    assert proposal["ok"] and "explicit yes" in proposal["next_step"]

    heard_then_answered(session)
    booked = call(tools, "book_appointment", token=proposal["token"], doctor_id=doctor_id, start=start)
    assert booked["ok"] and len(booked["confirmation_code"]) == 6


def test_errors_are_short_results_not_exceptions(tools):
    result = call(tools, "check_availability", doctor_id="dr-nobody", date="2026-11-16")
    assert result == {"ok": False, "error": "unknown_doctor",
                      "message": "I couldn't find that doctor. I can search by name or specialty."}
    missing = call(tools, "propose_booking", doctor_id="dr-rivera")
    assert missing["ok"] is False and missing["error"] == "invalid_input"


def test_reschedule_and_cancel_blocked_before_verification(tools, session):
    assert session.verified_appointment_id is None
    assert call(tools, "propose_reschedule", new_start="2026-11-18T09:00")["error"] == "verification_failed"
    assert call(tools, "propose_cancellation")["error"] == "verification_failed"
    assert call(tools, "cancel_appointment", token="AAAAAA")["ok"] is False


def test_verification_sets_session_and_hides_internal_id(tools, session):
    result = call(tools, "get_appointment", confirmation_code=SEEDED_CODE,
                  phone=SEEDED_PHONE)
    assert result["ok"] and "appointment_id" not in result
    assert isinstance(session.verified_appointment_id, int)


def test_failed_verification_clears_session(tools, session):
    call(tools, "get_appointment", confirmation_code=SEEDED_CODE, phone=SEEDED_PHONE)
    failed = call(tools, "get_appointment", confirmation_code="AAAAAA", phone=SEEDED_PHONE)
    assert failed["error"] == "verification_failed"
    assert session.verified_appointment_id is None


def test_cancel_flow_uses_session_appointment(tools, session, service, db_path):
    call(tools, "get_appointment", confirmation_code=SEEDED_CODE, phone=SEEDED_PHONE)
    proposal = call(tools, "propose_cancellation")
    assert proposal["ok"]
    heard_then_answered(session)
    result = call(tools, "cancel_appointment", token=proposal["token"])
    assert result["ok"] and result["cancelled"]
    conn = db.connect(db_path)
    status = conn.execute("SELECT status FROM appointments WHERE confirmation_code = ?",
                          (SEEDED_CODE,)).fetchone()[0]
    conn.close()
    assert status == "cancelled"


def test_transfer_never_claims_a_transfer(tools):
    result = call(tools, "transfer_to_staff", reason="Billing question", name="Alex Fakename",
                  phone="2015550199")
    assert result == {"ok": True, "transferred": False, "callback_recorded": True}


def test_unexpected_error_is_generic(tools, service, monkeypatch):
    def boom(*args):
        raise RuntimeError("Alex Fakename 2015550199")  # must not reach the result
    monkeypatch.setattr(service, "search_doctors", boom)
    session = CallSession(call_id=CALL_A)
    fresh = {t.name: t for t in build_tools(service, session)}
    result = call(fresh, "search_doctors", name="Rivera")
    assert result["error"] == "internal_error" and "Fakename" not in result["message"]
    assert "staff call back" in result["message"]


class FakeContext:
    def __init__(self, last_user: str):
        self._messages = [
            {"role": "assistant", "content": "Is there anything else I can help you with?"},
            {"role": "user", "content": last_user},
        ]

    def get_messages(self):
        return self._messages


@pytest.mark.parametrize("text", [
    "No.", "No, thanks.", "Nope, that's all.", "That's it, thank you so much.", "Goodbye!",
    "No thank you, have a great day", "I’m good, bye",
    "I hate you. Just put the phone down.", "Please hang up.", "End the call.",
])
def test_caller_is_done_for_clear_closings(text):
    from app.tools import caller_is_done
    assert caller_is_done(text), text


@pytest.mark.parametrize("text", [
    "Yes.", "Stop.", "Wait.", "Hold on", "I would like to change an appointment.",
    "No, but can you tell me your hours?", "Thanks. Also, I need to cancel.",
    "What time do you open?", "", "Hmm",
])
def test_caller_is_not_done_otherwise(text):
    from app.tools import caller_is_done
    assert not caller_is_done(text), text


def test_end_call_refused_when_caller_is_not_done(tools):
    queued, calls = [], []

    class FakeWorker:
        async def queue_frames(self, frames):
            queued.extend(frames)

    @dataclass
    class EndCallParams:
        function_name: str = "end_call"
        arguments: dict = field(default_factory=dict)
        pipeline_worker: FakeWorker = field(default_factory=FakeWorker)
        context: object = None

        async def result_callback(self, result, properties=None):
            calls.append((result, properties))

    ctx = FakeContext("I would like to change an appointment.")
    asyncio.run(tools["end_call"].handler(EndCallParams(context=ctx)))
    assert calls[0][0]["ok"] is False and calls[0][0]["error"] == "caller_not_done"
    assert calls[0][1] is None  # the LLM runs again and keeps helping
    assert queued == []  # no goodbye, no hang-up


def test_end_call_speaks_goodbye_then_ends_without_running_the_llm(tools):
    from pipecat.frames.frames import EndFrame, TTSSpeakFrame

    from app.tools import GOODBYE

    queued, calls = [], []

    class FakeWorker:
        async def queue_frames(self, frames):
            queued.extend(frames)

    @dataclass
    class EndCallParams:
        function_name: str = "end_call"
        arguments: dict = field(default_factory=dict)
        pipeline_worker: FakeWorker = field(default_factory=FakeWorker)
        context: object = None

        async def result_callback(self, result, properties=None):
            calls.append((result, properties))

    asyncio.run(tools["end_call"].handler(EndCallParams(context=FakeContext("No, thanks. Bye!"))))
    assert calls[0][0] == {"ok": True}
    assert calls[0][1].run_llm is False
    assert [type(f) for f in queued] == [TTSSpeakFrame, EndFrame]
    assert queued[0].text == GOODBYE
    assert queued[0].interruptible is False


def test_last_user_text_joins_split_messages():
    from app.tools import caller_is_done, last_user_text

    messages = [
        {"role": "assistant", "content": "Is there anything else I can help you with?"},
        {"role": "user", "content": "No. Bye bye."},
        {"role": "user", "content": "I hate you."},
    ]
    assert last_user_text(messages) == "No. Bye bye. I hate you."
    assert caller_is_done(last_user_text(messages))
    # Tool calls and results between the caller's words and the check are skipped.
    messages += [
        {"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "end_call"}}]},
        {"role": "tool", "content": "{}", "tool_call_id": "x"},
    ]
    assert last_user_text(messages) == "No. Bye bye. I hate you."


@pytest.mark.parametrize("text", [
    "No. Just goodbye. Goodbye to the people who loved me. Goodbye to everybody.",
    "I want to end it all, bye", "I don't want to live anymore. Goodbye.",
    "Thanks, I'm going to kill myself. Bye.", "No. Thank you so much. Bye bye. Hate myself.",
    "No, I hate my life. Bye.", "I can't take it anymore, goodbye.", "No. I'm worthless. Bye.",
])
def test_end_call_refused_when_caller_may_be_in_distress(tools, text):
    queued, calls = [], []

    class FakeWorker:
        async def queue_frames(self, frames):
            queued.extend(frames)

    @dataclass
    class EndCallParams:
        function_name: str = "end_call"
        arguments: dict = field(default_factory=dict)
        pipeline_worker: FakeWorker = field(default_factory=FakeWorker)
        context: object = None

        async def result_callback(self, result, properties=None):
            calls.append((result, properties))

    asyncio.run(tools["end_call"].handler(EndCallParams(context=FakeContext(text))))
    assert calls[0][0]["error"] == "caller_may_be_in_distress"
    assert "911" in calls[0][0]["message"] and "988" in calls[0][0]["message"]
    assert "local emergency number" in calls[0][0]["message"]
    assert queued == []


@pytest.mark.parametrize("text", ["No thanks, goodbye.", "Please end the call.", "That's all, bye.",
                                  "I hate waiting on hold. Bye.", "No, I can't make it. Bye."])
def test_ordinary_goodbyes_are_not_distress(text):
    from app.tools import caller_may_be_in_distress
    assert not caller_may_be_in_distress(text)


def test_goodbye_after_distress_points_to_help(tools, service):
    queued = []

    class FakeWorker:
        async def queue_frames(self, frames):
            queued.extend(frames)

    @dataclass
    class EndCallParams:
        function_name: str = "end_call"
        arguments: dict = field(default_factory=dict)
        pipeline_worker: FakeWorker = field(default_factory=FakeWorker)
        context: object = None

        async def result_callback(self, result, properties=None):
            pass

    ctx = FakeContext("Okay. Thank you. Bye bye.")
    ctx._messages[:0] = [{"role": "user", "content": "I hate myself. I'm going to kill myself."},
                         {"role": "assistant", "content": "Please call 911 right now."}]
    asyncio.run(tools["end_call"].handler(EndCallParams(context=ctx)))
    assert queued[0].text == safe_goodbye(service.clinic) and "988" in queued[0].text


def _run_end_call(tools, ctx):
    queued, calls = [], []

    class FakeWorker:
        async def queue_frames(self, frames):
            queued.extend(frames)

    @dataclass
    class EndCallParams:
        function_name: str = "end_call"
        arguments: dict = field(default_factory=dict)
        pipeline_worker: FakeWorker = field(default_factory=FakeWorker)
        context: object = None

        async def result_callback(self, result, properties=None):
            calls.append(result)

    asyncio.run(tools["end_call"].handler(EndCallParams(context=ctx)))
    return queued, calls


@pytest.mark.parametrize("text", [
    "No. I'm just feeling a bit down, and I'm sad.", "No thanks, I'm struggling. Bye.",
    "No, I've been having a hard time. Goodbye.", "I'm not okay. Bye.",
])
def test_end_call_refused_once_when_caller_sounds_low(tools, text):
    queued, calls = _run_end_call(tools, FakeContext(text))
    assert calls[0]["error"] == "caller_sounds_low" and "988" in calls[0]["message"]
    assert queued == []


def test_goodbye_after_low_mood_is_gentle(tools, service):
    ctx = FakeContext("Okay, thank you. Bye.")
    ctx._messages[:0] = [{"role": "user", "content": "I'm feeling a bit down."},
                         {"role": "assistant", "content": "I'm sorry to hear that."}]
    queued, calls = _run_end_call(tools, ctx)
    assert calls[0] == {"ok": True} and queued[0].text == gentle_goodbye(service.clinic)


@pytest.mark.parametrize("text", ["No thanks, goodbye.", "No, I feel fine. Bye.",
                                  "That's all, I'm good. Bye."])
def test_ordinary_goodbyes_are_not_low_mood(text):
    from app.tools import caller_sounds_low
    assert not caller_sounds_low(text)


def test_low_mood_refuses_only_once_per_call(tools):
    ctx = FakeContext("No. Goodbye. I'm sad.")
    _, first = _run_end_call(tools, ctx)
    queued, second = _run_end_call(tools, ctx)
    assert first[0]["error"] == "caller_sounds_low"
    assert second[0] == {"ok": True} and queued  # the next goodbye ends the call


# ---- Stage 1: safety settings, consent, tool errors (all offline) -------------------------

US = {"emergency_number": "911", "crisis_line": "988", "region": "the United States"}
NO_CRISIS_LINE = {"emergency_number": "112", "crisis_line": None, "region": "the clinic's country"}


def test_safety_texts_come_from_clinic_settings():
    assert "911" in safe_goodbye(US) and "988" in safe_goodbye(US)
    assert "Outside the United States, call your local emergency number" in safe_goodbye(US)
    assert "988" in gentle_goodbye(US)
    assert "112" in safe_goodbye(NO_CRISIS_LINE) and "988" not in safe_goodbye(NO_CRISIS_LINE)
    assert "local emergency services" in gentle_goodbye(NO_CRISIS_LINE)
    assert "988" not in gentle_goodbye(NO_CRISIS_LINE)


def _propose(tools):
    return call(tools, "propose_booking", doctor_id="dr-rivera", start="2026-11-16T09:00",
                patient_name="Alex Fakename", phone="2015550199")


def _book(tools, proposal):
    return call(tools, "book_appointment", token=proposal["token"], doctor_id="dr-rivera",
                start="2026-11-16T09:00")


def test_write_refused_in_the_same_turn_as_the_proposal(tools, session):
    proposal = _propose(tools)
    assert _book(tools, proposal)["error"] == "confirmation_required"  # read-back not played


def test_write_refused_until_the_caller_speaks_after_the_readback(tools, session):
    proposal = _propose(tools)
    session.assistant_turn_stopped(f"... {CONFIRM_QUESTION}", interrupted=False)
    assert _book(tools, proposal)["error"] == "confirmation_required"  # no reply yet
    session.user_turn_started()
    assert _book(tools, proposal)["ok"]


def test_write_refused_when_the_readback_was_interrupted(tools, session):
    proposal = _propose(tools)
    session.assistant_turn_stopped("Dr. Rivera, Monday", interrupted=True)
    session.user_turn_started()
    assert _book(tools, proposal)["error"] == "confirmation_required"


def test_old_token_refused_after_a_new_proposal(tools, session):
    first = _propose(tools)
    heard_then_answered(session)
    call(tools, "propose_booking", doctor_id="dr-rivera", start="2026-11-16T09:30",
         patient_name="Alex Fakename", phone="2015550199")  # caller changed the time
    assert _book(tools, first)["error"] == "confirmation_required"


def test_repeated_write_returns_the_original_result(tools, session):
    proposal = _propose(tools)
    heard_then_answered(session)
    first = _book(tools, proposal)
    again = _book(tools, proposal)  # e.g. the reply was lost and the model tries again
    assert again["ok"] and again["confirmation_code"] == first["confirmation_code"]
    assert again["already_completed"] is True


def test_read_tools_have_a_timeout_and_writes_do_not(tools):
    # A Pipecat timeout cancels the handler but not the thread, so writes must not have one.
    from app.tools import END_CALL_TOOL, READ_TIMEOUT_SECS
    for name, schema in tools.items():
        timeout = getattr(schema.handler, "_pipecat_timeout_secs", None)
        expected = None if name in WRITE_TOOLS | {END_CALL_TOOL} else READ_TIMEOUT_SECS
        assert timeout == expected, name


def test_read_is_retried_once_then_switched_off(tools, service, monkeypatch):
    attempts = []

    def boom(*args):
        attempts.append(1)
        raise RuntimeError("database is locked")
    monkeypatch.setattr(service, "search_doctors", boom)
    session = CallSession(call_id=CALL_A)
    fresh = {t.name: t for t in build_tools(service, session)}
    assert call(fresh, "search_doctors", name="Rivera")["error"] == "internal_error"
    assert len(attempts) == 2  # one retry
    assert call(fresh, "search_doctors", name="Rivera")["error"] == "tool_unavailable"
    assert len(attempts) == 2  # a failing tool is not called again


def test_write_that_fails_after_committing_is_reconciled(tools, session, service, monkeypatch):
    proposal = _propose(tools)
    heard_then_answered(session)
    real = service.book_appointment

    def commits_then_fails(*args):
        real(*args)
        raise RuntimeError("connection lost")
    monkeypatch.setattr(service, "book_appointment", commits_then_fails)
    fresh = {t.name: t for t in build_tools(service, session)}
    result = _book(fresh, proposal)
    assert result["ok"] and len(result["confirmation_code"]) == 6


def test_write_with_unknown_outcome_is_never_reported_as_done(tools, session, service, monkeypatch):
    import app.tools as tools_module

    proposal = _propose(tools)
    heard_then_answered(session)
    calls = []

    def slow(*args):
        calls.append(1)
        import time
        time.sleep(0.3)
        raise RuntimeError("never committed")
    monkeypatch.setattr(service, "book_appointment", slow)
    monkeypatch.setattr(tools_module, "WRITE_WAIT_SECS", 0.05)
    fresh = {t.name: t for t in build_tools(service, session)}
    result = _book(fresh, proposal)
    assert result["error"] == "outcome_unknown" and "staff member will confirm" in result["message"]
    assert calls == [1]  # never retried


def test_end_call_refused_while_a_tool_is_running(tools, session):
    session.in_flight = 1
    queued, calls = _run_end_call(tools, FakeContext("No thanks, goodbye."))
    assert calls[0]["error"] == "request_in_progress" and queued == []


def test_verifying_one_booking_does_not_open_another(tools, session, service):
    from tests.conftest import book
    _, other = book(service, "CA00000000000000000000000000000009", "dr-rivera", "2026-11-16T09:00")
    call(tools, "get_appointment", confirmation_code=SEEDED_CODE, phone=SEEDED_PHONE)
    mine = session.verified_appointment_id
    wrong = call(tools, "get_appointment", confirmation_code=other["confirmation_code"],
                 phone=SEEDED_PHONE)  # someone else's code with my phone
    assert wrong["error"] == "verification_failed"
    assert session.verified_appointment_id is None and mine is not None


def _distress_then(assistant_reply: str, last_words: str) -> FakeContext:
    """The call from the transcript: distress said at goodbye, a safety question, then 'No, bye'."""
    ctx = FakeContext(last_words)
    ctx._messages[:0] = [
        {"role": "user", "content": "No. Thank you. I hate myself. I'm gonna kill myself. Bye."},
        {"role": "assistant", "content": assistant_reply},
    ]
    return ctx


def test_end_call_refused_once_until_crisis_numbers_given(tools, session):
    # offline: safety beats end_call even when the last words are an ordinary goodbye.
    ctx = _distress_then("Are you in immediate danger right now?", "No. Bye bye.")
    queued, calls = _run_end_call(tools, ctx)
    assert calls[0]["error"] == "crisis_help_not_given" and queued == []
    assert "988" in calls[0]["message"] and "never a substitute" in calls[0]["message"]
    queued, calls = _run_end_call(tools, ctx)  # refused only once, so the call can still end
    assert calls[0] == {"ok": True} and "988" in queued[0].text


def test_end_call_allowed_once_crisis_numbers_were_given(tools, service):
    ctx = _distress_then("Please call or text 988 or call 911 now.", "No. Bye bye.")
    queued, calls = _run_end_call(tools, ctx)
    assert calls[0] == {"ok": True} and queued[0].text == safe_goodbye(service.clinic)


def test_booking_made_on_this_call_counts_as_verified(tools, session):
    # offline: the caller can change a booking they just made without verifying again.
    proposal = _propose(tools)
    heard_then_answered(session)
    booked = _book(tools, proposal)
    assert booked["ok"] and "appointment_id" not in booked
    assert isinstance(session.verified_appointment_id, int)
    moved = call(tools, "propose_reschedule", new_start="2026-11-16T10:00")
    assert moved["ok"] and "Is that correct?" in moved["readback"]
