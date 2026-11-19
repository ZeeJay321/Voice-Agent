import json
import threading

import pytest

from app import db
from app.appointment_service import (
    CODE_ALPHABET,
    ClosedHours,
    InvalidInput,
    PastDate,
    SlotUnavailable,
    TokenInvalid,
)
from tests.conftest import CALL_A, CALL_B, book


def appointment_count(db_path):
    conn = db.connect(db_path)
    n = conn.execute("SELECT COUNT(*) FROM appointments WHERE status = 'booked'").fetchone()[0]
    conn.close()
    return n


def test_successful_booking(service, db_path):
    before = appointment_count(db_path)
    proposal, result = book(service, CALL_A, "dr-rivera", "2026-11-16T09:00",
                            name="Alex Fakename", phone="(201) 555-0199")
    assert proposal["readback"] == (
        "Dr. Elena Rivera, Monday, November 16 at 9 AM, for Alex Fakename, "
        "phone number plus 1 2 0 1 5 5 5 0 1 9 9. Is that correct?"
    )
    code = result["confirmation_code"]
    assert len(code) == 6 and set(code) <= set(CODE_ALPHABET)
    assert result["spoken"] == "Monday, November 16 at 9 AM"
    assert appointment_count(db_path) == before + 1


def test_propose_does_not_write(service, db_path):
    before = appointment_count(db_path)
    service.propose_booking(CALL_A, "dr-rivera", "2026-11-16T09:00", "Alex Fakename", "2015550199")
    assert appointment_count(db_path) == before


@pytest.mark.parametrize("missing", ["doctor_id", "start", "patient_name", "phone"])
def test_missing_fields(service, missing):
    args = {"doctor_id": "dr-rivera", "start": "2026-11-16T09:00",
            "patient_name": "Alex Fakename", "phone": "2015550199"}
    args[missing] = None
    with pytest.raises(InvalidInput, match=missing):
        service.propose_booking(CALL_A, **args)


@pytest.mark.parametrize("name,phone", [("Alex", "2015550199"), ("Alex Fakename", "12345")])
def test_invalid_name_or_phone(service, name, phone):
    with pytest.raises(InvalidInput):
        service.propose_booking(CALL_A, "dr-rivera", "2026-11-16T09:00", name, phone)


def test_past_and_closed_times_rejected(service):
    with pytest.raises(PastDate):
        service.propose_booking(CALL_A, "dr-rivera", "2026-11-13T09:00", "Alex Fakename", "2015550199")
    with pytest.raises(ClosedHours):
        service.propose_booking(CALL_A, "dr-rivera", "2026-11-22T10:00", "Alex Fakename", "2015550199")


def test_time_doctor_does_not_work_is_unavailable(service):
    with pytest.raises(SlotUnavailable) as exc:
        service.propose_booking(CALL_A, "dr-rivera", "2026-11-17T09:00", "Alex Fakename", "2015550199")
    assert exc.value.details["alternatives"]


# ---- confirmation token rules ---------------------------------------------------------

def test_write_without_token_rejected(service, db_path):
    before = appointment_count(db_path)
    with pytest.raises(InvalidInput):
        service.book_appointment(CALL_A, None, "dr-rivera", "2026-11-16T09:00")
    with pytest.raises(TokenInvalid) as exc:
        service.book_appointment(CALL_A, "AAAAAA", "dr-rivera", "2026-11-16T09:00")
    assert exc.value.reason == "unknown"
    assert appointment_count(db_path) == before


def test_token_bound_to_call(service):
    proposal = service.propose_booking(CALL_A, "dr-rivera", "2026-11-16T09:00", "Alex Fakename", "2015550199")
    with pytest.raises(TokenInvalid) as exc:
        service.book_appointment(CALL_B, proposal["token"], "dr-rivera", "2026-11-16T09:00")
    assert exc.value.reason == "other_call"


def test_token_bound_to_arguments(service):
    proposal = service.propose_booking(CALL_A, "dr-rivera", "2026-11-16T09:00", "Alex Fakename", "2015550199")
    with pytest.raises(TokenInvalid) as exc:
        service.book_appointment(CALL_A, proposal["token"], "dr-rivera", "2026-11-16T09:30")
    assert exc.value.reason == "arguments_differ"
    with pytest.raises(TokenInvalid):
        service.book_appointment(CALL_A, proposal["token"], "dr-okafor", "2026-11-16T09:00")


def test_token_bound_to_operation(service):
    proposal = service.propose_booking(CALL_A, "dr-rivera", "2026-11-16T09:00", "Alex Fakename", "2015550199")
    with pytest.raises(TokenInvalid) as exc:
        service.cancel_appointment(CALL_A, proposal["token"], 1)
    assert exc.value.reason == "wrong_operation"


def test_token_expires(service, clock):
    proposal = service.propose_booking(CALL_A, "dr-rivera", "2026-11-16T09:00", "Alex Fakename", "2015550199")
    clock.advance(minutes=6)
    with pytest.raises(TokenInvalid) as exc:
        service.book_appointment(CALL_A, proposal["token"], "dr-rivera", "2026-11-16T09:00")
    assert exc.value.reason == "expired"


def test_reused_token_is_idempotent(service, db_path):
    proposal, first = book(service, CALL_A, "dr-rivera", "2026-11-16T09:00")
    count = appointment_count(db_path)
    again = service.book_appointment(CALL_A, proposal["token"], "dr-rivera", "2026-11-16T09:00")
    assert again["confirmation_code"] == first["confirmation_code"]
    assert again["already_completed"] is True
    assert appointment_count(db_path) == count


def test_reproposing_same_request_after_booking_never_double_books(service, db_path):
    _, first = book(service, CALL_A, "dr-rivera", "2026-11-16T09:00")
    count = appointment_count(db_path)
    # An LLM retry proposes the identical request again in the same call.
    proposal = service.propose_booking(CALL_A, "dr-rivera", "2026-11-16T09:00", "Alex Fakename", "201-555-0199")
    again = service.book_appointment(CALL_A, proposal["token"], "dr-rivera", "2026-11-16T09:00")
    assert again["confirmation_code"] == first["confirmation_code"]
    assert appointment_count(db_path) == count


def test_idempotency_key_is_unique_in_database(service, db_path):
    _, result = book(service, CALL_A, "dr-rivera", "2026-11-16T09:00")
    conn = db.connect(db_path)
    key = conn.execute("SELECT idempotency_key FROM appointments WHERE confirmation_code = ?",
                       (result["confirmation_code"],)).fetchone()[0]
    assert key.startswith(f"{CALL_A}:book:")
    import sqlite3
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO appointments (confirmation_code, doctor_id, patient_id, start_at, end_at, status, "
            "idempotency_key, created_at, updated_at) VALUES ('AAAAAA', 'dr-okafor', 1, '2026-11-17T08:00', "
            "'2026-11-17T08:30', 'booked', ?, 'x', 'x')", (key,))
    conn.close()


# ---- double booking -------------------------------------------------------------------

def test_double_booking_sequential(service):
    book(service, CALL_A, "dr-rivera", "2026-11-16T09:00")
    with pytest.raises(SlotUnavailable):
        service.propose_booking(CALL_B, "dr-rivera", "2026-11-16T09:00", "Sam Otherperson", "2015550188")


def test_double_booking_after_proposal(service):
    """Both callers got a token before either booked; only the first write succeeds."""
    p_a = service.propose_booking(CALL_A, "dr-rivera", "2026-11-16T09:00", "Alex Fakename", "2015550199")
    p_b = service.propose_booking(CALL_B, "dr-rivera", "2026-11-16T09:00", "Sam Otherperson", "2015550188")
    service.book_appointment(CALL_A, p_a["token"], "dr-rivera", "2026-11-16T09:00")
    with pytest.raises(SlotUnavailable) as exc:
        service.book_appointment(CALL_B, p_b["token"], "dr-rivera", "2026-11-16T09:00")
    assert exc.value.details["alternatives"]


def test_double_booking_concurrent(service, db_path):
    calls = [f"CA0000000000000000000000000000{i:04d}" for i in range(8)]
    proposals = [service.propose_booking(c, "dr-rivera", "2026-11-16T09:00", f"Caller Number{chr(65 + i)}",
                                         f"201555{1000 + i}") for i, c in enumerate(calls)]
    barrier = threading.Barrier(len(calls))
    outcomes = []

    def attempt(call_id, token):
        barrier.wait()
        try:
            service.book_appointment(call_id, token, "dr-rivera", "2026-11-16T09:00")
            outcomes.append("ok")
        except SlotUnavailable:
            outcomes.append("taken")

    threads = [threading.Thread(target=attempt, args=(c, p["token"])) for c, p in zip(calls, proposals)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(outcomes) == ["ok"] + ["taken"] * (len(calls) - 1)
    conn = db.connect(db_path)
    n = conn.execute("SELECT COUNT(*) FROM appointments WHERE doctor_id = 'dr-rivera' "
                     "AND start_at = '2026-11-16T09:00' AND status = 'booked'").fetchone()[0]
    conn.close()
    assert n == 1


def test_failed_write_leaves_token_unused(service, db_path):
    p_b = service.propose_booking(CALL_B, "dr-rivera", "2026-11-16T09:00", "Sam Otherperson", "2015550188")
    book(service, CALL_A, "dr-rivera", "2026-11-16T09:00")
    with pytest.raises(SlotUnavailable):
        service.book_appointment(CALL_B, p_b["token"], "dr-rivera", "2026-11-16T09:00")
    conn = db.connect(db_path)
    row = conn.execute("SELECT used_at FROM confirmation_tokens WHERE token = ?", (p_b["token"],)).fetchone()
    audit = conn.execute("SELECT outcome FROM audit_log WHERE call_id = ? AND operation = 'book_appointment'",
                         (CALL_B,)).fetchall()
    conn.close()
    assert row["used_at"] is None
    assert [r["outcome"] for r in audit] == ["slot_unavailable"]
