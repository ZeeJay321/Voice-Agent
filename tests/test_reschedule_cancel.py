import pytest

from app import db
from app.appointment_service import InvalidInput, SlotUnavailable, TokenInvalid
from tests.conftest import CALL_A, CALL_B, book, verified_id


def appointment(db_path, appointment_id):
    conn = db.connect(db_path)
    row = conn.execute("SELECT * FROM appointments WHERE id = ?", (appointment_id,)).fetchone()
    conn.close()
    return row


def test_reschedule_moves_slot_atomically(service, db_path):
    appt_id = verified_id(service)
    old_start = appointment(db_path, appt_id)["start_at"]
    proposal = service.propose_reschedule(CALL_A, appt_id, "2026-11-18T09:00")
    assert "to Wednesday, November 18 at 9 AM" in proposal["readback"]
    assert proposal["readback"].endswith("Is that correct?")
    assert appointment(db_path, appt_id)["start_at"] == old_start  # proposal does not write

    result = service.reschedule_appointment(CALL_A, proposal["token"], appt_id, "2026-11-18T09:00")

    assert result["spoken"] == "Wednesday, November 18 at 9 AM"
    row = appointment(db_path, appt_id)
    assert row["start_at"] == "2026-11-18T09:00" and row["status"] == "booked"
    assert row["confirmation_code"] == result["confirmation_code"]
    # Old slot released, new slot taken.
    old_day, old_time = old_start.split("T")
    assert service.check_availability(CALL_A, "dr-rivera", old_day, old_time)["available"] is True
    assert service.check_availability(CALL_A, "dr-rivera", "2026-11-18", "09:00")["available"] is False


def test_reschedule_conflict_changes_nothing(service, db_path):
    appt_id = verified_id(service)
    old_start = appointment(db_path, appt_id)["start_at"]
    proposal = service.propose_reschedule(CALL_A, appt_id, "2026-11-18T09:00")
    book(service, CALL_B, "dr-rivera", "2026-11-18T09:00")  # someone else takes the slot first

    with pytest.raises(SlotUnavailable):
        service.reschedule_appointment(CALL_A, proposal["token"], appt_id, "2026-11-18T09:00")

    assert appointment(db_path, appt_id)["start_at"] == old_start  # old slot still held


def test_reschedule_requires_matching_token(service):
    appt_id = verified_id(service)
    proposal = service.propose_reschedule(CALL_A, appt_id, "2026-11-18T09:00")
    with pytest.raises(TokenInvalid):
        service.reschedule_appointment(CALL_A, proposal["token"], appt_id, "2026-11-18T09:30")
    with pytest.raises(TokenInvalid):
        service.reschedule_appointment(CALL_B, proposal["token"], appt_id, "2026-11-18T09:00")


def test_reschedule_to_same_time_rejected(service, db_path):
    appt_id = verified_id(service)
    with pytest.raises(InvalidInput):
        service.propose_reschedule(CALL_A, appt_id, appointment(db_path, appt_id)["start_at"])


def test_cancel_requires_token_and_confirms(service, db_path):
    appt_id = verified_id(service)
    with pytest.raises(TokenInvalid):
        service.cancel_appointment(CALL_A, "AAAAAA", appt_id)
    assert appointment(db_path, appt_id)["status"] == "booked"

    proposal = service.propose_cancellation(CALL_A, appt_id)
    assert proposal["readback"].startswith("I'll cancel your appointment with Dr. Elena Rivera on ")
    assert proposal["readback"].endswith("Is that correct?")
    result = service.cancel_appointment(CALL_A, proposal["token"], appt_id)

    assert result["cancelled"] is True
    assert appointment(db_path, appt_id)["status"] == "cancelled"
    again = service.cancel_appointment(CALL_A, proposal["token"], appt_id)
    assert again["already_completed"] is True


def test_lookup_after_cancel_and_no_further_changes(service):
    appt_id = verified_id(service)
    proposal = service.propose_cancellation(CALL_A, appt_id)
    service.cancel_appointment(CALL_A, proposal["token"], appt_id)

    details = service.verify_identity(CALL_B, "K7RT4M", "+12015550101")
    assert details["status"] == "cancelled"
    with pytest.raises(InvalidInput, match="already cancelled"):
        service.propose_reschedule(CALL_B, appt_id, "2026-11-18T09:00")


def test_cancelled_slot_can_be_booked_again(service):
    appt_id = verified_id(service)
    details = service.verify_identity(CALL_A, "K7RT4M", "+12015550101")
    proposal = service.propose_cancellation(CALL_A, appt_id)
    service.cancel_appointment(CALL_A, proposal["token"], appt_id)
    day, hhmm = details["start"].split("T")
    assert service.check_availability(CALL_B, "dr-rivera", day, hhmm)["available"] is True
    book(service, CALL_B, "dr-rivera", details["start"])


def test_callback_request_recorded(service, db_path):
    result = service.record_callback(CALL_A, "Alex Fakename", "201-555-0199", "Billing question")
    assert result == {"transferred": False, "callback_recorded": True}
    conn = db.connect(db_path)
    row = conn.execute("SELECT * FROM callback_requests").fetchone()
    conn.close()
    assert row["phone"] == "+12015550199" and row["reason"] == "Billing question"
    with pytest.raises(InvalidInput):
        service.record_callback(CALL_A, "Alex Fakename", None, "Billing question")


def test_reproposing_completed_reschedule_is_idempotent(service, db_path):
    appt_id = verified_id(service)
    proposal = service.propose_reschedule(CALL_A, appt_id, "2026-11-18T09:00")
    service.reschedule_appointment(CALL_A, proposal["token"], appt_id, "2026-11-18T09:00")
    retry = service.propose_reschedule(CALL_A, appt_id, "2026-11-18T09:00")
    assert retry["already_completed"] is True
    again = service.reschedule_appointment(CALL_A, retry["token"], appt_id, "2026-11-18T09:00")
    assert again["already_completed"] is True
    assert appointment(db_path, appt_id)["start_at"] == "2026-11-18T09:00"
