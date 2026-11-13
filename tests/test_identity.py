import pytest

from app.appointment_service import IdentityFailed, IdentityLocked, InvalidInput
from tests.conftest import CALL_A, CALL_B, SEEDED_CODE, SEEDED_NAME, SEEDED_PHONE


def test_successful_verification_returns_details(service):
    result = service.verify_identity(CALL_A, "k7r-t4m", "jane testpatient", "(555) 000-0001")
    assert result["confirmation_code"] == SEEDED_CODE
    assert result["doctor"] == "Dr. Elena Rivera" and result["status"] == "booked"
    assert isinstance(result["appointment_id"], int)


@pytest.mark.parametrize("code,name,phone", [
    ("AAAAAA", SEEDED_NAME, SEEDED_PHONE),        # wrong code
    (SEEDED_CODE, "John Testpatient", SEEDED_PHONE),  # wrong name
    (SEEDED_CODE, SEEDED_NAME, "+15550009999"),   # wrong phone
    (SEEDED_CODE, SEEDED_NAME, "12"),             # malformed phone
    ("HX3PVA", SEEDED_NAME, SEEDED_PHONE),        # someone else's code
])
def test_failures_are_generic(service, code, name, phone):
    with pytest.raises(IdentityFailed) as exc:
        service.verify_identity(CALL_A, code, name, phone)
    assert exc.value.message == "I couldn't verify those details. Please check them and try again."
    assert exc.value.details == {}  # nothing about the appointment leaks


def test_missing_fields_rejected(service):
    with pytest.raises(InvalidInput):
        service.verify_identity(CALL_A, SEEDED_CODE, None, SEEDED_PHONE)


def test_locked_after_three_failures(service):
    for _ in range(3):
        with pytest.raises(IdentityFailed):
            service.verify_identity(CALL_A, "AAAAAA", SEEDED_NAME, SEEDED_PHONE)
    with pytest.raises(IdentityLocked):
        service.verify_identity(CALL_A, SEEDED_CODE, SEEDED_NAME, SEEDED_PHONE)
    # Another call is not affected.
    assert service.verify_identity(CALL_B, SEEDED_CODE, SEEDED_NAME, SEEDED_PHONE)["confirmation_code"] == SEEDED_CODE


def test_changes_require_verification(service):
    with pytest.raises(IdentityFailed):
        service.propose_cancellation(CALL_A, None)
    with pytest.raises(IdentityFailed):
        service.propose_reschedule(CALL_A, None, "2026-11-18T09:00")
