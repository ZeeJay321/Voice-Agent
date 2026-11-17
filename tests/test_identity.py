import pytest

from app.appointment_service import IdentityFailed, IdentityLocked, InvalidInput
from tests.conftest import CALL_A, CALL_B, SEEDED_CODE, SEEDED_NAME, SEEDED_PHONE


def test_successful_verification_returns_details(service):
    result = service.verify_identity(CALL_A, "k7r-t4m", "jane testpatient", "(555) 000-0001")
    assert result["confirmation_code"] == SEEDED_CODE
    assert result["doctor"] == "Dr. Elena Rivera" and result["status"] == "booked"
    assert result["doctor_id"] == "dr-rivera"  # reschedule checks availability with it
    assert isinstance(result["appointment_id"], int)


@pytest.mark.parametrize("code,name,phone", [
    ("AAAAAA", SEEDED_NAME, SEEDED_PHONE),        # wrong code
    (SEEDED_CODE, "John Testpatient", SEEDED_PHONE),  # wrong name
    (SEEDED_CODE, SEEDED_NAME, "+15550009999"),   # wrong phone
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


@pytest.mark.parametrize("code,phone", [
    ("5431", SEEDED_PHONE),          # too short
    ("K7RT4MX", SEEDED_PHONE),       # too long
    ("K7RT4B", SEEDED_PHONE),        # B is not in the code alphabet
    (SEEDED_CODE, "12"),             # malformed phone
    (SEEDED_CODE, "03369372514"),    # local number without country code
])
def test_format_errors_do_not_count_toward_lockout(service, code, phone):
    for _ in range(5):
        with pytest.raises(InvalidInput):
            service.verify_identity(CALL_A, code, SEEDED_NAME, phone)
    # Still not locked: the real details verify.
    assert service.verify_identity(CALL_A, SEEDED_CODE, SEEDED_NAME, SEEDED_PHONE)["status"] == "booked"


def test_phone_normalization():
    from app.appointment_service import normalize_phone

    assert normalize_phone("(555) 000-0001") == "+15550000001"
    assert normalize_phone("+92 333 8460980") == "+923338460980"
    assert normalize_phone("0092 333 8460980") == "+923338460980"
    with pytest.raises(InvalidInput, match="country code"):
        normalize_phone("0336 9372514")


@pytest.mark.parametrize("name", [
    "Jane Testpatient", "jane test-patient", "Jane Testpattient", "Jane Testpatiant", "Jayne Testpatient",
])
def test_name_tolerates_speech_spelling(service, name):
    assert service.verify_identity(CALL_A, SEEDED_CODE, name, SEEDED_PHONE)["status"] == "booked"


@pytest.mark.parametrize("name", ["John Smith", "Jane", "Joan Testpatent", "Marcus Example"])
def test_name_still_must_be_close(service, name):
    with pytest.raises(IdentityFailed):
        service.verify_identity(CALL_A, SEEDED_CODE, name, SEEDED_PHONE)


def test_names_match_doubled_letters():
    from app.appointment_service import names_match
    assert names_match("Zain Jilani", "zain jillani")
    assert names_match("Zain Jillani", "zain jilani")
    assert not names_match("Zain Khan", "zain jillani")


def test_phones_match_allows_trunk_zero_after_country_code():
    from app.appointment_service import phones_match
    assert phones_match("+9203338460980", "+923338460980")
    assert phones_match("+15550000001", "+15550000001")
    assert not phones_match("+923338460981", "+923338460980")
    assert not phones_match("+9233384609800", "+923338460980")


def test_verification_accepts_trunk_zero(service):
    # Seeded phone +15550000001; "+1 0555..." is the same number with a stray trunk 0.
    assert service.verify_identity(CALL_A, SEEDED_CODE, SEEDED_NAME, "+1 0555 000 0001")["status"] == "booked"
