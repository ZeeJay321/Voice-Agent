import pytest

from app.appointment_service import IdentityFailed, IdentityLocked, InvalidInput
from tests.conftest import CALL_A, CALL_B, SEEDED_CODE, SEEDED_NAME, SEEDED_PHONE


def test_successful_verification_returns_details(service):
    result = service.verify_identity(CALL_A, "k7r-t4m", "(555) 000-0001")
    assert result["confirmation_code"] == SEEDED_CODE
    assert result["patient_name"] == SEEDED_NAME  # the name comes from the database
    assert result["doctor"] == "Dr. Elena Rivera" and result["status"] == "booked"
    assert result["doctor_id"] == "dr-rivera"  # reschedule checks availability with it
    assert isinstance(result["appointment_id"], int)


@pytest.mark.parametrize("code,phone", [
    ("AAAAAA", SEEDED_PHONE),        # wrong code
    (SEEDED_CODE, "+15550009999"),   # wrong phone
    ("HX3PVA", SEEDED_PHONE),        # someone else's code
])
def test_failures_are_generic(service, code, phone):
    with pytest.raises(IdentityFailed) as exc:
        service.verify_identity(CALL_A, code, phone)
    assert exc.value.message == "I couldn't verify those details. Please check them and try again."
    assert exc.value.details == {}  # nothing about the appointment leaks


@pytest.mark.parametrize("code,phone", [(None, SEEDED_PHONE), (SEEDED_CODE, None)])
def test_missing_fields_rejected(service, code, phone):
    with pytest.raises(InvalidInput):
        service.verify_identity(CALL_A, code, phone)


def test_locked_after_three_failures(service):
    for _ in range(3):
        with pytest.raises(IdentityFailed):
            service.verify_identity(CALL_A, "AAAAAA", SEEDED_PHONE)
    with pytest.raises(IdentityLocked):
        service.verify_identity(CALL_A, SEEDED_CODE, SEEDED_PHONE)
    # Another call is not affected.
    assert service.verify_identity(CALL_B, SEEDED_CODE, SEEDED_PHONE)["confirmation_code"] == SEEDED_CODE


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
            service.verify_identity(CALL_A, code, phone)
    # Still not locked: the real details verify.
    assert service.verify_identity(CALL_A, SEEDED_CODE, SEEDED_PHONE)["status"] == "booked"


def test_phone_normalization():
    from app.appointment_service import normalize_phone

    assert normalize_phone("(555) 000-0001") == "+15550000001"
    assert normalize_phone("+92 333 8460980") == "+923338460980"
    assert normalize_phone("0092 333 8460980") == "+923338460980"
    with pytest.raises(InvalidInput, match="country code"):
        normalize_phone("0336 9372514")


def test_phones_match_allows_trunk_zero_after_country_code():
    from app.appointment_service import phones_match
    assert phones_match("+9203338460980", "+923338460980")
    assert phones_match("+15550000001", "+15550000001")
    assert not phones_match("+923338460981", "+923338460980")
    assert not phones_match("+9233384609800", "+923338460980")


def test_verification_accepts_trunk_zero(service):
    # Seeded phone +15550000001; "+1 0555..." is the same number with a stray trunk 0.
    assert service.verify_identity(CALL_A, SEEDED_CODE, "+1 0555 000 0001")["status"] == "booked"


@pytest.mark.parametrize("spoken,digits", [
    ("plus nine two triple three eight four six zero nine eight zero", "+923338460980"),
    ("+92 triple 3 846 0980", "+923338460980"),
    ("9 2 3 3 3 8 4 6 0 9 8 0", "+923338460980"),
    ("five five five oh one oh, nine nine nine nine", "+15550109999"),
    ("five five five, zero double one, double nine double nine", "+15550119999"),
])
def test_spoken_phone_numbers_are_converted_in_code(spoken, digits):
    from app.appointment_service import normalize_phone
    assert normalize_phone(spoken) == digits


@pytest.mark.parametrize("spoken", ["four double d four h j", "4 D D 4 H J", "4DD4HJ",
                                    "four, double D, four H J", "It's 4 double d 4 h j"])
def test_spoken_codes_are_converted_in_code(spoken):
    from app.appointment_service import normalize_code
    assert normalize_code(spoken) == "4DD4HJ"


def test_verification_accepts_spoken_words(service):
    result = service.verify_identity(CALL_A, "k seven r t four m", "five five five triple zero triple zero one")
    assert result["confirmation_code"] == SEEDED_CODE
