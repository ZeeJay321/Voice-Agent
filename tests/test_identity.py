import pytest

from app.appointment_service import IdentityFailed, IdentityLocked, InvalidInput
from tests.conftest import CALL_A, CALL_B, SEEDED_CODE, SEEDED_NAME, SEEDED_PHONE


def test_successful_verification_returns_details(service):
    result = service.verify_identity(CALL_A, "k7r-t4m", "(201) 555-0101")
    assert result["confirmation_code"] == SEEDED_CODE
    assert result["patient_name"] == SEEDED_NAME  # the name comes from the database
    assert result["doctor"] == "Dr. Elena Rivera" and result["status"] == "booked"
    assert result["doctor_id"] == "dr-rivera"  # reschedule checks availability with it
    assert isinstance(result["appointment_id"], int)


@pytest.mark.parametrize("code,phone", [
    ("AAAAAA", SEEDED_PHONE),        # wrong code
    (SEEDED_CODE, "+12015550999"),   # wrong phone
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


# offline. Synthetic numbers from libphonenumber's documented example and fictional ranges:
# US 201-555-01XX, UK 07400 123456, Pakistan 0301 2345678.
@pytest.mark.parametrize("said,country,e164", [
    # already-formatted digits
    ("(201) 555-0101", "US", "+12015550101"),
    ("201.555.0101", "US", "+12015550101"),
    ("1 201 555 0101", "US", "+12015550101"),
    # "oh" versus zero, double and triple
    ("two oh one five five five oh one oh one", "US", "+12015550101"),
    ("two zero one triple five zero one zero one", "US", "+12015550101"),
    ("two oh one, five double five, oh one oh one", "US", "+12015550101"),
    # international: "plus", "00", or a country code said without "plus"
    ("plus four four seven four double oh one two three four five six", "US", "+447400123456"),
    ("+44 7400 123456", "US", "+447400123456"),
    ("0044 7400 123456", "US", "+447400123456"),
    ("plus nine two three oh one two three four five six seven eight", "US", "+923012345678"),
    ("92 301 2345678", "US", "+923012345678"),
    # a trunk 0 kept after the country code is dropped
    ("+92 0301 2345678", "US", "+923012345678"),
    # leading zero: a local number where the clinic's country uses a trunk 0
    ("07400 123456", "GB", "+447400123456"),
    ("my number is oh seven four double oh one two three four five six", "GB", "+447400123456"),
])
def test_phone_numbers_are_converted_and_validated_in_code(said, country, e164):
    from app.appointment_service import normalize_phone
    assert normalize_phone(said, country) == e164


@pytest.mark.parametrize("said,problem", [
    ("0301 2345678", "country code"),      # leading zero, US clinic: country unknown
    ("201 555", "incomplete"),             # too short
    ("plus four four seven seven", "incomplete"),
    ("123 456 7890", "valid"),             # no such US area code
])
def test_invalid_phone_numbers_name_the_problem(said, problem):
    from app.appointment_service import normalize_phone
    with pytest.raises(InvalidInput, match=problem):
        normalize_phone(said, "US")


def test_verification_accepts_spoken_and_international_forms(service):
    assert service.verify_identity(CALL_A, SEEDED_CODE,
                                   "two oh one five five five oh one oh one")["status"] == "booked"


@pytest.mark.parametrize("spoken", ["four double d four h j", "4 D D 4 H J", "4DD4HJ",
                                    "four, double D, four H J", "It's 4 double d 4 h j"])
def test_spoken_codes_are_converted_in_code(spoken):
    from app.appointment_service import normalize_code
    assert normalize_code(spoken) == "4DD4HJ"


def test_verification_accepts_spoken_words(service):
    result = service.verify_identity(CALL_A, "k seven r t four m", "two oh one triple five oh one oh one")
    assert result["confirmation_code"] == SEEDED_CODE
