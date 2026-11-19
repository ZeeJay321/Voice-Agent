import pytest

from app.appointment_service import (
    ClosedHours,
    InvalidInput,
    PastDate,
    UnknownDoctor,
)
from tests.conftest import CALL_A, book


def test_search_by_name(service):
    result = service.search_doctors(CALL_A, name="Dr. Rivera")
    assert [d["doctor_id"] for d in result["doctors"]] == ["dr-rivera"]


def test_search_by_specialty_word_form(service):
    result = service.search_doctors(CALL_A, specialty="cardiologist")
    assert [d["doctor_id"] for d in result["doctors"]] == ["dr-patel"]


def test_search_without_criteria_lists_specialties(service):
    result = service.search_doctors(CALL_A)
    assert "Pediatrics" in result["specialties"] and "doctors" not in result


def test_search_no_match_offers_specialties(service):
    result = service.search_doctors(CALL_A, specialty="Neurosurgery")
    assert result["doctors"] == [] and "Dermatology" in result["specialties"]


def test_availability_exact_slot(service):
    result = service.check_availability(CALL_A, "dr-rivera", "2026-11-16", "09:00")
    assert result["available"] is True
    assert result["slots"] == [{"start": "2026-11-16T09:00", "spoken": "Monday, November 16 at 9 AM"}]


def test_availability_lists_at_most_three(service):
    result = service.check_availability(CALL_A, "dr-rivera", "2026-11-16")
    assert result["available"] is True and 1 <= len(result["slots"]) <= 3


def test_unavailable_slot_offers_alternatives(service):
    book(service, CALL_A, "dr-rivera", "2026-11-16T09:00")
    result = service.check_availability(CALL_A, "dr-rivera", "2026-11-16", "09:00")
    assert result["available"] is False
    starts = [s["start"] for s in result["slots"]]
    assert "2026-11-16T09:00" not in starts and 1 <= len(starts) <= 3


def test_day_without_doctor_hours_offers_next_days(service):
    # Dr. Rivera does not work Tuesdays; the clinic is open.
    result = service.check_availability(CALL_A, "dr-rivera", "2026-11-17")
    assert result["available"] is False
    assert all(s["start"] > "2026-11-17" for s in result["slots"]) and result["slots"]
    assert result["reason"] == "Dr. Elena Rivera does not see patients on Tuesdays."


def test_fully_booked_day_says_so(service):
    # Dr. Rivera works 9 AM to noon on Fridays; the seeded K7RT4M booking already holds 9 AM.
    for i, start in enumerate(["09:30", "10:00", "10:30", "11:00", "11:30"]):
        book(service, CALL_A, "dr-rivera", f"2026-11-20T{start}", phone=f"201555{i:04d}")
    result = service.check_availability(CALL_A, "dr-rivera", "2026-11-20")
    assert result["available"] is False
    assert result["reason"] == "Dr. Elena Rivera has no free times left on Friday, November 20."
    asked = service.check_availability(CALL_A, "dr-rivera", "2026-11-20", "10:00")
    assert asked["reason"] == result["reason"]


def test_past_date_rejected(service):
    with pytest.raises(PastDate):
        service.check_availability(CALL_A, "dr-rivera", "2026-11-13")


def test_past_time_today_rejected(service, clock):
    clock.advance(hours=3)  # 11:00
    with pytest.raises(PastDate):
        service.check_availability(CALL_A, "dr-rivera", "2026-11-16", "09:00")


def test_closed_day_rejected(service):
    with pytest.raises(ClosedHours, match="closed on Sundays"):
        service.check_availability(CALL_A, "dr-rivera", "2026-11-22")


def test_outside_opening_hours_rejected(service):
    with pytest.raises(ClosedHours, match="open from 8 AM to 5 PM"):
        service.check_availability(CALL_A, "dr-rivera", "2026-11-16", "18:00")


def test_beyond_booking_window_rejected(service):
    with pytest.raises(InvalidInput, match="28 days"):
        service.check_availability(CALL_A, "dr-rivera", "2027-01-15")


def test_unknown_doctor(service):
    with pytest.raises(UnknownDoctor):
        service.check_availability(CALL_A, "dr-nobody", "2026-11-16")


@pytest.mark.parametrize("bad_date", ["16/11/2026", "next tuesday", ""])
def test_invalid_or_missing_date(service, bad_date):
    with pytest.raises(InvalidInput):
        service.check_availability(CALL_A, "dr-rivera", bad_date)


def test_clinic_info_topics(service):
    assert service.get_clinic_info(CALL_A, "hours")["hours"]["sunday"] == "closed"
    assert "Example Avenue" in service.get_clinic_info(CALL_A, "location")["address"]
    assert "cancellation" in service.get_clinic_info(CALL_A, "policies")["policies"]
    assert "Cardiology" in service.get_clinic_info(CALL_A)["departments"]


@pytest.mark.parametrize("words,specialty", [
    ("general position", "Family Medicine"), ("GP", "Family Medicine"),
    ("primary care", "Family Medicine"), ("heart doctor", "Cardiology"),
    ("skin", "Dermatology"), ("bones", "Orthopedics"), ("kids doctor", "Pediatrics"),
    ("children", "Pediatrics"), ("paediatrician", "Pediatrics"),
])
def test_search_understands_everyday_specialty_names(service, words, specialty):
    doctors = service.search_doctors(CALL_A, specialty=words)["doctors"]
    assert doctors and all(d["specialty"] == specialty for d in doctors)


def test_alias_needs_whole_word():
    from app.appointment_service import resolve_specialty
    assert resolve_specialty("kidney") == "kidney"
