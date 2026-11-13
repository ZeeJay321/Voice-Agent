"""Shared fixtures: a fixed clinic clock, a temporary database, fake call IDs."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.appointment_service import AppointmentService

TZ = ZoneInfo("America/New_York")
CALL_A = "CA00000000000000000000000000000001"
CALL_B = "CA00000000000000000000000000000002"

# Seeded synthetic patient (app/data/appointments.json).
SEEDED_CODE = "K7RT4M"
SEEDED_NAME = "Jane Testpatient"
SEEDED_PHONE = "+15550000001"


class FakeClock:
    """Callable clock returning a timezone-aware datetime that tests can move forward."""

    def __init__(self, dt: datetime):
        self.dt = dt

    def __call__(self) -> datetime:
        return self.dt

    def advance(self, **kwargs) -> None:
        self.dt += timedelta(**kwargs)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(datetime(2026, 11, 16, 8, 0, tzinfo=TZ))  # Monday 8:00 AM


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "appointments.db"


@pytest.fixture
def service(db_path, clock) -> AppointmentService:
    return AppointmentService(db_path, clock=clock)


def book(service, call_id, doctor_id, start, name="Alex Fakename", phone="555-010-9999"):
    """Propose then book; returns (proposal, result)."""
    proposal = service.propose_booking(call_id, doctor_id, start, name, phone)
    return proposal, service.book_appointment(call_id, proposal["token"], doctor_id, start)


def verified_id(service, call_id=CALL_A, code=SEEDED_CODE, name=SEEDED_NAME, phone=SEEDED_PHONE):
    return service.verify_identity(call_id, code, name, phone)["appointment_id"]
