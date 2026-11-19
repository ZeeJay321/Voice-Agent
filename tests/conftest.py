"""Shared fixtures: a fixed clinic clock, a temporary database, fake call IDs.

Test labels: everything outside tests/live is marked ``offline`` (fake values, temporary
databases, no network). tests/live is marked ``live`` and runs only with RUN_LIVE=1.
Select with ``-m offline`` or ``-m live``. Interruption behaviour is a manual check (README).
"""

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
SEEDED_PHONE = "+12015550101"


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


def book(service, call_id, doctor_id, start, name="Alex Fakename", phone="201-555-0199"):
    """Propose then book; returns (proposal, result)."""
    proposal = service.propose_booking(call_id, doctor_id, start, name, phone)
    return proposal, service.book_appointment(call_id, proposal["token"], doctor_id, start)


def verified_id(service, call_id=CALL_A, code=SEEDED_CODE, phone=SEEDED_PHONE):
    return service.verify_identity(call_id, code, phone)["appointment_id"]


def pytest_configure(config):
    config.addinivalue_line("markers", "offline: code-path test, fake values, no network")
    config.addinivalue_line("markers", "live: real model, needs RUN_LIVE=1 and LLM_API_KEY")


def pytest_collection_modifyitems(items):
    for item in items:
        if "live" not in item.keywords:
            item.add_marker(pytest.mark.offline)
