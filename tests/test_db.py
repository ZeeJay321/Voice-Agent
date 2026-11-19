import sqlite3

import pytest

from app import db
from app.appointment_service import AppointmentService
from tests.conftest import CALL_A, book


def counts(path):
    conn = db.connect(path)
    try:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("doctors", "patients", "appointments", "slots")}
    finally:
        conn.close()


def test_seed_creates_synthetic_data(service, db_path):
    c = counts(db_path)
    assert c["doctors"] == 6
    assert c["appointments"] == 3
    assert c["slots"] > 100


def test_restart_does_not_reseed_and_keeps_bookings(service, db_path, clock):
    _, result = book(service, CALL_A, "dr-rivera", "2026-11-16T09:00")
    before = counts(db_path)

    restarted = AppointmentService(db_path, clock=clock)  # same file, as after a container restart

    assert counts(db_path) == before
    conn = db.connect(db_path)
    row = conn.execute("SELECT status FROM appointments WHERE confirmation_code = ?",
                       (result["confirmation_code"],)).fetchone()
    conn.close()
    assert row["status"] == "booked"
    assert not restarted.check_availability(CALL_A, "dr-rivera", "2026-11-16", "09:00")["available"]


def test_restart_extends_slot_window(service, db_path, clock):
    before = counts(db_path)["slots"]
    clock.advance(days=7)
    AppointmentService(db_path, clock=clock)
    assert counts(db_path)["slots"] > before


def test_wal_mode_enabled(service, db_path):
    conn = db.connect(db_path)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.close()


def test_audit_log_is_append_only(service, db_path):
    service.search_doctors(CALL_A, specialty="Cardiology")
    conn = db.connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] >= 1
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE audit_log SET outcome = 'tampered'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM audit_log")
    finally:
        conn.close()


def test_audit_log_has_no_phi(service, db_path):
    book(service, CALL_A, "dr-rivera", "2026-11-16T09:00", name="Alex Fakename", phone="2015550199")
    conn = db.connect(db_path)
    rows = [tuple(r) for r in conn.execute("SELECT * FROM audit_log")]
    conn.close()
    text = repr(rows)
    assert "Fakename" not in text and "2015550199" not in text


def test_database_rejects_double_booking_directly(service, db_path):
    """The partial unique index blocks two active appointments for one doctor and time."""
    conn = db.connect(db_path)
    try:
        row = conn.execute("SELECT doctor_id, patient_id, start_at, end_at FROM appointments "
                           "WHERE status = 'booked' LIMIT 1").fetchone()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO appointments (confirmation_code, doctor_id, patient_id, start_at, end_at, "
                "status, created_at, updated_at) VALUES ('AAAAAA', ?, ?, ?, ?, 'booked', 'x', 'x')",
                (row["doctor_id"], row["patient_id"], row["start_at"], row["end_at"]),
            )
        # A cancelled appointment in the same slot is allowed.
        conn.execute(
            "INSERT INTO appointments (confirmation_code, doctor_id, patient_id, start_at, end_at, "
            "status, created_at, updated_at) VALUES ('CCCCCC', ?, ?, ?, ?, 'cancelled', 'x', 'x')",
            (row["doctor_id"], row["patient_id"], row["start_at"], row["end_at"]),
        )
    finally:
        conn.close()


def test_seed_requires_clinic_safety_settings(tmp_path):
    # offline: a clinic without its emergency settings must not start.
    import json
    import shutil

    import pytest

    for f in db.DATA_FILES_DIR.glob("*.json"):
        shutil.copy(f, tmp_path / f.name)
    clinic = json.loads((tmp_path / "clinic.json").read_text())
    del clinic["emergency_number"], clinic["default_country"]
    (tmp_path / "clinic.json").write_text(json.dumps(clinic))
    with pytest.raises(ValueError, match="default_country, emergency_number"):
        db.load_seed(tmp_path)
