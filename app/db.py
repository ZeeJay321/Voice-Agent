"""SQLite storage: connection settings, schema, seed data and slot generation.

Standard-library ``sqlite3`` only. Every operation opens its own short-lived connection
(see ``connect``), so concurrent calls never share a connection across threads.
"""

import json
import sqlite3
from datetime import date, datetime, time, timedelta
from pathlib import Path

DATA_FILES_DIR = Path(__file__).parent / "data"
DB_FILENAME = "appointments.db"

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

SCHEMA = """
CREATE TABLE IF NOT EXISTS doctors (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    specialty  TEXT NOT NULL,
    languages  TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS slots (
    doctor_id  TEXT NOT NULL REFERENCES doctors(id),
    start_at   TEXT NOT NULL,              -- ISO local clinic time, e.g. 2026-11-18T14:30
    end_at     TEXT NOT NULL,
    UNIQUE (doctor_id, start_at)
);

CREATE TABLE IF NOT EXISTS patients (
    id         INTEGER PRIMARY KEY,
    full_name  TEXT NOT NULL,
    name_key   TEXT NOT NULL,              -- normalized name used for matching
    phone      TEXT NOT NULL,              -- E.164
    created_at TEXT NOT NULL,
    UNIQUE (name_key, phone)
);

CREATE TABLE IF NOT EXISTS appointments (
    id                INTEGER PRIMARY KEY,
    confirmation_code TEXT NOT NULL UNIQUE,
    doctor_id         TEXT NOT NULL REFERENCES doctors(id),
    patient_id        INTEGER NOT NULL REFERENCES patients(id),
    start_at          TEXT NOT NULL,
    end_at            TEXT NOT NULL,
    status            TEXT NOT NULL CHECK (status IN ('booked', 'cancelled')),
    idempotency_key   TEXT UNIQUE,         -- call_id:operation:args_hash for bookings made by calls
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

-- At most one active appointment per doctor and start time: double booking fails here.
CREATE UNIQUE INDEX IF NOT EXISTS one_active_appointment_per_slot
    ON appointments (doctor_id, start_at) WHERE status = 'booked';

CREATE TABLE IF NOT EXISTS confirmation_tokens (
    token          TEXT PRIMARY KEY,
    call_id        TEXT NOT NULL,
    operation      TEXT NOT NULL CHECK (operation IN ('book', 'reschedule', 'cancel')),
    args_hash      TEXT NOT NULL,
    args_json      TEXT NOT NULL,
    appointment_id INTEGER REFERENCES appointments(id),
    expires_at     TEXT NOT NULL,          -- UTC ISO
    used_at        TEXT,
    result_json    TEXT,
    UNIQUE (call_id, operation, args_hash)
);

CREATE TABLE IF NOT EXISTS callback_requests (
    id         INTEGER PRIMARY KEY,
    call_id    TEXT NOT NULL,
    name       TEXT NOT NULL,
    phone      TEXT NOT NULL,
    reason     TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id             INTEGER PRIMARY KEY,
    ts             TEXT NOT NULL,          -- UTC ISO
    call_id        TEXT NOT NULL,
    operation      TEXT NOT NULL,
    outcome        TEXT NOT NULL,          -- ok | error code
    appointment_id INTEGER,
    detail         TEXT                    -- non-PHI context only
);

CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;

CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a connection with autocommit (transactions are explicit) and safe settings."""
    conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


# Clinic settings the safety rules and phone validation depend on. crisis_line may be null.
REQUIRED_CLINIC_KEYS = ("region", "default_country", "emergency_number", "crisis_line")


def load_seed(data_dir: Path = DATA_FILES_DIR) -> dict:
    """Read the committed synthetic seed files; fail fast if clinic settings are missing."""
    seed = {
        name: json.loads((data_dir / f"{name}.json").read_text())
        for name in ("clinic", "doctors", "schedules", "appointments")
    }
    missing = [key for key in REQUIRED_CLINIC_KEYS if key not in seed["clinic"]]
    if missing:
        raise ValueError(f"clinic.json is missing: {', '.join(missing)}")
    if not seed["clinic"]["emergency_number"]:
        raise ValueError("clinic.json: emergency_number must be set")
    return seed


def normalize_name(name: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace: 'Jane  Test-Patient' -> 'jane testpatient'."""
    letters = "".join(ch for ch in name.lower() if ch.isalpha() or ch.isspace())
    return " ".join(letters.split())


def _slot_times(day: date, ranges: list[list[str]], minutes: int):
    for start_s, end_s in ranges:
        cursor = datetime.combine(day, time.fromisoformat(start_s))
        end = datetime.combine(day, time.fromisoformat(end_s))
        while cursor + timedelta(minutes=minutes) <= end:
            yield cursor, cursor + timedelta(minutes=minutes)
            cursor += timedelta(minutes=minutes)


def generate_slots(conn: sqlite3.Connection, seed: dict, today: date) -> None:
    """Add bookable slots for the rolling booking window. Existing slots are kept."""
    clinic = seed["clinic"]
    minutes = clinic["slot_minutes"]
    rows = []
    for offset in range(clinic["booking_window_days"] + 1):
        day = today + timedelta(days=offset)
        weekday = WEEKDAYS[day.weekday()]
        for doctor_id, week in seed["schedules"].items():
            for start, end in _slot_times(day, week.get(weekday, []), minutes):
                rows.append((doctor_id, start.isoformat(timespec="minutes"),
                             end.isoformat(timespec="minutes")))
    conn.executemany("INSERT OR IGNORE INTO slots (doctor_id, start_at, end_at) VALUES (?, ?, ?)", rows)


def _seed_appointments(conn: sqlite3.Connection, seed: dict, today: date, now_iso: str) -> None:
    for item in seed["appointments"]:
        patient = item["patient"]
        conn.execute(
            "INSERT OR IGNORE INTO patients (full_name, name_key, phone, created_at) VALUES (?, ?, ?, ?)",
            (patient["full_name"], normalize_name(patient["full_name"]), patient["phone"], now_iso),
        )
        patient_id = conn.execute(
            "SELECT id FROM patients WHERE name_key = ? AND phone = ?",
            (normalize_name(patient["full_name"]), patient["phone"]),
        ).fetchone()["id"]
        # First slot of that doctor on or after the target day at or after the given time.
        target = (today + timedelta(days=item["days_from_today"])).isoformat() + "T" + item["time"]
        slot = conn.execute(
            "SELECT start_at, end_at FROM slots WHERE doctor_id = ? AND start_at >= ? "
            "ORDER BY start_at LIMIT 1",
            (item["doctor_id"], target),
        ).fetchone()
        if slot is None:
            continue
        conn.execute(
            "INSERT INTO appointments (confirmation_code, doctor_id, patient_id, start_at, end_at, "
            "status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'booked', ?, ?)",
            (item["confirmation_code"], item["doctor_id"], patient_id, slot["start_at"],
             slot["end_at"], now_iso, now_iso),
        )


def init_db(db_path: str | Path, seed: dict, today: date, now_iso: str) -> None:
    """Create the schema, seed empty tables, and extend the slot window.

    Safe to run on every startup: seeding happens only when the doctors table is empty,
    and slot generation only inserts slots that do not exist yet.
    """
    conn = connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)
        conn.execute("BEGIN IMMEDIATE")
        try:
            first_run = conn.execute("SELECT COUNT(*) FROM doctors").fetchone()[0] == 0
            if first_run:
                conn.executemany(
                    "INSERT INTO doctors (id, name, specialty, languages) VALUES (?, ?, ?, ?)",
                    [(d["id"], d["name"], d["specialty"], json.dumps(d["languages"]))
                     for d in seed["doctors"]],
                )
            generate_slots(conn, seed, today)
            if first_run:
                _seed_appointments(conn, seed, today, now_iso)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()
