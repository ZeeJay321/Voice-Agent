"""Appointment business logic for the clinic receptionist, independent of the voice pipeline.

All methods are synchronous (the tool layer runs them with ``asyncio.to_thread``). Every
public method takes the ``call_id`` of the phone call, runs in one ``BEGIN IMMEDIATE``
transaction, and writes one ``audit_log`` row with its outcome (no names or phone numbers).

Writes are two-step: a ``propose_*`` method validates the request and returns a read-back
plus a short-lived, single-use token bound to the exact arguments and the call; the
matching write method runs only with that token.
"""

import hashlib
import json
import re
import secrets
import sqlite3
from collections.abc import Callable
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import phonenumbers

from app import db

# No look-alike characters (0/O, 1/I/L, 2/Z, 5/S, 6/G, 8/B, 9): easy to read out one at a time.
CODE_ALPHABET = "ACDEFHJKMNPRTUVWXY347"
CODE_LENGTH = 6
TOKEN_TTL = timedelta(minutes=5)
MAX_IDENTITY_ATTEMPTS = 3
MAX_SLOTS_OFFERED = 3
# Ends every read-back, so the caller is always asked before a write.
CONFIRM_QUESTION = "Is that correct?"


class AppointmentError(Exception):
    """Base class for expected, caller-facing failures. ``message`` is safe to speak."""

    code = "error"

    def __init__(self, message: str, **details):
        super().__init__(message)
        self.message = message
        self.details = details

    def as_result(self) -> dict:
        return {"ok": False, "error": self.code, "message": self.message, **self.details}


class InvalidInput(AppointmentError):
    code = "invalid_input"


class PastDate(AppointmentError):
    code = "past_date"


class ClosedHours(AppointmentError):
    code = "clinic_closed"


class UnknownDoctor(AppointmentError):
    code = "unknown_doctor"


class SlotUnavailable(AppointmentError):
    code = "slot_unavailable"


class TokenInvalid(AppointmentError):
    code = "confirmation_required"

    def __init__(self, reason: str):
        super().__init__(
            "That change was not confirmed. Read back the details, get a clear yes, and try again."
        )
        self.reason = reason  # for logs and tests only; never spoken


class IdentityFailed(AppointmentError):
    code = "verification_failed"


class IdentityLocked(AppointmentError):
    code = "verification_locked"


class NotFound(AppointmentError):
    code = "not_found"


_DIGIT_WORDS = {"zero": "0", "oh": "0", "o": "0", "nought": "0", "one": "1", "two": "2",
                "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
                "nine": "9"}
_REPEAT_WORDS = {"double": 2, "triple": 3}
_FILLER_WORDS = {"and", "uh", "um", "er", "its", "it's", "is", "my", "number", "the", "code",
                 "confirmation", "booking", "phone", "plus", "dash", "space"}


def spoken_to_chars(raw: str | None) -> str:
    """Turn a number or code as spoken into its characters, in code rather than by the model.

    "plus nine two triple three" -> "92333", "four double d four h j" -> "4dd4hj". Digits and
    already-converted text pass through, so words, digits or a mix all work. Filler words are
    dropped; "double X" / "triple X" repeat the first character of X.
    """
    tokens = re.findall(r"[a-z0-9']+", (raw or "").lower().replace("\u2019", "'"))
    out, repeat = [], 1
    for token in tokens:
        if token in _REPEAT_WORDS:
            repeat = _REPEAT_WORDS[token]
            continue
        if token in _FILLER_WORDS:
            continue
        chars = _DIGIT_WORDS.get(token, token)
        out.append(chars[0] * repeat + chars[1:])
        repeat = 1
    return "".join(out)


def _said_plus(raw: str) -> bool:
    """True if "+" or "plus" comes before the first digit: the caller gave a country code."""
    m = re.search(r"\+|\bplus\b", raw.lower())
    return bool(m) and not re.search(r"\d", spoken_to_chars(raw[:m.start()]))


def _valid(number: phonenumbers.PhoneNumber | None) -> bool:
    return number is not None and phonenumbers.is_valid_number(number)


def _parse(text: str, region: str | None) -> phonenumbers.PhoneNumber | None:
    try:
        return phonenumbers.parse(text, region)
    except phonenumbers.NumberParseException:
        return None


def normalize_phone(raw: str | None, default_country: str = "US") -> str:
    """E.164 form of a phone number as spoken or typed, validated with ``phonenumbers``.

    Spoken words are converted first ("double", "triple", "oh"). A number said with "plus" or
    "00" is international; otherwise it is read as a ``default_country`` number (so a local
    leading 0 works where that country uses one), then as digits that already start with a
    country code. Raises InvalidInput with a short, speakable reason.
    """
    raw = raw or ""
    digits = re.sub(r"\D", "", spoken_to_chars(raw))
    if _said_plus(raw):
        text, region = "+" + digits, None
    elif digits.startswith("00"):
        text, region = "+" + digits[2:], None
    else:
        text, region = digits, default_country
    number = _parse(text, region)
    if not _valid(number) and region and not digits.startswith("0"):
        with_code = _parse("+" + digits, None)  # said without "plus" but with a country code
        if _valid(with_code):
            number = with_code
    if _valid(number):
        return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)
    if number is not None and (phonenumbers.is_possible_number_with_reason(number)
                               == phonenumbers.ValidationResult.TOO_SHORT):
        raise InvalidInput("That phone number seems incomplete. Please say the whole number, "
                           "including the area code.")
    if region and digits.startswith("0"):
        raise InvalidInput("Please include the country code, for example plus four four, "
                           "instead of the leading zero.")
    raise InvalidInput("That phone number doesn't seem valid. Please say it again, with the "
                       "country code if it is from another country.")


# Everyday names for each specialty, so "GP", "heart doctor" or a misheard "general
# position" still find doctors. These name specialties; they are not guesses from symptoms.
SPECIALTY_ALIASES = {
    "Family Medicine": ("general", "gp", "physician", "primary", "family", "regular doctor"),
    "Cardiology": ("heart",),
    "Dermatology": ("skin",),
    "Orthopedics": ("bone", "joint", "ortho"),
    "Pediatrics": ("child", "kid", "baby", "paediatr"),
}


def resolve_specialty(text: str | None) -> str:
    """Canonical specialty for an everyday name, or the text unchanged."""
    words = (text or "").strip().lower()
    for specialty, aliases in SPECIALTY_ALIASES.items():
        if any(re.search(rf"\b{re.escape(a)}(s|ren|ician|ics?)?\b", words) for a in aliases):
            return specialty
    return text or ""


def spoken_phone(e164: str) -> str:
    """'+923338460980' -> 'plus 9 2 3 3 3 8 4 6 0 9 8 0': every digit, so the caller can catch
    any mistake in the read-back (the last four alone hide errors in the rest)."""
    return "plus " + " ".join(e164.lstrip("+"))


def normalize_code(raw: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", spoken_to_chars(raw).upper())


def validate_code_format(raw: str | None) -> str:
    """Normalized code, or InvalidInput if it cannot be a confirmation number at all.

    The format is public, so rejecting it reveals nothing about any appointment, and it keeps
    impossible codes from using up the caller's verification attempts.
    """
    code = normalize_code(raw)
    if len(code) != CODE_LENGTH or any(c not in CODE_ALPHABET for c in code):
        raise InvalidInput("Confirmation numbers have six letters and numbers, for example "
                           "K 7 R T 4 M. Please check it and say it again.")
    return code


def spoken_datetime(dt: datetime) -> str:
    """'Tuesday, November 18 at 2:30 PM' (no leading zeros, minutes only when non-zero)."""
    hour = dt.hour % 12 or 12
    minutes = f":{dt.minute:02d}" if dt.minute else ""
    return f"{dt:%A}, {dt:%B} {dt.day} at {hour}{minutes} {'AM' if dt.hour < 12 else 'PM'}"


def _spoken_time(t: time) -> str:
    hour = t.hour % 12 or 12
    minutes = f":{t.minute:02d}" if t.minute else ""
    return f"{hour}{minutes} {'AM' if t.hour < 12 else 'PM'}"


def _require(**fields) -> None:
    missing = [name for name, value in fields.items() if value is None or str(value).strip() == ""]
    if missing:
        raise InvalidInput(f"Missing required information: {', '.join(missing)}.")


class AppointmentService:
    """Clinic appointment operations over a SQLite file."""

    def __init__(
        self,
        db_path: str | Path,
        seed: dict | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        self.db_path = str(db_path)
        self.seed = seed or db.load_seed()
        self.clinic = self.seed["clinic"]
        self.tz = ZoneInfo(self.clinic["timezone"])
        if self.clinic["default_country"] not in phonenumbers.SUPPORTED_REGIONS:
            raise ValueError(f"Unknown default_country {self.clinic['default_country']!r} in clinic.json")
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        db.init_db(self.db_path, self.seed, self.now().date(), self._utc_iso())

    def _phone(self, raw: str | None) -> str:
        return normalize_phone(raw, self.clinic["default_country"])

    # ---- time helpers -------------------------------------------------------------------

    def now(self) -> datetime:
        """Current clinic-local time, naive, minute precision."""
        return self._clock().astimezone(self.tz).replace(tzinfo=None, second=0, microsecond=0)

    def _utc_iso(self) -> str:
        return self._clock().astimezone(timezone.utc).isoformat(timespec="seconds")

    def _parse_date(self, value: str | None) -> date:
        _require(date=value)
        try:
            return date.fromisoformat(value.strip())
        except ValueError:
            raise InvalidInput("Dates must be in the form YYYY-MM-DD.") from None

    def _parse_start(self, value: str | None, field: str = "start") -> datetime:
        _require(**{field: value})
        try:
            dt = datetime.fromisoformat(value.strip())
        except ValueError:
            raise InvalidInput("Times must be in the form YYYY-MM-DDTHH:MM.") from None
        if dt.tzinfo is not None:
            dt = dt.astimezone(self.tz).replace(tzinfo=None)
        return dt.replace(second=0, microsecond=0)

    def _hours(self, day: date) -> tuple[time, time] | None:
        hours = self.clinic["hours"][db.WEEKDAYS[day.weekday()]]
        return (time.fromisoformat(hours[0]), time.fromisoformat(hours[1])) if hours else None

    def _check_bookable_time(self, dt: datetime) -> None:
        """Future, inside opening hours, inside the booking window."""
        if dt <= self.now():
            raise PastDate("That time has already passed. Please choose a future date and time.")
        hours = self._hours(dt.date())
        weekday = f"{dt:%A}"
        if hours is None:
            raise ClosedHours(f"The clinic is closed on {weekday}s.")
        end = (dt + timedelta(minutes=self.clinic["slot_minutes"])).time()
        if dt.time() < hours[0] or end > hours[1] or end <= dt.time():
            raise ClosedHours(
                f"On {weekday}s the clinic is open from {_spoken_time(hours[0])} "
                f"to {_spoken_time(hours[1])}."
            )
        self._check_window(dt.date())

    def _check_window(self, day: date) -> None:
        if day > self.now().date() + timedelta(days=self.clinic["booking_window_days"]):
            raise InvalidInput(
                f"Appointments can be booked up to {self.clinic['booking_window_days']} days ahead."
            )

    # ---- transaction + audit ------------------------------------------------------------

    def _audit(self, conn, call_id, operation, outcome, appointment_id=None, detail=None):
        conn.execute(
            "INSERT INTO audit_log (ts, call_id, operation, outcome, appointment_id, detail) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (self._utc_iso(), call_id, operation, outcome, appointment_id, detail),
        )

    def _run(self, call_id: str, operation: str, fn):
        """Run ``fn(conn) -> (result, appointment_id)`` in one IMMEDIATE transaction, audited.

        On an expected error the transaction is rolled back and the failure is audited in a
        separate transaction, so nothing from the failed attempt is kept except the audit row.
        """
        _require(call_id=call_id)
        conn = db.connect(self.db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                result, appointment_id = fn(conn)
                self._audit(conn, call_id, operation, "ok", appointment_id)
                conn.execute("COMMIT")
                return result
            except AppointmentError as e:
                conn.execute("ROLLBACK")
                self._audit_alone(conn, call_id, operation, e.code, getattr(e, "reason", None))
                raise
            except Exception:
                conn.execute("ROLLBACK")
                self._audit_alone(conn, call_id, operation, "internal_error")
                raise
        finally:
            conn.close()

    def _audit_alone(self, conn, call_id, operation, outcome, detail=None):
        conn.execute("BEGIN IMMEDIATE")
        self._audit(conn, call_id, operation, outcome, detail=detail)
        conn.execute("COMMIT")

    # ---- lookups ------------------------------------------------------------------------

    def _doctor(self, conn, doctor_id: str | None) -> sqlite3.Row:
        _require(doctor_id=doctor_id)
        row = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id.strip(),)).fetchone()
        if row is None:
            raise UnknownDoctor("I couldn't find that doctor. I can search by name or specialty.")
        return row

    def _specialties(self, conn) -> list[str]:
        return [r[0] for r in conn.execute("SELECT DISTINCT specialty FROM doctors ORDER BY specialty")]

    def _slot_dict(self, start_at: str) -> dict:
        return {"start": start_at, "spoken": spoken_datetime(datetime.fromisoformat(start_at))}

    def _slot_exists(self, conn, doctor_id: str, start_iso: str) -> bool:
        return conn.execute(
            "SELECT 1 FROM slots WHERE doctor_id = ? AND start_at = ?", (doctor_id, start_iso)
        ).fetchone() is not None

    def _slot_free(self, conn, doctor_id: str, start_iso: str) -> bool:
        return self._slot_exists(conn, doctor_id, start_iso) and conn.execute(
            "SELECT 1 FROM appointments WHERE doctor_id = ? AND start_at = ? AND status = 'booked'",
            (doctor_id, start_iso),
        ).fetchone() is None

    def _free_slots(self, conn, doctor_id: str, after: datetime, day: date | None = None) -> list[str]:
        sql = (
            "SELECT s.start_at FROM slots s WHERE s.doctor_id = ? AND s.start_at > ? "
            "AND NOT EXISTS (SELECT 1 FROM appointments a WHERE a.doctor_id = s.doctor_id "
            "AND a.start_at = s.start_at AND a.status = 'booked')"
        )
        params: list = [doctor_id, after.isoformat(timespec="minutes")]
        if day is not None:
            sql += " AND substr(s.start_at, 1, 10) = ?"
            params.append(day.isoformat())
        return [r[0] for r in conn.execute(sql + " ORDER BY s.start_at", params)]

    def _unavailable_reason(self, conn, doctor: sqlite3.Row, day: date) -> str:
        """Why a day has nothing free, so the caller hears a reason and not just "no"."""
        works = conn.execute(
            "SELECT 1 FROM slots WHERE doctor_id = ? AND start_at LIKE ? LIMIT 1",
            (doctor["id"], f"{day.isoformat()}T%"),
        ).fetchone()
        if not works:
            return f"{doctor['name']} does not see patients on {day:%A}s."
        return f"{doctor['name']} has no free times left on {day:%A}, {day:%B} {day.day}."

    def _alternatives(self, conn, doctor_id: str, target: datetime) -> list[dict]:
        """Nearest free slots on the same day, otherwise the next free slots after that day."""
        now = self.now()
        same_day = self._free_slots(conn, doctor_id, max(now, datetime.combine(target.date(), time.min)),
                                    target.date())
        if same_day:
            same_day.sort(key=lambda s: abs(datetime.fromisoformat(s) - target))
            picks = sorted(same_day[:MAX_SLOTS_OFFERED])
        else:
            picks = self._free_slots(conn, doctor_id, max(now, target))[:MAX_SLOTS_OFFERED]
        return [self._slot_dict(s) for s in picks]

    def _appointment(self, conn, appointment_id: int | None) -> sqlite3.Row:
        row = conn.execute(
            "SELECT a.*, d.name AS doctor_name, d.specialty, p.full_name AS patient_name "
            "FROM appointments a JOIN doctors d ON d.id = a.doctor_id "
            "JOIN patients p ON p.id = a.patient_id WHERE a.id = ?",
            (appointment_id,),
        ).fetchone()
        if row is None:
            raise NotFound("I couldn't find that appointment.")
        return row

    def _changeable_appointment(self, conn, appointment_id: int | None) -> sqlite3.Row:
        if appointment_id is None:
            raise IdentityFailed("I need to verify the appointment first.")
        appt = self._appointment(conn, appointment_id)
        if appt["status"] != "booked":
            raise InvalidInput("That appointment is already cancelled.")
        if datetime.fromisoformat(appt["start_at"]) <= self.now():
            raise PastDate("That appointment has already passed, so it can't be changed.")
        return appt

    def _appointment_details(self, appt: sqlite3.Row) -> dict:
        return {
            "confirmation_code": appt["confirmation_code"],
            "patient_name": appt["patient_name"],
            "doctor": appt["doctor_name"],
            "doctor_id": appt["doctor_id"],  # for check_availability when rescheduling
            "specialty": appt["specialty"],
            "start": appt["start_at"],
            "spoken": spoken_datetime(datetime.fromisoformat(appt["start_at"])),
            "status": appt["status"],
        }

    # ---- tokens -------------------------------------------------------------------------

    @staticmethod
    def _args_hash(args: dict) -> str:
        return hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()

    def _issue_token(self, conn, call_id: str, operation: str, args: dict,
                     appointment_id: int | None = None) -> str:
        args_hash = self._args_hash(args)
        expires = (self._clock().astimezone(timezone.utc) + TOKEN_TTL).isoformat(timespec="seconds")
        existing = conn.execute(
            "SELECT token, used_at FROM confirmation_tokens WHERE call_id = ? AND operation = ? "
            "AND args_hash = ?",
            (call_id, operation, args_hash),
        ).fetchone()
        if existing is not None:
            # Same request proposed again in this call: reuse the token (refreshing an unused
            # one). A used token makes the write return its stored result, never a second write.
            if existing["used_at"] is None:
                conn.execute("UPDATE confirmation_tokens SET expires_at = ? WHERE token = ?",
                             (expires, existing["token"]))
            return existing["token"]
        while True:
            token = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
            try:
                conn.execute(
                    "INSERT INTO confirmation_tokens (token, call_id, operation, args_hash, args_json, "
                    "appointment_id, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (token, call_id, operation, args_hash, json.dumps(args, sort_keys=True),
                     appointment_id, expires),
                )
                return token
            except sqlite3.IntegrityError:
                continue  # token collision; draw again

    def _consume_token(self, conn, call_id: str, token: str | None, operation: str,
                       expected: dict) -> sqlite3.Row:
        """Return the token row if it authorizes exactly this write in this call."""
        row = conn.execute("SELECT * FROM confirmation_tokens WHERE token = ?",
                           (normalize_code(token),)).fetchone()
        if row is None:
            raise TokenInvalid("unknown")
        if row["call_id"] != call_id:
            raise TokenInvalid("other_call")
        if row["operation"] != operation:
            raise TokenInvalid("wrong_operation")
        bound = json.loads(row["args_json"])
        if any(bound.get(key) != value for key, value in expected.items()):
            raise TokenInvalid("arguments_differ")
        if row["used_at"] is None and row["expires_at"] < self._utc_iso():
            raise TokenInvalid("expired")
        return row

    def _complete_token(self, conn, token: str, result: dict, appointment_id: int) -> None:
        conn.execute(
            "UPDATE confirmation_tokens SET used_at = ?, result_json = ?, appointment_id = ? "
            "WHERE token = ?",
            (self._utc_iso(), json.dumps(result), appointment_id, token),
        )

    @staticmethod
    def _stored_result(row: sqlite3.Row) -> tuple[dict, int | None]:
        result = json.loads(row["result_json"])
        result["already_completed"] = True
        return result, row["appointment_id"]

    def _new_code(self, conn) -> str:
        while True:
            code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
            if conn.execute("SELECT 1 FROM appointments WHERE confirmation_code = ?",
                            (code,)).fetchone() is None:
                return code

    def reconcile(self, call_id: str, operation: str, token: str | None) -> dict | None:
        """Stored result of this call's write with ``token`` if it completed, else None.

        Internal only (not a tool): used when a write's outcome is uncertain (timeout or
        unexpected error) and before a repeated write. Scoped to the call's own token, so it
        never reveals another caller's appointment.
        """
        conn = db.connect(self.db_path)
        try:
            row = conn.execute(
                "SELECT * FROM confirmation_tokens WHERE token = ? AND call_id = ? AND operation = ? "
                "AND used_at IS NOT NULL",
                (normalize_code(token), call_id, operation),
            ).fetchone()
            return self._stored_result(row)[0] if row else None
        finally:
            conn.close()

    # ---- read operations ----------------------------------------------------------------

    def search_doctors(self, call_id: str, name: str | None = None,
                       specialty: str | None = None) -> dict:
        def run(conn):
            specialties = self._specialties(conn)
            if not (name or "").strip() and not (specialty or "").strip():
                return {"specialties": specialties}, None
            rows = conn.execute("SELECT * FROM doctors ORDER BY name").fetchall()
            name_key = re.sub(r"^(dr|doctor)\s+", "", db.normalize_name(name or ""))
            # First six letters tolerate word forms: "cardiologist" -> "cardio" matches Cardiology.
            spec_key = resolve_specialty(specialty).strip().lower()[:6]
            matches = [
                {"doctor_id": r["id"], "name": r["name"], "specialty": r["specialty"],
                 "languages": json.loads(r["languages"])}
                for r in rows
                if (not name_key or name_key in db.normalize_name(r["name"]))
                and (not spec_key or spec_key in r["specialty"].lower())
            ]
            result = {"doctors": matches[:5]}
            if not matches:
                result["specialties"] = specialties
            return result, None

        return self._run(call_id, "search_doctors", run)

    def check_availability(self, call_id: str, doctor_id: str | None, date_str: str | None,
                           time_str: str | None = None) -> dict:
        def run(conn):
            doctor = self._doctor(conn, doctor_id)
            day = self._parse_date(date_str)
            if day < self.now().date():
                raise PastDate("That date has already passed. Please choose a future date.")
            if time_str and time_str.strip():
                target = self._parse_start(f"{day.isoformat()}T{time_str.strip()}", "time")
                self._check_bookable_time(target)
                if self._slot_free(conn, doctor["id"], target.isoformat(timespec="minutes")):
                    slots = [self._slot_dict(target.isoformat(timespec="minutes"))]
                    return {"doctor": doctor["name"], "available": True, "slots": slots}, None
                result = {"doctor": doctor["name"], "available": False,
                          "slots": self._alternatives(conn, doctor["id"], target)}
                if not self._free_slots(conn, doctor["id"], self.now(), day):
                    result["reason"] = self._unavailable_reason(conn, doctor, day)
                return result, None
            if self._hours(day) is None:
                raise ClosedHours(f"The clinic is closed on {day:%A}s.")
            self._check_window(day)
            free = self._free_slots(conn, doctor["id"], self.now(), day)
            if free:
                return {"doctor": doctor["name"], "available": True,
                        "slots": [self._slot_dict(s) for s in free[:MAX_SLOTS_OFFERED]]}, None
            target = datetime.combine(day, time.max.replace(microsecond=0))
            return {"doctor": doctor["name"], "available": False,
                    "reason": self._unavailable_reason(conn, doctor, day),
                    "slots": self._alternatives(conn, doctor["id"], target)}, None

        return self._run(call_id, "check_availability", run)

    def get_clinic_info(self, call_id: str, topic: str | None = None) -> dict:
        def run(conn):
            hours = {}
            for day in db.WEEKDAYS:
                h = self.clinic["hours"][day]
                hours[day] = (f"{_spoken_time(time.fromisoformat(h[0]))} to "
                              f"{_spoken_time(time.fromisoformat(h[1]))}") if h else "closed"
            sections = {
                "hours": {"hours": hours},
                "location": {"address": self.clinic["address"],
                             "notes": self.clinic["location_notes"]},
                "contact": {"name": self.clinic["name"], "phone": self.clinic["phone"]},
                "departments": {"departments": self.clinic["departments"]},
                "policies": {"policies": self.clinic["policies"]},
            }
            key = (topic or "").strip().lower()
            if key in sections:
                return sections[key], None
            return {"name": self.clinic["name"], **{k: v for s in sections.values() for k, v in s.items()}}, None

        return self._run(call_id, "get_clinic_info", run)

    def verify_identity(self, call_id: str, confirmation_code: str | None,
                        phone: str | None) -> dict:
        """Check confirmation code + phone on file. Returns details incl. appointment_id.

        The code is unique and the phone must also match, so the caller's name is not asked
        for: it comes back from the database (patient_name) instead of from speech-to-text.

        Any mismatch gives the same generic error. After MAX_IDENTITY_ATTEMPTS failures in a
        call, every further attempt is refused. Failures are counted from the append-only
        audit log, so they cannot be reset.
        """
        def run(conn):
            _require(confirmation_code=confirmation_code, phone=phone)
            # Format errors are not identity failures: they are checked first, reported
            # specifically, and not counted toward the lockout.
            code = validate_code_format(confirmation_code)
            phone_e164 = self._phone(phone)
            failures = conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE call_id = ? AND operation = 'verify_identity' "
                "AND outcome = ?",
                (call_id, IdentityFailed.code),
            ).fetchone()[0]
            if failures >= MAX_IDENTITY_ATTEMPTS:
                raise IdentityLocked(
                    "I'm not able to verify the appointment on this call. "
                    "I can arrange for a staff member to call you back."
                )
            generic = IdentityFailed("I couldn't verify those details. Please check them and try again.")
            # Both are compared in normalized form (code letters, E.164 phone).
            row = conn.execute(
                "SELECT a.id, p.phone FROM appointments a "
                "JOIN patients p ON p.id = a.patient_id WHERE a.confirmation_code = ?",
                (code,),
            ).fetchone()
            if row is None or phone_e164 != row["phone"]:
                raise generic
            appt = self._appointment(conn, row["id"])
            return {"appointment_id": appt["id"], **self._appointment_details(appt)}, appt["id"]

        return self._run(call_id, "verify_identity", run)

    # ---- booking ------------------------------------------------------------------------

    def _completed_token(self, conn, call_id: str, operation: str, args: dict) -> str | None:
        """Token of an identical request already completed in this call, if any."""
        row = conn.execute(
            "SELECT token FROM confirmation_tokens WHERE call_id = ? AND operation = ? "
            "AND args_hash = ? AND used_at IS NOT NULL",
            (call_id, operation, self._args_hash(args)),
        ).fetchone()
        return row["token"] if row else None

    def propose_booking(self, call_id: str, doctor_id: str | None, start: str | None,
                        patient_name: str | None, phone: str | None) -> dict:
        def run(conn):
            _require(doctor_id=doctor_id, start=start, patient_name=patient_name, phone=phone)
            doctor = self._doctor(conn, doctor_id)
            name = " ".join(patient_name.split())
            if len(db.normalize_name(name).split()) < 2:
                raise InvalidInput("Please give the patient's first and last name.")
            dt = self._parse_start(start)
            args = {"doctor_id": doctor["id"], "start": dt.isoformat(timespec="minutes"),
                    "patient_name": name, "phone": self._phone(phone)}
            readback = (f"{doctor['name']}, {spoken_datetime(dt)}, for {name}, "
                        f"phone number {spoken_phone(args['phone'])}. {CONFIRM_QUESTION}")
            done = self._completed_token(conn, call_id, "book", args)
            if done:  # an LLM retry of a booking that already succeeded in this call
                return {"token": done, "readback": readback, "already_completed": True}, None
            self._check_bookable_time(dt)
            if not self._slot_free(conn, doctor["id"], args["start"]):
                raise SlotUnavailable("That time isn't available.",
                                      alternatives=self._alternatives(conn, doctor["id"], dt))
            return {"token": self._issue_token(conn, call_id, "book", args), "readback": readback}, None

        return self._run(call_id, "propose_booking", run)

    def book_appointment(self, call_id: str, token: str | None, doctor_id: str | None,
                         start: str | None) -> dict:
        def run(conn):
            _require(token=token, doctor_id=doctor_id, start=start)
            start_iso = self._parse_start(start).isoformat(timespec="minutes")
            row = self._consume_token(conn, call_id, token, "book",
                                      {"doctor_id": doctor_id.strip(), "start": start_iso})
            if row["used_at"] is not None:
                return self._stored_result(row)
            args = json.loads(row["args_json"])
            doctor = self._doctor(conn, args["doctor_id"])
            dt = datetime.fromisoformat(args["start"])
            self._check_bookable_time(dt)
            if not self._slot_free(conn, doctor["id"], args["start"]):
                raise SlotUnavailable("Sorry, that time was just taken.",
                                      alternatives=self._alternatives(conn, doctor["id"], dt))
            now_iso = self._utc_iso()
            name_key = db.normalize_name(args["patient_name"])
            conn.execute(
                "INSERT OR IGNORE INTO patients (full_name, name_key, phone, created_at) VALUES (?, ?, ?, ?)",
                (args["patient_name"], name_key, args["phone"], now_iso),
            )
            patient_id = conn.execute("SELECT id FROM patients WHERE name_key = ? AND phone = ?",
                                      (name_key, args["phone"])).fetchone()["id"]
            code = self._new_code(conn)
            end_iso = (dt + timedelta(minutes=self.clinic["slot_minutes"])).isoformat(timespec="minutes")
            try:
                cur = conn.execute(
                    "INSERT INTO appointments (confirmation_code, doctor_id, patient_id, start_at, "
                    "end_at, status, idempotency_key, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 'booked', ?, ?, ?)",
                    (code, doctor["id"], patient_id, args["start"], end_iso,
                     f"{call_id}:book:{row['args_hash']}", now_iso, now_iso),
                )
            except sqlite3.IntegrityError:
                raise SlotUnavailable("Sorry, that time was just taken.",
                                      alternatives=self._alternatives(conn, doctor["id"], dt)) from None
            # appointment_id is internal: the tool layer keeps it in the call's session (a
            # booking made on this call counts as verified) and removes it from the reply.
            result = {"confirmation_code": code, "doctor": doctor["name"], "start": args["start"],
                      "spoken": spoken_datetime(dt), "appointment_id": cur.lastrowid}
            self._complete_token(conn, row["token"], result, cur.lastrowid)
            return dict(result), cur.lastrowid

        return self._run(call_id, "book_appointment", run)

    # ---- reschedule ---------------------------------------------------------------------

    def propose_reschedule(self, call_id: str, appointment_id: int | None,
                           new_start: str | None) -> dict:
        def run(conn):
            appt = self._changeable_appointment(conn, appointment_id)
            dt = self._parse_start(new_start, "new_start")
            new_iso = dt.isoformat(timespec="minutes")
            args = {"appointment_id": appt["id"], "new_start": new_iso}
            done = self._completed_token(conn, call_id, "reschedule", args)
            if done:  # an LLM retry of a reschedule that already succeeded in this call
                return {"token": done, "readback": f"move your appointment to {spoken_datetime(dt)}",
                        "already_completed": True}, appt["id"]
            self._check_bookable_time(dt)
            if new_iso == appt["start_at"]:
                raise InvalidInput("That is already the appointment time.")
            if not self._slot_free(conn, appt["doctor_id"], new_iso):
                raise SlotUnavailable("That time isn't available.",
                                      alternatives=self._alternatives(conn, appt["doctor_id"], dt))
            token = self._issue_token(conn, call_id, "reschedule", args, appt["id"])
            old = spoken_datetime(datetime.fromisoformat(appt["start_at"]))
            readback = (f"I'll move your appointment with {appt['doctor_name']} from {old} to "
                        f"{spoken_datetime(dt)}. {CONFIRM_QUESTION}")
            return {"token": token, "readback": readback}, appt["id"]

        return self._run(call_id, "propose_reschedule", run)

    def reschedule_appointment(self, call_id: str, token: str | None, appointment_id: int | None,
                               new_start: str | None) -> dict:
        def run(conn):
            _require(token=token, new_start=new_start)
            new_iso = self._parse_start(new_start, "new_start").isoformat(timespec="minutes")
            row = self._consume_token(conn, call_id, token, "reschedule",
                                      {"appointment_id": appointment_id, "new_start": new_iso})
            if row["used_at"] is not None:
                return self._stored_result(row)
            appt = self._changeable_appointment(conn, appointment_id)
            dt = datetime.fromisoformat(new_iso)
            self._check_bookable_time(dt)
            if not self._slot_free(conn, appt["doctor_id"], new_iso):
                raise SlotUnavailable("Sorry, that time was just taken.",
                                      alternatives=self._alternatives(conn, appt["doctor_id"], dt))
            end_iso = (dt + timedelta(minutes=self.clinic["slot_minutes"])).isoformat(timespec="minutes")
            try:
                # One statement: the old slot is released and the new one taken together.
                conn.execute(
                    "UPDATE appointments SET start_at = ?, end_at = ?, updated_at = ? "
                    "WHERE id = ? AND status = 'booked'",
                    (new_iso, end_iso, self._utc_iso(), appt["id"]),
                )
            except sqlite3.IntegrityError:
                raise SlotUnavailable("Sorry, that time was just taken.",
                                      alternatives=self._alternatives(conn, appt["doctor_id"], dt)) from None
            result = {"confirmation_code": appt["confirmation_code"], "doctor": appt["doctor_name"],
                      "start": new_iso, "spoken": spoken_datetime(dt)}
            self._complete_token(conn, row["token"], result, appt["id"])
            return dict(result), appt["id"]

        return self._run(call_id, "reschedule_appointment", run)

    # ---- cancellation -------------------------------------------------------------------

    def propose_cancellation(self, call_id: str, appointment_id: int | None) -> dict:
        def run(conn):
            appt = self._changeable_appointment(conn, appointment_id)
            token = self._issue_token(conn, call_id, "cancel", {"appointment_id": appt["id"]}, appt["id"])
            when = spoken_datetime(datetime.fromisoformat(appt["start_at"]))
            return {"token": token,
                    "readback": f"I'll cancel your appointment with {appt['doctor_name']} on {when}. "
                                f"{CONFIRM_QUESTION}"}, appt["id"]

        return self._run(call_id, "propose_cancellation", run)

    def cancel_appointment(self, call_id: str, token: str | None, appointment_id: int | None) -> dict:
        def run(conn):
            _require(token=token)
            row = self._consume_token(conn, call_id, token, "cancel", {"appointment_id": appointment_id})
            if row["used_at"] is not None:
                return self._stored_result(row)
            appt = self._changeable_appointment(conn, appointment_id)
            conn.execute("UPDATE appointments SET status = 'cancelled', updated_at = ? WHERE id = ?",
                         (self._utc_iso(), appt["id"]))
            result = {"cancelled": True, "confirmation_code": appt["confirmation_code"],
                      "doctor": appt["doctor_name"],
                      "spoken": spoken_datetime(datetime.fromisoformat(appt["start_at"]))}
            self._complete_token(conn, row["token"], result, appt["id"])
            return dict(result), appt["id"]

        return self._run(call_id, "cancel_appointment", run)

    # ---- handoff ------------------------------------------------------------------------

    def record_callback(self, call_id: str, name: str | None, phone: str | None,
                        reason: str | None) -> dict:
        def run(conn):
            _require(name=name, phone=phone, reason=reason)
            phone_e164 = self._phone(phone)
            conn.execute(
                "INSERT INTO callback_requests (call_id, name, phone, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (call_id, " ".join(name.split()), phone_e164, reason.strip()[:500], self._utc_iso()),
            )
            return {"transferred": False, "callback_recorded": True}, None

        return self._run(call_id, "transfer_to_staff", run)
