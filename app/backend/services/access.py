"""Who may use the AI features, and study participants' one-time sign-in codes.

The AI-worded coach messages, free-form chat and AI-written stories cost money
per call. They run for study admins (ADMIN_EMAILS) and for study participants
whose AI switch is on. Everyone else -- including the public demo's shared
guest -- keeps the app's own feedback and the ready-made story bank.

Participants (P1, P2, ...) never get an email or password: a study admin makes
a fresh one-time code before each session, and the code signs the participant
into their own profile.
"""
import secrets
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from config import settings
from db.models import Participant, User

PARTICIPANT_DOMAIN = "participants.mouna"   # placeholder emails; nobody can sign in with them
# no 0/O, 1/I/L: easy to read out or type from a sheet
_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"


def admin_emails() -> set[str]:
    return {e.strip().lower() for e in settings.admin_emails.split(",") if e.strip()}


def is_admin(user: User | None) -> bool:
    return bool(user and user.email and user.email.lower() in admin_emails())


def participant_for(db: Session, user: User | None) -> Participant | None:
    if user is None or not (user.email or "").lower().endswith("@" + PARTICIPANT_DOMAIN):
        return None
    return db.query(Participant).filter(Participant.user_id == user.id).first()


def ai_allowed(db: Session, user: User | None) -> bool:
    """True if this learner may use the AI features (a key must still be set for them to run)."""
    if user is None:
        return False
    if is_admin(user) or settings.ai_for_everyone:
        return True
    p = participant_for(db, user)
    return bool(p and p.active and p.ai_enabled)


def new_code() -> str:
    raw = "".join(secrets.choice(_ALPHABET) for _ in range(8))
    return f"{raw[:4]}-{raw[4:]}"


def normalise(code: str) -> str:
    c = "".join(ch for ch in (code or "").upper() if ch.isalnum())
    return f"{c[:4]}-{c[4:]}" if len(c) == 8 else ""


def aware(dt: datetime | None) -> datetime | None:
    return dt if dt is None or dt.tzinfo else dt.replace(tzinfo=timezone.utc)
