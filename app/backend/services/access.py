"""Who may use the AI features.

The AI-worded coach messages, free-form chat and AI-written stories cost money
per call, so in the study they are switched on per participant: an admin makes
codes on the Study codes page, a participant redeems one in Profile. Admins
(ADMIN_EMAILS) always have access. Everyone else -- and the shared guest of the
public demo -- keeps the app's own feedback and ready-made stories.
"""
import secrets
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from config import settings
from db.models import AccessCode, User

# no 0/O, 1/I/L: easy to read out or copy by hand
_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"


def admin_emails() -> set[str]:
    return {e.strip().lower() for e in settings.admin_emails.split(",") if e.strip()}


def is_admin(user: User | None) -> bool:
    return bool(user and user.email and user.email.lower() in admin_emails())


def active_code(db: Session, user: User | None) -> AccessCode | None:
    if user is None:
        return None
    code = db.query(AccessCode).filter(AccessCode.redeemed_by == user.id, AccessCode.revoked.is_(False)).first()
    if code and code.expires_at and _aware(code.expires_at) < datetime.now(timezone.utc):
        return None
    return code


def ai_allowed(db: Session, user: User | None) -> bool:
    """True if this learner may use the AI features (a key must still be set for them to run)."""
    from auth.dependencies import GUEST_EMAIL  # local import: avoids an import cycle
    if user is None or (user.email or "").lower() == GUEST_EMAIL:
        return False
    return is_admin(user) or active_code(db, user) is not None


def new_code() -> str:
    raw = "".join(secrets.choice(_ALPHABET) for _ in range(8))
    return f"MOUNA-{raw[:4]}-{raw[4:]}"


def normalise(code: str) -> str:
    c = "".join(ch for ch in (code or "").upper() if ch.isalnum())
    if c.startswith("MOUNA"):
        c = c[5:]
    return f"MOUNA-{c[:4]}-{c[4:8]}" if len(c) == 8 else ""


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
