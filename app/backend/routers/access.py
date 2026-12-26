"""Study access codes: admins make them, participants redeem one to switch on
the AI features (AI-worded coach messages, chat, AI-written stories)."""
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from auth.dependencies import get_current_user
from db.models import AccessCode, User
from db.session import get_db
from services import access, coach_writer, story_service

router = APIRouter(prefix="/access", tags=["access"])


def _require_admin(user: User = Depends(get_current_user)) -> User:
    if not access.is_admin(user):
        raise HTTPException(403, "Only study admins can manage codes.")
    return user


@router.get("/me")
def me(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    code = access.active_code(db, user)
    return {
        "admin": access.is_admin(user),
        "ai": access.ai_allowed(db, user),
        "code": code.code if code else None,
        "label": code.label if code else None,
        # whether the server can actually run them (keys set)
        "server": {"coach": coach_writer.ai_enabled(), "stories": story_service.enabled()},
    }


class RedeemIn(BaseModel):
    code: str = Field(min_length=4, max_length=40)


@router.post("/redeem")
def redeem(body: RedeemIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    from auth.dependencies import GUEST_EMAIL
    if (user.email or "").lower() == GUEST_EMAIL:
        raise HTTPException(400, "Create an account first, then add your code in Profile.")
    norm = access.normalise(body.code)
    row = db.query(AccessCode).filter(AccessCode.code == norm).first() if norm else None
    if row is None or row.revoked:
        raise HTTPException(404, "That code isn't valid. Check it and try again.")
    if row.expires_at and access._aware(row.expires_at) < datetime.now(timezone.utc):
        raise HTTPException(410, "That code has expired.")
    if row.redeemed_by == user.id:
        return {"ok": True, "label": row.label}
    if row.redeemed_by is not None:
        raise HTTPException(409, "That code has already been used.")
    if access.active_code(db, user) is not None:
        raise HTTPException(409, "Your account already has a code.")
    row.redeemed_by, row.redeemed_at = user.id, datetime.now(timezone.utc)
    db.commit()
    return {"ok": True, "label": row.label}


class CreateIn(BaseModel):
    count: int = Field(1, ge=1, le=100)
    label_prefix: str = Field("P", max_length=20)   # P -> P01, P02, ...
    start_at: int = Field(1, ge=0, le=9999)
    expires_days: int | None = Field(None, ge=1, le=730)


def _row(c: AccessCode, names: dict[int, str]) -> dict:
    return {"id": c.id, "code": c.code, "label": c.label, "created_at": c.created_at, "revoked": c.revoked,
            "expires_at": c.expires_at, "redeemed_at": c.redeemed_at,
            "redeemed_by": names.get(c.redeemed_by) if c.redeemed_by else None}


@router.get("/codes")
def list_codes(_: User = Depends(_require_admin), db: Session = Depends(get_db)) -> list[dict]:
    codes = db.query(AccessCode).order_by(AccessCode.id.desc()).all()
    ids = {c.redeemed_by for c in codes if c.redeemed_by}
    names = {u.id: (u.name or u.email) for u in db.query(User).filter(User.id.in_(ids)).all()} if ids else {}
    return [_row(c, names) for c in codes]


@router.post("/codes")
def create_codes(body: CreateIn, admin: User = Depends(_require_admin), db: Session = Depends(get_db)) -> list[dict]:
    existing = {c for (c,) in db.query(AccessCode.code).all()}
    expires = datetime.now(timezone.utc) + timedelta(days=body.expires_days) if body.expires_days else None
    width = max(2, len(str(body.start_at + body.count - 1)))
    made = []
    for k in range(body.count):
        code = access.new_code()
        while code in existing:
            code = access.new_code()
        existing.add(code)
        label = f"{body.label_prefix}{str(body.start_at + k).zfill(width)}" if body.label_prefix else ""
        row = AccessCode(code=code, label=label, created_by=admin.id, expires_at=expires)
        db.add(row)
        made.append(row)
    db.commit()
    return [_row(c, {}) for c in made]


@router.post("/codes/{code_id}/revoke")
def revoke(code_id: int, _: User = Depends(_require_admin), db: Session = Depends(get_db)) -> dict:
    row = db.get(AccessCode, code_id)
    if row is None:
        raise HTTPException(404, "No such code.")
    row.revoked = True
    db.commit()
    return {"ok": True}
