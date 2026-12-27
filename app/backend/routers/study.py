"""Study admin: participants (P1, P2, ...) and their one-time sign-in codes.

Only admins (ADMIN_EMAILS) can see or make codes. Before each session the admin
makes a fresh code for the participant; it works once, expires, and cancels any
older unused code for the same participant."""
import re
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from auth.dependencies import get_current_user
from auth.security import hash_password
from db.models import Attempt, Participant, ParticipantCode, SignProgress, User
from db.session import get_db
from services import access, study, study_session

router = APIRouter(prefix="/study", tags=["study"])


def _admin(user: User = Depends(get_current_user)) -> User:
    if not access.is_admin(user):
        raise HTTPException(403, "Only study admins can manage participants.")
    return user


def _current_code(db: Session, pid: int) -> ParticipantCode | None:
    now = datetime.now(timezone.utc)
    c = (db.query(ParticipantCode).filter(ParticipantCode.participant_id == pid, ParticipantCode.used_at.is_(None),
                                          ParticipantCode.cancelled.is_(False))
         .order_by(ParticipantCode.id.desc()).first())
    return c if c and access.aware(c.expires_at) > now else None


def _row(db: Session, p: Participant) -> dict:
    code = _current_code(db, p.id)
    attempts = db.query(func.count(Attempt.id)).filter(Attempt.user_id == p.user_id).scalar() or 0
    learned = db.query(func.count(SignProgress.id)).filter(SignProgress.user_id == p.user_id, SignProgress.completed.is_(True)).scalar() or 0
    return {"id": p.id, "label": p.label, "ai_enabled": p.ai_enabled, "active": p.active,
            "created_at": p.created_at, "last_login_at": p.last_login_at, "attempts": attempts, "signs_learned": learned,
            "code": {"code": code.code, "expires_at": code.expires_at} if code else None,
            "study": {b: {"set": a["set"], "title": a["title"]} for b, a in (study.assignment(p.label) or {}).items() if b in ("dictionary", "mouna")},
            "session": study_session.summary(db, p.id)}


def _num(label: str) -> int:
    m = re.search(r"(\d+)$", label)
    return int(m.group(1)) if m else 0


@router.get("/participants")
def list_participants(_: User = Depends(_admin), db: Session = Depends(get_db)) -> list[dict]:
    ps = sorted(db.query(Participant).all(), key=lambda p: _num(p.label))
    return [_row(db, p) for p in ps]


class CreateIn(BaseModel):
    count: int = Field(1, ge=1, le=100)


@router.post("/participants")
def create_participants(body: CreateIn, _: User = Depends(_admin), db: Session = Depends(get_db)) -> list[dict]:
    nxt = max([_num(p.label) for p in db.query(Participant).all()] or [0]) + 1
    made = []
    for k in range(body.count):
        label = f"P{nxt + k}"
        email = f"{label.lower()}@{access.PARTICIPANT_DOMAIN}"
        if db.query(User).filter(User.email == email).first():
            raise HTTPException(409, f"An account for {label} already exists.")
        user = User(email=email, name=label, hashed_password=hash_password(secrets.token_urlsafe(32)))
        db.add(user)
        db.flush()
        p = Participant(label=label, user_id=user.id)
        db.add(p)
        made.append(p)
    db.commit()
    return [_row(db, p) for p in made]


class CodeIn(BaseModel):
    valid_hours: int = Field(24, ge=1, le=24 * 30)


@router.post("/participants/{pid}/code")
def new_code(pid: int, body: CodeIn, _: User = Depends(_admin), db: Session = Depends(get_db)) -> dict:
    p = db.get(Participant, pid)
    if p is None:
        raise HTTPException(404, "No such participant.")
    # one live code at a time: cancel the unused ones
    db.query(ParticipantCode).filter(ParticipantCode.participant_id == pid, ParticipantCode.used_at.is_(None),
                                     ParticipantCode.cancelled.is_(False)).update({"cancelled": True})
    taken = {c for (c,) in db.query(ParticipantCode.code).all()}
    code = access.new_code()
    while code in taken:
        code = access.new_code()
    db.add(ParticipantCode(participant_id=pid, code=code,
                           expires_at=datetime.now(timezone.utc) + timedelta(hours=body.valid_hours)))
    db.commit()
    return _row(db, p)


class UpdateIn(BaseModel):
    ai_enabled: bool | None = None
    active: bool | None = None


@router.patch("/participants/{pid}")
def update(pid: int, body: UpdateIn, _: User = Depends(_admin), db: Session = Depends(get_db)) -> dict:
    p = db.get(Participant, pid)
    if p is None:
        raise HTTPException(404, "No such participant.")
    if body.ai_enabled is not None:
        p.ai_enabled = body.ai_enabled
    if body.active is not None:
        p.active = body.active
        if not body.active:   # a deactivated participant's unused code dies too
            db.query(ParticipantCode).filter(ParticipantCode.participant_id == pid, ParticipantCode.used_at.is_(None)).update({"cancelled": True})
    db.commit()
    return _row(db, p)


# ---- the in-app study session ----

def _me_participant(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> Participant:
    p = access.participant_for(db, user)
    if p is None:
        raise HTTPException(403, "The study is for participants signed in with their code.")
    return p


@router.get("/me")
def my_session(p: Participant = Depends(_me_participant), db: Session = Depends(get_db)) -> dict:
    return study_session.state(db, p)


class StepIn(BaseModel):
    step: str
    answers: dict = Field(default_factory=dict)


@router.post("/me/step")
def submit_step(body: StepIn, p: Participant = Depends(_me_participant), db: Session = Depends(get_db)) -> dict:
    try:
        return study_session.submit(db, p, body.step, body.answers)
    except study_session.StepError as e:
        raise HTTPException(400, str(e))


@router.get("/protocol")
def protocol_steps(_: User = Depends(_admin)) -> list[dict]:
    return [{"id": s["id"], "title": s["title"]} for s in study_session.protocol()["steps"]]


@router.get("/participants/{pid}/answers")
def participant_answers(pid: int, _: User = Depends(_admin), db: Session = Depends(get_db)) -> dict:
    p = db.get(Participant, pid)
    if p is None:
        raise HTTPException(404, "No such participant.")
    return {"label": p.label, "session": study_session.summary(db, pid), "answers": study_session.answers(db, pid)}


class MoveIn(BaseModel):
    step: str


@router.post("/participants/{pid}/step")
def move_step(pid: int, body: MoveIn, _: User = Depends(_admin), db: Session = Depends(get_db)) -> dict:
    p = db.get(Participant, pid)
    if p is None:
        raise HTTPException(404, "No such participant.")
    try:
        study_session.move(db, p, body.step)
    except study_session.StepError as e:
        raise HTTPException(400, str(e))
    return _row(db, p)


@router.get("/answers.csv")
def answers_csv(_: User = Depends(_admin), db: Session = Depends(get_db)):
    import csv
    import io
    from fastapi.responses import Response
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["participant", "step", "key", "value", "saved_at"])
    w.writerows(study_session.export_rows(db))
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=mouna_study_answers.csv"})
