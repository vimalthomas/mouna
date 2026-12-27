import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from auth.schemas import LoginRequest, RefreshRequest, SignupRequest, TokenResponse, UserPublic
from auth.security import (
    _create_token,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from config import settings
from db.models import Participant, ParticipantCode, User
from services import access
from db.session import get_db

router = APIRouter(prefix="/auth", tags=["auth"])


def _token_response(user: User) -> TokenResponse:
    subject = str(user.id)
    return TokenResponse(
        access_token=create_access_token(subject),
        refresh_token=create_refresh_token(subject),
        user=UserPublic.model_validate(user),
    )


@router.post("/signup", response_model=TokenResponse)
def signup(payload: SignupRequest, db: Session = Depends(get_db)) -> TokenResponse:
    if payload.email.lower().endswith("@" + access.PARTICIPANT_DOMAIN):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="That email can't be used.")
    if settings.allow_guest and not access.is_admin(User(email=payload.email)):
        # the public demo runs in guest mode: only study admins can make an account there
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Sign-up is closed on the demo. Study participants: use your code.")
    existing = db.query(User).filter(User.email == payload.email).first()
    if existing is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    user = User(
        email=payload.email,
        hashed_password=hash_password(payload.password),
        name=payload.name,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return _token_response(user)


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = db.query(User).filter(User.email == payload.email).first()
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    if settings.allow_guest and not access.is_admin(user):
        # the public demo: everyone else is a guest, and study participants come in with their code
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Sign-in is for the study team. Study participants: enter your code in Profile.")
    return _token_response(user)


@router.post("/refresh", response_model=TokenResponse)
def refresh(payload: RefreshRequest, db: Session = Depends(get_db)) -> TokenResponse:
    try:
        token_payload = decode_token(payload.refresh_token, expected_type="refresh")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

    user = db.query(User).filter(User.id == int(token_payload["sub"])).first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User no longer exists")
    p = access.participant_for(db, user)
    if p is not None:
        # a participant's session ends when the session token from their code ends: no extending it
        if not p.active:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="This participant is no longer active")
        return TokenResponse(access_token=create_access_token(str(user.id)), refresh_token=payload.refresh_token,
                             user=UserPublic.model_validate(user))
    return _token_response(user)


# ---- study participants: one-time codes ----
_failures: dict[str, deque] = defaultdict(deque)
_MAX_FAILS, _WINDOW = 20, 15 * 60   # 20 wrong codes per 15 minutes per address (a lab may share one address)


class ParticipantLogin(BaseModel):
    code: str = Field(min_length=4, max_length=40)


@router.post("/participant", response_model=TokenResponse)
def participant_login(body: ParticipantLogin, request: Request, db: Session = Depends(get_db)) -> TokenResponse:
    ip = request.client.host if request.client else "?"
    fails, now_s = _failures[ip], time.monotonic()
    while fails and now_s - fails[0] > _WINDOW:
        fails.popleft()
    if len(fails) >= _MAX_FAILS:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many tries. Wait a few minutes and ask the study team for help.")
    now = datetime.now(timezone.utc)
    norm = access.normalise(body.code)
    code = db.query(ParticipantCode).filter(ParticipantCode.code == norm).first() if norm else None
    p = db.get(Participant, code.participant_id) if code else None
    ok = (code is not None and p is not None and p.active and not code.cancelled and code.used_at is None
          and access.aware(code.expires_at) > now)
    if not ok:
        fails.append(now_s)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="That code didn't work. Codes work once; ask the study team for a new one.")
    code.used_at, p.last_login_at = now, now
    db.commit()
    user = db.get(User, p.user_id)
    subject = str(user.id)
    return TokenResponse(access_token=create_access_token(subject),
                         refresh_token=_create_token(subject, "refresh", timedelta(hours=settings.participant_session_hours)),
                         user=UserPublic.model_validate(user))
