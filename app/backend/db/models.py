from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    avatar_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # v5: which hand the learner signs with ("right" | "left"); the examples are mirrored for left
    dominant_hand: Mapped[str] = mapped_column(String(5), default="right", server_default="right", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    attempts: Mapped[list["Attempt"]] = relationship(back_populates="user")
    sign_progress: Mapped[list["SignProgress"]] = relationship(back_populates="user")


class Sign(Base):
    __tablename__ = "signs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    gloss: Mapped[str] = mapped_column(String(100), unique=True, index=True, nullable=False)

    attempts: Mapped[list["Attempt"]] = relationship(back_populates="sign")
    progress: Mapped[list["SignProgress"]] = relationship(back_populates="sign")


class Attempt(Base):
    __tablename__ = "attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    sign_id: Mapped[int] = mapped_column(ForeignKey("signs.id"), index=True, nullable=False)
    session_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    correct: Mapped[bool] = mapped_column(Boolean, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    # the coach (services/coach_policy.py): what this try's checks said, and what the coach said back
    parts: Mapped[str | None] = mapped_column(Text, nullable=True)          # JSON {part: ok|miss|unsure}
    verdict: Mapped[str | None] = mapped_column(String(16), nullable=True)
    coach_kind: Mapped[str | None] = mapped_column(String(16), nullable=True)
    coach_focus: Mapped[str | None] = mapped_column(String(16), nullable=True)
    coach_source: Mapped[str | None] = mapped_column(String(12), nullable=True)   # template | ai | none
    coach_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    user: Mapped["User"] = relationship(back_populates="attempts")
    sign: Mapped["Sign"] = relationship(back_populates="attempts")


class SignProgress(Base):
    __tablename__ = "sign_progress"
    __table_args__ = (UniqueConstraint("user_id", "sign_id", name="uq_sign_progress_user_sign"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    sign_id: Mapped[int] = mapped_column(ForeignKey("signs.id"), index=True, nullable=False)
    total_attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    correct_attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    user: Mapped["User"] = relationship(back_populates="sign_progress")
    sign: Mapped["Sign"] = relationship(back_populates="progress")


class PracticeStory(Base):
    """v5: a short story written for a learner from their learned signs (Practice tab)."""
    __tablename__ = "practice_stories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)   # JSON: sentences (english + gloss), structure notes
    # "bank" = from the shared pre-written bank (no AI call); "ai" = written for this learner
    source: Mapped[str] = mapped_column(String(8), default="ai", server_default="ai", nullable=False)
    bank_key: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # written ahead in the background and not shown yet (the learner's "ready" stories)
    ready: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0", nullable=False)
    shown_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)


class SentenceAttempt(Base):
    """v5: one try at signing a story's sentence(s), graded sign by sign."""
    __tablename__ = "sentence_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    story_id: Mapped[int | None] = mapped_column(ForeignKey("practice_stories.id"), nullable=True)
    english: Mapped[str] = mapped_column(Text, nullable=False)
    gloss: Mapped[str] = mapped_column(String(500), nullable=False)   # signs in order, space-separated
    results: Mapped[str] = mapped_column(Text, nullable=False)        # JSON: [{sign, verdict}]
    signs_good: Mapped[int] = mapped_column(Integer, nullable=False)
    signs_total: Mapped[int] = mapped_column(Integer, nullable=False)
    all_good: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)



class Participant(Base):
    """A study participant (P1, P2, ...). Has its own profile (a User row with a
    placeholder email nobody can sign in with) and signs in only with a one-time
    code that a study admin makes before each session."""
    __tablename__ = "participants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    label: Mapped[str] = mapped_column(String(20), unique=True, index=True, nullable=False)   # "P1"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), unique=True, nullable=False)
    ai_enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default="1", nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="1", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ParticipantCode(Base):
    """A one-time sign-in code for one participant. Used once, then dead; making a
    new one cancels any unused older code for the same participant."""
    __tablename__ = "participant_codes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    participant_id: Mapped[int] = mapped_column(ForeignKey("participants.id"), index=True, nullable=False)
    code: Mapped[str] = mapped_column(String(16), unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cancelled: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0", nullable=False)


class StudySession(Base):
    """Where a participant is in the in-app study (services/study_session.py): one row each."""
    __tablename__ = "study_sessions"

    participant_id: Mapped[int] = mapped_column(ForeignKey("participants.id"), primary_key=True)
    step: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="active", nullable=False)   # active | ineligible | done
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    step_started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class StudyAnswer(Base):
    """One answer (or task log) for one study step. value is JSON."""
    __tablename__ = "study_answers"
    __table_args__ = (UniqueConstraint("participant_id", "step", "key", name="uq_study_answer"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    participant_id: Mapped[int] = mapped_column(ForeignKey("participants.id"), index=True, nullable=False)
    step: Mapped[str] = mapped_column(String(32), nullable=False)
    key: Mapped[str] = mapped_column(String(64), nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
