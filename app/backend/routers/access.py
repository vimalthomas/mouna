"""What this learner may use: admin rights, AI features, and (for study participants) their label."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from auth.dependencies import get_current_user
from db.models import User
from db.session import get_db
from services import access, coach_writer, study
from services import story_service

router = APIRouter(prefix="/access", tags=["access"])


@router.get("/me")
def me(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    p = access.participant_for(db, user)
    return {
        "admin": access.is_admin(user),
        "ai": access.ai_allowed(db, user),
        "participant": p.label if p else None,
        "study": study.assignment(p.label) if p else None,
        # whether the server can actually run them (keys set)
        "server": {"coach": coach_writer.ai_enabled(), "stories": story_service.enabled()},
    }
