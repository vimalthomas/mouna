"""The in-app study session: overview -> consent -> age screener -> background ->
starting point -> Study 1/2 (Dictionary) -> Phase 3/4 (Mouna) -> recall -> final questions.

The steps, their text and questions live in data/references/study_protocol.json, so the
wording can change without touching code. Answers are stored per participant and step
(StudyAnswer). No video is stored: the session is recorded on Zoom.
"""
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from sqlalchemy import func
from sqlalchemy.orm import Session

from db.models import Attempt, Participant, ParticipantCode, Sign, StudyAnswer, StudySession
from services import access, study

PROTOCOL_PATH = Path(__file__).resolve().parents[3] / "data/references/study_protocol.json"


@lru_cache(maxsize=1)
def protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text())


def step_ids() -> list[str]:
    return [s["id"] for s in protocol()["steps"]]


def _set(key: str) -> dict:
    return study.materials()["sets"][key]


def resolved_steps(label: str) -> list[dict]:
    """The protocol's steps with this participant's signs and stories filled in."""
    a = study.assignment(label) or {}
    out = []
    for s in protocol()["steps"]:
        s = dict(s)
        src = s.get("signs_from")
        if src == "all":
            s["signs"] = a["dictionary"]["signs"] + a["mouna"]["signs"]
        elif src in ("dictionary", "mouna"):
            s["signs"] = a[src]["signs"]
        if s.get("story_from"):
            st = _set(a[s["story_from"]]["set"])
            s["story"] = {"title": st["title"], "sentences": st["sentences"]}
        if s["kind"] == "recall":
            s["signs"] = protocol()["recall_order"]
            s["stories"] = [{"title": _set(k)["title"], "sentences": _set(k)["sentences"]} for k in ("A", "B")]
        out.append(s)
    return out


def _now() -> datetime:
    return datetime.now(timezone.utc)


def get_or_start(db: Session, p: Participant) -> StudySession:
    ss = db.get(StudySession, p.id)
    if ss is None:
        ss = StudySession(participant_id=p.id, step=step_ids()[0], status="active", started_at=_now(), step_started_at=_now())
        db.add(ss)
        db.commit()
    return ss


def answers(db: Session, pid: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for a in db.query(StudyAnswer).filter(StudyAnswer.participant_id == pid).all():
        out.setdefault(a.step, {})[a.key] = json.loads(a.value)
    return out


def tries(db: Session, p: Participant, ss: StudySession, signs: list[str]) -> dict[str, int]:
    """Phase 3: tries per sign since the step began (the coach saves one Attempt per try)."""
    rows = (db.query(Sign.gloss, func.count(Attempt.id)).join(Attempt, Attempt.sign_id == Sign.id)
            .filter(Attempt.user_id == p.user_id, Attempt.created_at >= access.aware(ss.step_started_at))
            .group_by(Sign.gloss).all())
    got = {g.lower(): n for g, n in rows}
    return {s: got.get(s.lower(), 0) for s in signs}


def state(db: Session, p: Participant) -> dict:
    ss = get_or_start(db, p)
    steps = resolved_steps(p.label)
    cur = next((s for s in steps if s["id"] == ss.step), steps[0])
    out = {"participant": p.label, "status": ss.status, "step": ss.step, "steps": steps,
           "answers": answers(db, p.id), "messages": {k: protocol()[k] for k in ("ineligible", "declined")}}
    if cur["kind"] == "app" and cur.get("signs"):
        out["tries"] = tries(db, p, ss, cur["signs"])
    return out


def _put(db: Session, pid: int, step: str, key: str, value) -> None:
    row = db.query(StudyAnswer).filter_by(participant_id=pid, step=step, key=key).first()
    if row is None:
        db.add(StudyAnswer(participant_id=pid, step=step, key=key, value=json.dumps(value)))
    else:
        row.value = json.dumps(value)
        row.created_at = _now()


def _end_access(db: Session, p: Participant) -> None:
    """Not eligible / declined: the participant is signed out and their codes stop working (data kept)."""
    p.active = False
    db.query(ParticipantCode).filter(ParticipantCode.participant_id == p.id, ParticipantCode.used_at.is_(None)).update({"cancelled": True})


class StepError(ValueError):
    pass


def submit(db: Session, p: Participant, step_id: str, data: dict) -> dict:
    """Save this step's answers and move on. Only the current step can be submitted."""
    ss = get_or_start(db, p)
    if ss.status != "active":
        raise StepError("This study session has ended.")
    if step_id != ss.step:
        raise StepError("That step is not the current one.")
    steps = {s["id"]: s for s in resolved_steps(p.label)}
    s = steps[step_id]
    data = dict(data or {})
    if s["kind"] == "form":
        for q in s["questions"]:
            v = data.get(q["key"])
            if q["type"] != "text" and v in (None, ""):
                raise StepError("Please answer every question.")
            if q.get("required") and not str(v or "").strip():
                raise StepError("Please answer every question.")
    for k, v in data.items():
        _put(db, p.id, step_id, str(k)[:64], v)
    _put(db, p.id, step_id, "_seconds", round((_now() - access.aware(ss.step_started_at)).total_seconds()))

    if s["kind"] == "consent":
        if not all(data.get(a["key"]) is True for a in s["agree"]):
            ss.status, ss.finished_at = "declined", _now()
            _end_access(db, p)
    if s.get("screener"):
        if any(data.get(k) != v for k, v in s["eligible_if"].items()):
            ss.status, ss.finished_at = "ineligible", _now()
            _end_access(db, p)

    if ss.status == "active":
        ids = step_ids()
        ss.step = ids[min(ids.index(step_id) + 1, len(ids) - 1)]
        ss.step_started_at = _now()
        if steps[ss.step]["kind"] == "end":
            ss.status, ss.finished_at = "done", _now()
    db.commit()
    return state(db, p) if p.active else {"status": ss.status, "step": ss.step, "messages": {k: protocol()[k] for k in ("ineligible", "declined")}}


def move(db: Session, p: Participant, step_id: str) -> None:
    """Admin: put a participant on any step (fixing a mistake, or a restart)."""
    if step_id not in step_ids():
        raise StepError("No such step.")
    ss = get_or_start(db, p)
    ss.step, ss.step_started_at, ss.status, ss.finished_at = step_id, _now(), "active", None
    db.commit()


def summary(db: Session, pid: int) -> dict | None:
    ss = db.get(StudySession, pid)
    if ss is None:
        return None
    titles = {s["id"]: s["title"] for s in protocol()["steps"]}
    ids = step_ids()
    return {"step": ss.step, "title": titles.get(ss.step, ss.step), "status": ss.status,
            "n": ids.index(ss.step) + 1 if ss.step in ids else 0, "of": len(ids)}


def export_rows(db: Session) -> list[list]:
    """One row per answer: participant, step, key, value, time (for the admin CSV)."""
    labels = {p.id: p.label for p in db.query(Participant).all()}
    order = {s: i for i, s in enumerate(step_ids())}
    rows = db.query(StudyAnswer).all()
    rows.sort(key=lambda a: (labels.get(a.participant_id, ""), order.get(a.step, 99), a.key))
    return [[labels.get(a.participant_id, a.participant_id), a.step, a.key,
             (lambda v: v if isinstance(v, str) else json.dumps(v))(json.loads(a.value)), a.created_at.isoformat() if a.created_at else ""]
            for a in rows]
