"""Ready-made Practice stories, so most stories cost no AI call and no wait.

Order a story is served in (routers/practice.py):
  1. this learner's stories written ahead in the background ("ready"),
  2. the shared bank: stories written once, offline (scripts/build_story_bank.py,
     data/references/story_bank.json), whose signs are ALL ones the learner has
     learned and which they haven't been shown yet,
  3. only then a live AI call.
After serving, the learner's ready queue is topped up in the background
(fill_ready), and it is first filled when they learn their 5th sign
(routers/coach_frames.py), so stories are waiting the first time they open Practice.
"""
import asyncio
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

from db.models import PracticeStory, Sign, SignProgress
from db.session import SessionLocal

logger = logging.getLogger(__name__)

BANK_PATH = Path(__file__).resolve().parents[3] / "data/references/story_bank.json"
READY_TARGET = 2          # stories kept ready per learner
_bank: list[dict] | None = None
_bank_mtime = 0.0
_filling: set[int] = set()   # learners whose ready queue is being filled right now


def bank() -> list[dict]:
    """The bank, re-read when the file changes (scripts/build_story_bank.py adds to it)."""
    global _bank, _bank_mtime
    try:
        m = BANK_PATH.stat().st_mtime
    except OSError:
        return []
    if _bank is None or m != _bank_mtime:
        try:
            _bank, _bank_mtime = json.loads(BANK_PATH.read_text())["stories"], m
        except (OSError, ValueError, KeyError):
            _bank = _bank or []
    return _bank


def signs_of(story: dict) -> list[str]:
    return [g.lower() for s in story["sentences"] for g in s["gloss"]]


def fitting(learned: set[str], seen_keys: set[str]) -> list[dict]:
    """Bank stories made only of learned signs, not shown to this learner yet."""
    return [b for b in bank() if b["key"] not in seen_keys and set(signs_of(b)) <= learned]


def pick_from_bank(learned: set[str], seen_keys: set[str]) -> dict | None:
    fits = fitting(learned, seen_keys)
    if not fits:
        return None
    # prefer stories that use more of what the learner knows (more practice per story)
    fits.sort(key=lambda b: -len(set(signs_of(b))))
    return random.choice(fits[: max(5, len(fits) // 4)])


def learned_signs(db, user_id: int, usable: set[str]) -> list[str]:
    rows = (db.query(Sign.gloss).join(SignProgress, SignProgress.sign_id == Sign.id)
            .filter(SignProgress.user_id == user_id, SignProgress.completed.is_(True)).all())
    return sorted(g.lower() for (g,) in rows if g.lower() in usable)


def schedule_fill(user_id: int, usable: set[str], min_signs: int, learned_override: list[str] | None = None) -> None:
    """Top up this learner's ready stories in the background (no-op if already running)."""
    if user_id in _filling:
        return
    _filling.add(user_id)

    async def run():
        try:
            await fill_ready(user_id, usable, min_signs, learned_override)
        except Exception:  # noqa: BLE001 -- background work must never break anything
            logger.exception("filling ready stories failed")
        finally:
            _filling.discard(user_id)
    try:
        asyncio.get_running_loop().create_task(run())
    except RuntimeError:
        _filling.discard(user_id)


async def fill_ready(user_id: int, usable: set[str], min_signs: int, learned_override: list[str] | None = None) -> int:
    """Write AI stories ahead until READY_TARGET are waiting, counting unseen bank stories
    that fit as ready too (they're free). Returns how many were written."""
    from services import story_service
    if not story_service.enabled():
        return 0
    written = 0
    for _ in range(READY_TARGET):
        with SessionLocal() as db:
            learned = learned_override if learned_override is not None else learned_signs(db, user_id, usable)
            if len(learned) < min_signs:
                return written
            mine = db.query(PracticeStory).filter(PracticeStory.user_id == user_id).all()
            seen_keys = {s.bank_key for s in mine if s.bank_key}
            waiting = sum(1 for s in mine if s.ready) + len(fitting(set(learned), seen_keys))
            if waiting >= READY_TARGET:
                return written
            recent = sorted(mine, key=lambda s: s.created_at or datetime.min.replace(tzinfo=timezone.utc))[-6:]
            avoid = [s.title + ": " + " / ".join(" ".join(x["gloss"]) for x in json.loads(s.content)["sentences"]) for s in recent]
        try:
            story = await story_service.write_story(learned, None, avoid)
        except RuntimeError as e:
            logger.info("ready story not written (%s)", e)
            return written
        with SessionLocal() as db:
            db.add(PracticeStory(user_id=user_id, title=story["title"], source="ai", ready=True,
                                 content=json.dumps({"sentences": story["sentences"], "structure": story["structure"]})))
            db.commit()
        written += 1
        logger.info("ready story written for user %s (%s)", user_id, story["title"])
    return written
