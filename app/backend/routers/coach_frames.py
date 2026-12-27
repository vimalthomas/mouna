import asyncio
import json
import logging
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from auth.dependencies import get_current_user_ws
from db.session import SessionLocal
from services import access, coach, coach_writer, hand_count_judge
from services.coach_policy import decide, opening
from services.attempts_service import record_attempt
from services.coaching_session import CoachingSession
from services.keypoint_service import keypoint_service
from services.model_service import model_service
from mouna.skin.attempt import attempt_skin  # noqa: E402 -- src/ is on the path after model_service
from mouna.coach import critical_points  # noqa: E402
from mouna.data.handedness import canonicalize_handedness  # noqa: E402
import numpy as np  # noqa: E402
from services.signs_service import signs_service

logger = logging.getLogger(__name__)

router = APIRouter()


FACE_POSE_INDICES = range(0, 11)  # MediaPipe Pose: nose, eyes, ears, mouth corners (0-10)


def _bbox_from_points(points: list[tuple[float, float]], margin: float) -> dict | None:
    valid = [p for p in points if p != (0.0, 0.0)]
    if not valid:
        return None
    xs, ys = [p[0] for p in valid], [p[1] for p in valid]
    return {
        "x_min": max(0.0, min(xs) - margin), "x_max": min(1.0, max(xs) + margin),
        "y_min": max(0.0, min(ys) - margin), "y_max": min(1.0, max(ys) + margin),
    }


def _face_bbox(kp: list[float]) -> dict | None:
    # Approximate from already-extracted pose landmarks (normalized [0,1]
    # image coords) -- no extra model call, just a different crop of data
    # the frame handler already computed for the keypoint buffer.
    points = [(kp[i * 3], kp[i * 3 + 1]) for i in FACE_POSE_INDICES]
    return _bbox_from_points(points, margin=0.08)


def _hand_bbox(kp: list[float]) -> dict | None:
    left = [(kp[99 + i * 3], kp[99 + i * 3 + 1]) for i in range(21)]
    right = [(kp[162 + i * 3], kp[162 + i * 3 + 1]) for i in range(21)]
    both = [p for p in left + right if p != (0.0, 0.0)]
    return _bbox_from_points(both, margin=0.04)


def _is_supported(sign: str) -> bool:
    # Computed fresh at call time, not at module-import time -- WLASL_100_LABELS
    # is populated inside model_service.load_model() during app startup, which
    # runs AFTER this module is imported, so a module-level snapshot here would
    # always see the pre-startup empty list (Python's `from x import y` copies
    # the reference once, it doesn't track later reassignment in x).
    return sign.lower() in {w.lower() for w in model_service.idx_to_label.values()}


async def _send_ai_wording(websocket: WebSocket, target: str, description: str, score: dict, attempt_number: int) -> None:
    """Follow-up to a "coaching" message: the AI's wording of the same,
    already-shown result. Silent if the AI fails or the learner has left."""
    try:
        upgraded = await coach_writer.ai_feedback(target, description, score)
        if upgraded:
            text, source = upgraded
            await websocket.send_json({"type": "coaching_update", "attempt_number": attempt_number,
                                       "feedback": text, "feedback_source": source})
    except Exception as e:  # noqa: BLE001 -- socket closed, etc.; the local message already stands
        logger.info("AI wording not delivered (%s)", type(e).__name__)


async def _send_hand_count_check(websocket: WebSocket, target: str, frames: list[str], keypoints: list[list[float]],
                                 score: dict, attempt_number: int) -> None:
    """Follow-up to a "coaching" message: hand count as judged by the LLM over
    the measurements + key frames (the one part where it beat our own check
    on the benchmark). Silent if the learner has left."""
    result = await hand_count_judge.judge(target, frames, keypoints, score)
    try:
        await websocket.send_json({"type": "hand_count_check", "attempt_number": attempt_number, **result,
                                   "reliability": hand_count_judge.llm_judge.HAND_COUNT_RELIABILITY})
    except Exception as e:  # noqa: BLE001
        logger.info("hand-count check not delivered (%s)", type(e).__name__)


def _try_line(i: int, t: dict) -> str:
    """One try, in words, for the chat: matched or not, the strongest reason, what the coach said."""
    ok = t.get("verdict") == "good"
    reason = None
    for p in ([t.get("strong")] if t.get("strong") else []) + ["critical", "handshape", "location", "palm", "movement"]:
        if p and t["parts"].get(p) == "miss" and t["notes"].get(p):
            reason = t["notes"][p] + ("" if p == t.get("strong") or t.get("reliable", {}).get(p) else " (only a hint)")
            break
    return f"Try {i}: {'matched' if ok else 'did not match yet'}" + (f"; main reason: {reason}" if reason and not ok else "") + \
           (f"; coach said: {t['said']}" if t.get("said") else "")


def key_results(cur: dict | None) -> dict:
    """{point id: {met, value}} for this try's proven key details."""
    return {c["id"]: {"met": c.get("met"), "value": c.get("value")} for c in (cur or {}).get("critical") or []
            if c.get("reliable") and c.get("met") is not None}


def _key_history_last_session(user_id: int, sign: str, session_id: str) -> dict | None:
    """How the sign's key details went in the learner's LAST session: {id: {tries, right, last_value}}."""
    from db.models import Attempt, Sign
    with SessionLocal() as db:
        s = db.query(Sign).filter(Sign.gloss == sign.lower()).first()
        if s is None:
            return None
        rows = (db.query(Attempt).filter(Attempt.user_id == user_id, Attempt.sign_id == s.id, Attempt.session_id != session_id)
                .order_by(Attempt.id.desc()).limit(40).all())
        if not rows:
            return None
        last_sid = rows[0].session_id
        out: dict = {}
        for a in reversed([r for r in rows if r.session_id == last_sid]):
            try:
                crit = (json.loads(a.parts or "{}") or {}).get("_critical") or {}
            except ValueError:
                continue
            for k, v in crit.items():
                o = out.setdefault(k, {"tries": 0, "right": 0, "last_value": None})
                o["tries"] += 1; o["right"] += bool(v.get("met")); o["last_value"] = v.get("value")
        return out or None


def _coach_context(user_id: int, sign: str, session_id: str) -> tuple[str | None, bool]:
    """(last session's open issue on this sign, already learned?) from the database."""
    from db.models import Attempt, Sign, SignProgress
    with SessionLocal() as db:
        s = db.query(Sign).filter(Sign.gloss == sign.lower()).first()
        if s is None:
            return None, False
        prog = db.query(SignProgress).filter(SignProgress.user_id == user_id, SignProgress.sign_id == s.id).first()
        last = (db.query(Attempt).filter(Attempt.user_id == user_id, Attempt.sign_id == s.id, Attempt.session_id != session_id)
                .order_by(Attempt.id.desc()).first())
        issue = last.coach_focus if last is not None and last.verdict and last.verdict != "good" else None
        return issue, bool(prog and prog.completed)


def _save_coach(attempt_id: int | None, cur: dict | None, card: dict) -> None:
    if attempt_id is None:
        return
    from db.models import Attempt
    with SessionLocal() as db:
        a = db.get(Attempt, attempt_id)
        if a is None:
            return
        if cur is not None:
            # the key details' results ride along ("_critical"), so the next session can see the progress
            a.parts, a.verdict = json.dumps({**cur["parts"], "_critical": key_results(cur)}), cur.get("verdict")
        a.coach_kind, a.coach_focus = card["kind"], card["focus"]
        a.coach_source, a.coach_text = card["source"], card["text"]
        db.commit()


async def _send_coach_ai(websocket: WebSocket, sign: str, d, cur, prev, said: list[str], try_number: int,
                         attempt_id: int | None) -> None:
    """Follow-up to the coach card: Gemini's wording of the same decision. Silent on failure (the template stays)."""
    try:
        text = await coach.ai_word(sign, d, cur, prev, said, try_number)
        if not text:
            return
        if said:
            said[-1] = text
        c = coach.card(d, text, "ai", cur)
        await websocket.send_json({"type": "coach_update", "attempt_number": try_number, "coach": c})
        _save_coach(attempt_id, None, c)
    except Exception as e:  # noqa: BLE001 -- learner left, etc.
        logger.info("coach wording not delivered (%s)", type(e).__name__)


@router.websocket("/ws/coach-frames")
async def coach_from_frames(websocket: WebSocket) -> None:
    with SessionLocal() as auth_db:
        user = await get_current_user_ws(websocket, auth_db)
        # AI wording, chat and AI stories are per learner (study access code); decided once per connection
        ai_ok = access.ai_allowed(auth_db, user) if user is not None else False
    if user is None:
        await websocket.close(code=4401)
        return

    await websocket.accept()
    session_id = str(uuid.uuid4())
    # the coach's memory for this connection, per sign: tries, what it said, AI messages used
    coach_tries: dict[str, list[dict]] = {}
    coach_said: dict[str, list[str]] = {}
    coach_ai_used: dict[str, int] = {}
    coach_ctx: dict[str, tuple[str | None, bool]] = {}
    coach_key_last: dict[str, dict | None] = {}   # per sign: the key details' results in the learner's last session
    coach_start: dict[str, dict[str, bool | None]] = {}   # Get set: was each part right at the START position?
    last_checks = ""

    async def coach_open(sign: str) -> None:
        """When a sign is opened: one line, only if there's history to mention."""
        if not sign:
            return
        key = sign.lower()
        if key not in coach_ctx:
            coach_ctx[key] = _coach_context(user.id, key, session_id)
        o = opening(*coach_ctx[key])
        if o is None or coach_tries.get(key):
            return
        text = coach.template(o, None, 0)
        coach_said.setdefault(key, []).append(text)
        await websocket.send_json({"type": "coach_opening", "coach": coach.card(o, text, "template")})
        if ai_ok and coach.ai_available() and o.use_ai:
            coach_ai_used[key] = coach_ai_used.get(key, 0) + 1
            asyncio.create_task(_send_coach_ai(websocket, key, o, None, None, coach_said[key], 0, None))
    coaching = CoachingSession(session_id=session_id, user_id=user.id)
    keypoint_buffer: list[list[float]] = []
    frame_size: tuple[int, int] | None = None
    face_buffer: list[dict | None] = []
    # The recorded frames themselves (base64 JPEG, aligned with keypoint_buffer),
    # kept only for the LLM hand-count check's key frames.
    frame_buffer: list[str] = []
    # Chat context: the last coaching message shown, and recent turns.
    last_feedback: str | None = None
    chat_history: list[dict] = []

    logger.info("Coach-frames WebSocket connected: %s (user %s)", session_id, user.id)

    try:
        await websocket.send_json({
            "type": "session_start",
            "session_id": session_id,
            "message": "Coaching session started! Select a sign to practice.",
        })

        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            msg_type = data.get("type", "")

            if msg_type == "start_session":
                coaching.target_sign = data.get("target_sign", "")
                await coach_open(coaching.target_sign)
                supported = not coaching.target_sign or _is_supported(coaching.target_sign)
                message = (
                    f"Great! Show me your '{coaching.target_sign}' sign!"
                    if supported
                    else f"Heads up: '{coaching.target_sign}' isn't in the model's practice vocabulary yet, "
                    "so attempts won't be scored accurately."
                )
                await websocket.send_json({
                    "type": "session_start",
                    "session_id": session_id,
                    "message": message,
                    "supported": supported,
                })

            elif msg_type == "frame":
                b64 = data.get("frame", "")
                if not b64:
                    continue

                kp = keypoint_service.extract_from_base64(b64)
                frame_size = getattr(keypoint_service, "last_frame_size", None) or frame_size
                keypoint_buffer.append(kp)
                if len(frame_buffer) < hand_count_judge.MAX_FRAMES:
                    frame_buffer.append(b64)
                # Always extracted alongside pose/hands -- simpler than a
                # separate "which step is active" protocol message, at the
                # cost of one extra model pass per frame. Revisit if that
                # cost matters once this is under real load.
                face_buffer.append(keypoint_service.extract_face_from_base64(b64))

                await websocket.send_json({
                    "type": "keypoint_status",
                    "frame_count": len(keypoint_buffer),
                    "pose_detected": any(v != 0 for v in kp[:99]),
                    "left_hand_detected": any(v != 0 for v in kp[99:162]),
                    "right_hand_detected": any(v != 0 for v in kp[162:225]),
                    "face_detected": face_buffer[-1] is not None,
                    "face_bbox": _face_bbox(kp),
                    "hand_bbox": _hand_bbox(kp),
                })

            elif msg_type == "reset_buffer":
                # Sent when a graded recording starts, so the scored attempt
                # covers exactly the recorded clip -- not the prep screen or
                # countdown frames that otherwise accumulate here.
                keypoint_buffer = []
                frame_buffer = []
                face_buffer = []

            elif msg_type == "check_group":
                # Several manual CP checks on ONE window of frames (the learner-
                # facing prep groups, e.g. "hand shape & palm"), so a group
                # doesn't need one hold per CP. Facial stays on check_step.
                target_sign = data.get("target_sign", coaching.target_sign)
                steps = [st for st in data.get("steps", []) if st in ("handshape", "location", "orientation", "hand_count")]
                if len(keypoint_buffer) < 5:
                    await websocket.send_json({"type": "group_result", "steps": steps, "results": {}, "message": "Need more frames"})
                    continue
                score = model_service.score_against_target(keypoint_buffer, target_sign, frame_size)
                params = score.get("parameters") or {}
                results = {}
                for st in steps:
                    if st == "hand_count":
                        results[st] = {"applicable": True, "match": score["hand_count_match"]}
                    else:
                        results[st] = {"applicable": True, **params.get(st, {"target": None, "yours": None, "match": None})}
                await websocket.send_json({"type": "group_result", "steps": steps, "results": results})
                start = coach_start.setdefault((target_sign or "").lower(), {})
                for st, r in results.items():
                    start[{"orientation": "palm"}.get(st, st)] = r.get("match")
                keypoint_buffer = []
                frame_buffer = []
                face_buffer = []

            elif msg_type == "check_step":
                target_sign = data.get("target_sign", coaching.target_sign)
                step = data.get("step", "")

                sign_info = signs_service.signs_by_word.get(target_sign.lower())
                if sign_info is None:
                    await websocket.send_json({"type": "error", "message": f"Unknown sign '{target_sign}'."})
                    continue

                if step == "facial":
                    if not sign_info.nms_required:
                        await websocket.send_json({
                            "type": "step_result", "step": "facial",
                            "applicable": False,
                            "message": f"'{target_sign}' has no non-manual marker requirement -- nothing to check.",
                        })
                    elif len(face_buffer) < 5:
                        await websocket.send_json({
                            "type": "error", "message": f"Need more frames ({len(face_buffer)}/5 minimum)",
                        })
                        continue
                    else:
                        result = model_service.check_facial_step(face_buffer, target_sign, sign_info.nms_type)
                        await websocket.send_json({
                            "type": "step_result", "step": "facial", "applicable": True,
                            **result,
                            "notes": [sign_info.nms_notes] if sign_info.nms_notes else [],
                        })
                    face_buffer = []

                elif step in ("handshape", "location", "orientation", "hand_count"):
                    if step not in sign_info.manual_checks:
                        await websocket.send_json({
                            "type": "step_result", "step": step, "applicable": False,
                            "message": f"'{step}' is not a required check for '{target_sign}'.",
                        })
                    elif len(keypoint_buffer) < 5:
                        await websocket.send_json({
                            "type": "error", "message": f"Need more frames ({len(keypoint_buffer)}/5 minimum)",
                        })
                        continue
                    else:
                        score = model_service.score_against_target(keypoint_buffer, target_sign, frame_size)
                        if step == "hand_count":
                            step_result = {"match": score["hand_count_match"]}
                        else:
                            step_result = (score.get("parameters") or {}).get(step, {"target": None, "yours": None, "match": None})
                        await websocket.send_json({
                            "type": "step_result", "step": step, "applicable": True,
                            **step_result,
                        })
                    keypoint_buffer = []
                    frame_buffer = []

                else:
                    await websocket.send_json({"type": "error", "message": f"Unknown step '{step}'."})

            elif msg_type == "predict":
                target_sign = data.get("target_sign", coaching.target_sign)
                coaching.target_sign = target_sign

                if len(keypoint_buffer) < 5:
                    await websocket.send_json({
                        "type": "error",
                        "message": f"Need more frames ({len(keypoint_buffer)}/5 minimum)",
                    })
                    continue

                # Teach/correct scoring: compare against the KNOWN target's
                # reference (embedding similarity + hand-count), not a 1-of-100
                # guess. See src/mouna/coach/compare.py for the full reasoning.
                score = model_service.score_against_target(keypoint_buffer, target_sign, frame_size)

                # Skeleton comparison needs the raw attempt buffer -- compute it
                # BEFORE clearing, not after (this used to discard the buffer
                # immediately, leaving nothing to render a comparison from).
                # face_buffer was already being collected every frame
                # alongside keypoint_buffer (see the "frame" handler above) --
                # it just wasn't used here before the face-mesh skeleton.
                attempt_skeletons = model_service.get_attempt_skeletons(keypoint_buffer, face_buffer)
                # v3: the learner's own hands and face as 3D skin for the results screen
                try:
                    attempt_skin_data = attempt_skin(keypoint_buffer, face_buffer)
                except Exception:  # noqa: BLE001 -- the skin is a bonus; never block the result
                    logger.exception("attempt skin failed")
                    attempt_skin_data = None
                reference_skeleton = model_service.get_reference_skeleton(target_sign)
                divergent_frames = score.get("divergent_frames") or {}
                divergent_snapshots = model_service.get_attempt_snapshots(keypoint_buffer, divergent_frames, face_buffer)
                # When the attempt's own bucket triple matched a DIFFERENT
                # known sign (see compare.py's looks_like logic), fetch that
                # sign's reference skeleton too -- so "this looks like X"
                # comes with an actual X to look at, not just the word.
                looks_like = score.get("looks_like")
                looks_like_skeleton = model_service.get_reference_skeleton(looks_like) if looks_like else None
                charts = model_service.get_attempt_charts(keypoint_buffer, face_buffer, target_sign)
                # the sign's critical points (mouna.coach.critical_points), with the live face for the brows
                try:
                    fw, fh = frame_size or (640, 480)
                    canon = canonicalize_handedness(np.asarray(keypoint_buffer, dtype=np.float32), target="right")
                    faces = [f.get("blendshapes") if f else None for f in face_buffer]
                    score["critical_points"] = critical_points.check(target_sign.lower(), canon, fw / fh if fh else 4 / 3, faces)
                except Exception:  # noqa: BLE001 -- a bonus; never block the result
                    logger.exception("critical points failed")
                    score["critical_points"] = []
                miss = next((c for c in score["critical_points"] if c.get("reliable") and c.get("met") is False and c.get("moment") is not None), None)
                if miss is not None:
                    divergent_frames = {**divergent_frames, "critical": miss["moment"]}
                attempt_frames, attempt_keypoints = frame_buffer, keypoint_buffer
                keypoint_buffer = []
                frame_buffer = []
                face_buffer = []

                if score["embedding_similarity"] is None and not score["notes"]:
                    await websocket.send_json({
                        "type": "retry",
                        "message": "Didn't get a clear read on that — make sure your hands are "
                        "visible and try the sign again.",
                    })
                    continue

                # LLM hand-count check: only for graded attempts of signs with reference rows
                check_hands = score["embedding_similarity"] is not None and hand_count_judge.available_for(target_sign)

                prediction_label = score["coarse_prediction"] or "unknown"
                prediction_confidence = score["coarse_confidence"] or 0.0
                # No reference recording for this sign -> nothing was compared.
                # Don't count it as a failed attempt in the learner's progress.
                graded = score["embedding_similarity"] is not None
                is_correct = graded and score["overall_verdict"] == "good"
                sign_progress, newly_completed, attempt_id = None, False, None
                if graded:
                    coaching.record_attempt(prediction_label, is_correct)
                    with SessionLocal() as attempt_db:
                        attempt_row, sign_progress, newly_completed = record_attempt(
                            attempt_db,
                            user_id=coaching.user_id,
                            gloss=target_sign,
                            correct=is_correct,
                            confidence=prediction_confidence,
                            session_id=session_id,
                        )
                        attempt_id = attempt_row.id

                # The coach: history-aware, one message per try (services/coach.py)
                coach_card, coach_task = None, None
                if graded:
                    key = target_sign.lower()
                    if key not in coach_ctx:
                        coach_ctx[key] = _coach_context(user.id, key, session_id)
                    prior_issue, already = coach_ctx[key]
                    hist, said = coach_tries.setdefault(key, []), coach_said.setdefault(key, [])
                    cur = coach.try_from_score(score)
                    cur["start_ok"] = {k: v for k, v in coach_start.get(key, {}).items() if v is True}
                    # key-detail progress: this session's earlier tries, and the last session
                    cur["key_history"] = [h.get("_key") or {} for h in hist]
                    if key not in coach_key_last:
                        coach_key_last[key] = _key_history_last_session(user.id, key, session_id)
                    cur["key_history_last_session"] = coach_key_last[key]
                    cur["_key"] = key_results(cur)
                    d = decide(hist, cur, prior_issue=prior_issue, already_learned=already, ai_used=coach_ai_used.get(key, 0))
                    text = coach.template(d, cur, len(hist) + 1)
                    coach_card = coach.card(d, text, "template" if text else "none", cur)
                    _save_coach(attempt_id, cur, coach_card)
                    prev = hist[-1] if hist else None
                    hist.append(cur)
                    if text:
                        said.append(text)
                        cur["said"] = text
                    if ai_ok and coach.ai_available() and d.use_ai and text:
                        coach_ai_used[key] = coach_ai_used.get(key, 0) + 1
                        coach_task = (key, d, cur, prev, said, len(hist), attempt_id)

                # Decided locally first: the verdict and checklist come from
                # the app's own checks and go out immediately. Only then is
                # the finished status sent to the AI (if a key is set) to
                # reword the summary; that arrives as "coaching_update".
                sign_info = signs_service.signs_by_word.get(target_sign.lower())
                description = sign_info.description if sign_info else ""
                feedback_text, feedback_source = coach_writer.local_feedback(target_sign, description, score), "template"
                if coach_card is not None and graded:
                    feedback_text = coach_writer.checklist(coach_writer._facts(target_sign, description, score)) or feedback_text
                last_checks = feedback_text
                feedback_data = {"feedback": feedback_text, "tips": []}
                last_feedback = feedback_text
                if not feedback_data.get("tips"):
                    feedback_data["tips"] = score["notes"]

                await websocket.send_json({
                    "type": "coaching",
                    "prediction": prediction_label,
                    "confidence": prediction_confidence,
                    "correct": is_correct,
                    "verdict": score["overall_verdict"],
                    "embedding_similarity": score["embedding_similarity"],
                    "hand_count_match": score["hand_count_match"],
                    "parameters": score["parameters"],
                    "parameter_scores": score.get("parameter_scores"),
                    "hand_count_check": {"status": "pending"} if check_hands else None,
                    "attempt_skeleton_raw": attempt_skeletons["raw"],
                    "attempt_skeleton_canonical": attempt_skeletons["canonical"],
                    "attempt_mirrored": attempt_skeletons["mirrored"],
                    "attempt_skin": attempt_skin_data,
                    "reference_skeleton": reference_skeleton,
                    "divergent_snapshots": divergent_snapshots,
                    # Raw frame index per mismatched param, into
                    # attempt_skeleton_raw/canonical -- lets the frontend
                    # replay a short looping window around the moment of
                    # max divergence instead of only showing one frozen
                    # frame (P1's "replay it" request).
                    "divergent_frames": divergent_frames,
                    "looks_like": looks_like,
                    "looks_like_skeleton": looks_like_skeleton,
                    "critical_points": score.get("critical_points") or [],
                    "coach": coach_card,
                    "feedback": feedback_data.get("feedback", ""),
                    "feedback_source": feedback_source,
                    "tips": feedback_data.get("tips", []),
                    "attempt_number": coaching.attempts,
                    "session_accuracy": coaching.accuracy,
                    "graded": graded,
                    "charts": charts,
                    "sign_completed": newly_completed,
                    "sign_progress": {
                        "total_attempts": sign_progress.total_attempts,
                        "correct_attempts": sign_progress.correct_attempts,
                        "accuracy": round(
                            (sign_progress.correct_attempts / sign_progress.total_attempts) * 100
                        ) if sign_progress.total_attempts else 0,
                        "completed": sign_progress.completed,
                    } if sign_progress else None,
                })
                if coach_task:
                    asyncio.create_task(_send_coach_ai(websocket, *coach_task))
                if newly_completed and ai_ok:
                    # v5: a sign just became "learned" -- from the 5th on, write a couple of
                    # Practice stories ahead so they're ready (no wait, no AI call when opened)
                    try:
                        from routers.practice import MIN_SIGNS, _story_signs
                        from services import story_bank
                        story_bank.schedule_fill(coaching.user_id, _story_signs(), MIN_SIGNS)
                    except Exception:  # noqa: BLE001 -- never break the coaching result
                        logger.exception("couldn't schedule ready stories")
                if check_hands:
                    asyncio.create_task(_send_hand_count_check(websocket, target_sign, attempt_frames, attempt_keypoints,
                                                               score, coaching.attempts))

            elif msg_type == "chat":
                user_text = data.get("text", "")
                if not user_text.strip():
                    continue

                sign_info = signs_service.signs_by_word.get((coaching.target_sign or "").lower())
                said_now = coach_said.get((coaching.target_sign or "").lower(), [])
                context = (f"Coach's note: {said_now[-1]}\n" if said_now else "") + (f"Checks:\n{last_checks}" if last_checks else (last_feedback or ""))
                tries_now = coach_tries.get((coaching.target_sign or "").lower(), [])
                if tries_now:
                    context += "\nEarlier tries this session (oldest first):\n" + "\n".join(_try_line(i, t) for i, t in enumerate(tries_now, 1))
                reply, _source = await coach_writer.answer_chat(
                    user_text, coaching.target_sign, sign_info.description if sign_info else "",
                    context or last_feedback, chat_history, allow_ai=ai_ok,
                )
                chat_history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]
                chat_history = chat_history[-12:]

                await websocket.send_json({
                    "type": "chat_reply",
                    "message": reply,
                })

            elif msg_type == "change_target":
                coaching.target_sign = data.get("target_sign", "")
                await coach_open(coaching.target_sign)
                keypoint_buffer = []
                frame_buffer = []
                face_buffer = []
                supported = not coaching.target_sign or _is_supported(coaching.target_sign)
                message = (
                    f"Switched! Now show me '{coaching.target_sign}'."
                    if supported
                    else f"Heads up: '{coaching.target_sign}' isn't in the model's practice vocabulary yet, "
                    "so attempts won't be scored accurately."
                )
                await websocket.send_json({
                    "type": "session_start",
                    "message": message,
                    "supported": supported,
                })

            elif msg_type == "end_session":
                await websocket.send_json({
                    "type": "session_end",
                    "total_attempts": coaching.attempts,
                    "accuracy": coaching.accuracy,
                    "message": "Great practice session! Keep it up!",
                })
                break

    except WebSocketDisconnect:
        logger.info("Coach-frames WebSocket disconnected: %s", session_id)
    except Exception:
        logger.exception("Coach-frames WebSocket error: %s", session_id)
        await websocket.close(code=1011)

