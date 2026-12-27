#!/usr/bin/env python3
"""Live check of the critical points: stream every practice sign's OWN example video through the running
local coaching websocket at 10 fps (as a learner's webcam would be) and record, per point, whether the live
tracking passes it ("live_example_met"). A proven point that fails on its own example live (COOK's 'both
hands': the top hand hides the bottom one at 10 fps) would tell a correct learner they're wrong, so
scripts/critical_points_benchmark.py requires live_example_met is not False.
Needs the local backend on :8004. Temporary participant (AI off), deleted at the end.
Run from app/backend:  ../../venv/bin/python ../../scripts/critical_points_live_check.py
"""
import asyncio, base64, json, secrets, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import cv2, requests, websockets
sys.path.insert(0, ".")
from auth.security import hash_password  # noqa: E402
from db.models import Attempt, Participant, ParticipantCode, SignProgress, User  # noqa: E402
from db.session import SessionLocal  # noqa: E402

B, WS = "http://127.0.0.1:8004", "ws://127.0.0.1:8004/ws/coach-frames"
ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "app/wlasl/videos"
SPEC = ROOT / "data/references/critical_points.json"


def frames10(path):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 25; out, i, nxt = [], 0, 0.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i >= nxt:
            out.append(base64.b64encode(cv2.imencode(".jpg", cv2.resize(f, (640, 480)), [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()); nxt += fps / 10
        i += 1
    return out


async def main():
    spec = json.loads(SPEC.read_text())
    code = "LIVE-" + secrets.token_hex(2).upper()
    with SessionLocal() as db:
        u = User(email="p994@participants.mouna", name="P994", hashed_password=hash_password(secrets.token_urlsafe(16))); db.add(u); db.flush()
        p = Participant(label="P994", user_id=u.id, ai_enabled=False); db.add(p); db.flush()
        db.add(ParticipantCode(participant_id=p.id, code=code, expires_at=datetime.now(timezone.utc) + timedelta(hours=2))); db.commit(); uid, pid = u.id, p.id
    try:
        tok = requests.post(f"{B}/auth/participant", json={"code": code}, timeout=10).json()["access_token"]
        async with websockets.connect(f"{WS}?token={tok}", max_size=2**25) as ws:
            for sign in sorted(spec):
                vid = requests.get(f"{B}/video/{sign}", timeout=10).json().get("video_url", "").split("/")[-1]
                if not vid or not (VID / vid).exists():
                    continue
                await ws.send(json.dumps({"type": "start_session", "target_sign": sign}))
                await ws.send(json.dumps({"type": "reset_buffer"}))
                for f in frames10(VID / vid):
                    await ws.send(json.dumps({"type": "frame", "frame": f}))
                await ws.send(json.dumps({"type": "predict", "target_sign": sign}))
                crit = None
                for _ in range(60):
                    m = json.loads(await asyncio.wait_for(ws.recv(), timeout=40))
                    if m.get("type") == "coaching":
                        crit = {c["id"]: c.get("met") for c in m.get("critical_points") or []}; break
                    if m.get("type") == "retry":
                        break
                for pt in spec[sign]["points"]:
                    pt["live_example_met"] = None if crit is None else crit.get(pt["id"])
                fails = [k for k, v in (crit or {}).items() if v is False]
                print(f"{sign:11s} live: {crit}{'  <- fails ' + str(fails) if fails else ''}")
        SPEC.write_text(json.dumps(spec, indent=1))
    finally:
        with SessionLocal() as db:
            db.query(ParticipantCode).filter(ParticipantCode.participant_id == pid).delete(); db.query(Participant).filter(Participant.id == pid).delete()
            db.query(Attempt).filter(Attempt.user_id == uid).delete(); db.query(SignProgress).filter(SignProgress.user_id == uid).delete()
            db.query(User).filter(User.id == uid).delete(); db.commit()
        print("temporary participant deleted")

asyncio.run(main())
