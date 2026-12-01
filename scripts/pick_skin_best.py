#!/usr/bin/env python3
"""Pick each sign's example by the ACTUAL skin-tracking quality, not a proxy. For every
candidate clip that still grades as a good example, run the real skin pipeline and measure
how well it tracks the hand(s); keep the best. Fixes the second-hand dropout / poor-tracking
the proxy picker missed, without dropping a sign out of the practice set.
Run from repo root: ./venv/bin/python scripts/pick_skin_best.py SIGN [SIGN ...]  [--write]
Prints per-candidate tracking; with --write updates data/references/example_videos.json
(then rebuild skins: scripts/build_sign_skin.py SIGN ...).
"""
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "app/backend"
sys.path[:0] = [str(BACKEND), str(ROOT / "src")]
os.chdir(BACKEND)
import cv2  # noqa: E402
from config import settings  # noqa: E402
from services.keypoint_service import keypoint_service  # noqa: E402
from services.model_service import model_service  # noqa: E402
from services.signs_service import signs_service  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from pick_example_videos import keypoints_for, rank, MIN_SIM_FOR_PRACTICE  # noqa: E402
from mouna.skin import pipeline as skin  # noqa: E402

OUT = ROOT / "data/references/example_videos.json"


def skin_quality(video_id: str, n_hands: int):
    """hand% (any hand found) and both% (both hands) from the real skin build."""
    skin.EXAMPLES = {"_c": {"video_id": video_id, "n_hands": n_hands}}
    raw = skin.detect("_c", None)
    built = skin.build(raw)
    fr = built["improved"]; n = len(fr) or 1
    anyh = sum(1 for f in fr if any(h is not None for h in f["hands"]))
    both = sum(1 for f in fr if sum(h is not None for h in f["hands"]) == 2)
    return anyh / n, both / n


def main():
    want = [a for a in sys.argv[1:] if not a.startswith("--")]
    write = "--write" in sys.argv
    model_service.load_model(); keypoint_service.initialize(); signs_service.load()
    ex = json.loads(OUT.read_text())
    for word in want:
        cur = ex.get(word, {}); two = cur.get("n_hands") == 2
        print(f"\n== {word} (two-handed={two}), current {cur.get('video_id')} "
              f"both={cur.get('both_hands_share')}")
        cand = signs_service.video_index.get(word, [])[:12]
        best = None
        for e in cand:
            vid = e["video_id"]; path = Path(settings.videos_dir) / f"{vid}.mp4"
            if not path.exists(): continue
            cap = cv2.VideoCapture(str(path)); res = min(int(cap.get(3)) or 0, int(cap.get(4)) or 0); cap.release()
            if res < 420: continue                      # low-res never tracks well; skip
            kps, times = keypoints_for(e)
            if len(kps) < 5: continue
            score = model_service.score_against_target(kps, word)
            sim = score.get("embedding_similarity")
            if sim is None: continue
            params = score.get("parameters") or {}
            matched = sum(1 for p in params.values() if p.get("match") is not False)
            good = score.get("overall_verdict") == "good" and matched >= 3 and (sim >= MIN_SIM_FOR_PRACTICE or score.get("verdict_estimate"))
            hpct, bpct = skin_quality(vid, cur.get("n_hands", 1))
            key = bpct if two else hpct
            mark = "ok-example" if good else "weak-grade"
            print(f"   {vid:>8s} {res:>4d}p  hand={hpct:.0%} both={bpct:.0%} sim={sim:.2f} m={matched}/3  {mark}")
            if good and (best is None or key > best[0]):
                best = (key, vid, e, hpct, bpct)
        if best is None:
            print("   no good-grading candidate with usable resolution"); continue
        _, vid, e, hpct, bpct = best
        print(f"   -> best: {vid} (hand={hpct:.0%} both={bpct:.0%})"
              + ("  [same as current]" if vid == cur.get("video_id") else "  [CHANGE]"))
        if write and vid != cur.get("video_id"):
            ex[word] = {**cur, "video_id": vid, "frame_start": e.get("frame_start"),
                        "frame_end": e.get("frame_end"), "fps": int(round(e.get("fps") or 25))}
    if write:
        OUT.write_text(json.dumps(ex, indent=2))
        print("\nwrote example_videos.json; now rebuild skins for any CHANGE signs")


if __name__ == "__main__":
    main()
