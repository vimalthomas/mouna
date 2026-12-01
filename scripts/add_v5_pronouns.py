#!/usr/bin/env python3
"""Add the 9 pronouns (ME YOU HE WE THEY MY YOUR OUR HIS) as practice signs.

The model was never trained on them (retraining is left to a later phase), so
they are graded by the model fingerprint OR the part scores (mouna.coach.compare,
"untrained" signs). Measured on held-out signers (scripts/validate_pronoun_parts.py):
right pronoun accepted 90%, another pronoun accepted 5%.

From the approved ASL Citizen clips (review tool; keypoints in
data/silver/keypoints_v2/keypoints_v5_pron_letters_raw.parquet), this writes:
  - sign_references.pkl      fingerprint centroid, representative sequences, CP targets, untrained=True
  - cp_profiles.json         fluent range per measurable part (Score tab)
  - vector_references.pkl    handshape / location / movement clouds (Score tab, existing global scales)
                             + "untrained": the part-pass clouds used for the verdict (as validated)
  - signs.json (both), sign_catalog.json   description and category "Pronouns"
  - extra_videos.json + app/wlasl/videos/aslc-*.mp4   candidate example clips (one per signer, up to 12)
Backups of every file changed go to data/references/backups/.
Then: pick_example_videos.py --only <pronouns>, build_sign_skin.py <pronouns>, run_checks.sh.
Run from the v5 repo root: ./venv/bin/python scripts/add_v5_pronouns.py
"""
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_sign_references_v2 import MAX_SEQ_LEN, MODEL_PATH  # noqa: E402
from mouna.coach.cp_profile import features, profile  # noqa: E402
from mouna.coach.parameters import extract_dominant_hand_signal, majority_targets  # noqa: E402
from mouna.coach.vectors import Cloud, PathCloud, handshape_vector, location_vector, movement_path, palm_vector  # noqa: E402
from mouna.data.handedness import canonicalize_handedness  # noqa: E402
from mouna.data.part_normalize import normalize_per_part  # noqa: E402
from mouna.models.transformer import PoseTransformer  # noqa: E402

BASE = Path.home() / "mouna/mouna"
REF = ROOT / "data/references"
KP = ROOT / "data/silver/keypoints_v2/keypoints_v5_pron_letters_raw.parquet"
VIDEOS = ROOT / "app/wlasl/videos"
N_CANDIDATES = 12
INFO = {   # word -> (description, difficulty)
    "me": ("Index finger points to your own chest (I / ME)", "easy"),
    "you": ("Index finger points at the person you're talking to", "easy"),
    "he": ("Index finger points to the side, at someone not here (HE / SHE / IT)", "easy"),
    "we": ("Index finger touches one shoulder, then arcs to the other", "easy"),
    "they": ("Index finger sweeps to the side across several people", "easy"),
    "my": ("Flat open hand on your chest", "easy"),
    "your": ("Flat open hand, palm out, toward the person", "easy"),
    "our": ("Bent hand touches one side of the chest, then arcs to the other", "medium"),
    "his": ("Flat open hand, palm out, toward the side (HIS / HER / ITS)", "easy"),
}


def model():
    ck = torch.load(ROOT / MODEL_PATH, map_location="cpu", weights_only=False); cfg = ck["config"]
    m = PoseTransformer(**{k: v for k, v in cfg.items() if k != "num_classes"}, num_classes=cfg["num_classes"])
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m


def size(path):
    c = cv2.VideoCapture(str(BASE / path)); wh = int(c.get(3)), int(c.get(4)); c.release(); return wh


def backup(*paths):
    stamp = time.strftime("%Y%m%d-%H%M%S"); (REF / "backups").mkdir(exist_ok=True)
    for p in paths:
        if p.exists():
            shutil.copy2(p, REF / "backups" / f"{p.stem}.{stamp}{p.suffix}")


def main():
    files = [REF / "sign_references.pkl", REF / "cp_profiles.json", REF / "vector_references.pkl", REF / "sign_catalog.json",
             REF / "extra_videos.json", ROOT / "app/backend/signs.json", ROOT / "app/backend/data/signs.json"]
    backup(*files)
    m = model()
    df = pd.read_parquet(KP).query("success and kind == 'pronoun'")
    clips = {}
    for _, r in df.iterrows():
        canon = canonicalize_handedness(np.asarray(pickle.loads(r.keypoints_pickle), np.float32), target="right")
        clips.setdefault(r.gloss, []).append({"vid": r.video_id, "signer": r.signer, "path": r.path, "canon": canon, "wh": size(r.path)})

    refs = pickle.load(open(REF / "sign_references.pkl", "rb"))
    prof = json.loads((REF / "cp_profiles.json").read_text())
    vref = pickle.load(open(REF / "vector_references.pkl", "rb"))
    # existing global scales (Score tab clouds): original vectors = X * scale
    glob = {}
    for p, floor in (("handshape", 1.0), ("location", 0.05)):
        V = np.concatenate([c.X * c.scale for s, c in vref["clouds"][p].items() if s not in INFO])
        glob[p] = np.maximum(np.std(V, axis=0), floor)
    vec = {w: {p: [] for p in ("handshape", "location", "movement", "palm")} for w in INFO}
    for w, cs in clips.items():
        embs, normed = [], []
        for c in cs:
            n = normalize_per_part(c["canon"]); T = min(len(n), MAX_SEQ_LEN)
            x = np.zeros((MAX_SEQ_LEN, n.shape[1]), np.float32); x[:T] = n[:T]
            with torch.no_grad():
                embs.append(m.forward_features(torch.from_numpy(x)[None], torch.tensor([T]))[0].numpy())
            normed.append(n)
            for p, fn in (("handshape", handshape_vector), ("location", location_vector), ("movement", movement_path), ("palm", palm_vector)):
                v = fn(c["canon"], *c["wh"])
                if v is not None:
                    vec[w][p].append(v)
        cen = np.mean(embs, 0)
        best = int(np.argmin([np.linalg.norm(e - cen) for e in embs]))
        refs[w] = {"embedding_centroid": cen, "representative_sequence": normed[best],
                   "representative_sequence_raw_canon": cs[best]["canon"], "n_references": len(embs),
                   "target_buckets": majority_targets([extract_dominant_hand_signal(c["canon"]) for c in cs]),
                   "untrained": True, "source": "asl_citizen (v5 pronouns)"}
        f = [x for x in (features(c["canon"]) for c in cs) if x]
        prof[w] = profile(f); prof[w]["clips"] = len(f)
        for p in ("handshape", "location"):
            vref["clouds"][p][w] = Cloud(vec[w][p], glob[p], own_weight=0.5 if p == "handshape" else 0.0)
        vref["clouds"]["movement"][w] = PathCloud(vec[w]["movement"])
        print(f"{w:5s} {len(embs)} clips, {len(f)} profiled, vectors " + " ".join(f"{p}:{len(v)}" for p, v in vec[w].items()), flush=True)

    # part-pass clouds for the verdict, exactly as validated: scales from the pronouns themselves
    un = {"signs": sorted(INFO), "cut": 0.9, "clouds": {}}
    for p, floor, own in (("handshape", 1.0, 0.5), ("palm", 0.05, 0.0), ("location", 0.05, 0.0)):
        sc = np.maximum(np.std(np.concatenate([np.stack(vec[w][p]) for w in INFO]), 0), floor)
        un["clouds"][p] = {w: Cloud(vec[w][p], sc, own_weight=own) for w in INFO}
    un["clouds"]["movement"] = {w: PathCloud(vec[w]["movement"]) for w in INFO}
    vref["untrained"] = un

    # candidate example clips: one per signer, up to N_CANDIDATES, copied next to the WLASL videos
    extra = json.loads((REF / "extra_videos.json").read_text()) if (REF / "extra_videos.json").exists() else {}
    for w, cs in clips.items():
        seen, pick = set(), []
        for c in cs:
            if c["signer"] not in seen:
                seen.add(c["signer"]); pick.append(c)
        out = []
        for c in pick[:N_CANDIDATES]:
            vid = "aslc-" + c["vid"][:-4]
            dst = VIDEOS / f"{vid}.mp4"
            if not dst.exists():
                shutil.copy2(BASE / c["path"], dst)
            cap = cv2.VideoCapture(str(dst)); fps = cap.get(5) or 30.0; cap.release()
            out.append({"video_id": vid, "frame_start": 1, "frame_end": -1, "fps": int(round(fps)), "source": "asl_citizen"})
        extra[w] = out

    cat = json.loads((REF / "sign_catalog.json").read_text())
    for w in INFO:
        cat[w] = {"category": "Pronouns", "essential": True, "frequency": cat.get(w, {}).get("frequency", 6.5),
                  "in_asl_lex": True, "in_cdi": True, "in_model_vocab": False}
    s1 = json.loads((ROOT / "app/backend/signs.json").read_text())
    s2 = json.loads((ROOT / "app/backend/data/signs.json").read_text())
    for w, (desc, diff) in INFO.items():
        e = {"word": w, "category": "pronouns", "difficulty": diff, "description": desc,
             "manual_checks": ["handshape", "location", "orientation", "hand_count"],
             "nms_required": False, "nms_type": None, "nms_notes": None}
        s1["signs"] = [x for x in s1["signs"] if x["word"] != w] + [e]
        s2 = [x for x in s2 if x["word"] != w] + [e]
    if "pronouns" not in s1["categories"]:
        s1["categories"].append("pronouns")

    pickle.dump(refs, open(REF / "sign_references.pkl", "wb"))
    (REF / "cp_profiles.json").write_text(json.dumps(prof, indent=1))
    pickle.dump(vref, open(REF / "vector_references.pkl", "wb"))
    (REF / "extra_videos.json").write_text(json.dumps(extra, indent=1))
    (REF / "sign_catalog.json").write_text(json.dumps(cat, indent=1))
    (ROOT / "app/backend/signs.json").write_text(json.dumps(s1, indent=2))
    (ROOT / "app/backend/data/signs.json").write_text(json.dumps(s2, indent=2))
    print(f"done: {len(refs)} references, {len(prof)} profiles, {sum(len(v) for v in extra.values())} candidate videos")


if __name__ == "__main__":
    main()
