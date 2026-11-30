#!/usr/bin/env python3
"""Extract raw keypoints for the APPROVED pronoun and letter clips (review tool,
review_decisions.csv in the baseline repo), same extractor and frame cap as
extract_new_aslc_clips.py. Sources: ASL Citizen (pronouns), WLASL and our own
recordings (letters). Writes data/silver/keypoints_v2/keypoints_v5_pron_letters_raw.parquet
with a signer column, so validation can hold signers out.
Run from the v5 repo root: ./venv/bin/python scripts/extract_v5_pronouns_letters.py
"""
import csv
import json
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = Path.home() / "mouna/mouna"
sys.path.insert(0, str(ROOT / "scripts"))
from qa_build_v5_new_signs_queue import LETTERS, PRONOUNS  # noqa: E402

OUT = ROOT / "data/silver/keypoints_v2/keypoints_v5_pron_letters_raw.parquet"
_ex = None


def _init():
    global _ex
    sys.path.insert(0, str(ROOT / "src"))
    from mouna.data.preprocessing import KeypointExtractor
    _ex = KeypointExtractor()


def _one(c):
    try:
        flat = _ex.flatten_keypoints(_ex.extract_from_video(str(BASE / c["path"]), max_frames=150))
        assert len(flat), "zero frames"
        return {**c, "keypoints_pickle": pickle.dumps(flat), "num_frames": len(flat), "success": True}
    except Exception as e:  # noqa: BLE001
        return {**c, "keypoints_pickle": None, "num_frames": 0, "success": False, "error": str(e)}


def approved() -> list[dict]:
    ok = {r["video_id"] for r in csv.DictReader(open(BASE / "data/silver/qa/review_decisions.csv")) if r["decision"] == "ok"}
    out = []
    for r in json.load(open(BASE / "data/raw/asl_citizen/manifest.json")):
        w = r["word"].lower()
        if w in PRONOUNS and r["video_file"] in ok:
            out.append({"video_id": r["video_file"], "gloss": w, "kind": "pronoun", "source": "asl_citizen",
                        "signer": f"aslc:{r.get('participant_id')}", "path": f"data/raw/asl_citizen/videos/{r['video_file']}"})
    for r in json.load(open(BASE / "data/raw/wlasl/manifest_words.json")):
        if r["gloss"] in LETTERS and r["video_id"] in ok:
            out.append({"video_id": r["video_id"], "gloss": r["gloss"], "kind": "letter", "source": "wlasl",
                        "signer": f"wlasl:{r.get('signer_id')}", "path": r["path"]})
    for r in json.load(open(BASE / "data/raw/own_letters/manifest.json")):
        if r["video_id"] in ok:
            out.append({"video_id": r["video_id"], "gloss": r["letter"], "kind": "letter", "source": "own_recording",
                        "signer": f"own:{r['recorder']}", "path": r["path"]})
    return out


def main():
    rows = approved()
    print(f"{len(rows)} approved clips", flush=True)
    with mp.Pool(6, initializer=_init) as pool:
        res = list(pool.imap_unordered(_one, rows, chunksize=4))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(res)
    df.to_parquet(OUT, index=False)
    ok = df[df.success]
    print(f"Extracted {len(ok)}/{len(df)} -> {OUT.relative_to(ROOT)}")
    print(ok.groupby(["kind", "gloss"]).size().to_string())


if __name__ == "__main__":
    main()
