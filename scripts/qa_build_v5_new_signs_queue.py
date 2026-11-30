#!/usr/bin/env python3
"""v5 review queue: the pronouns (ASL Citizen) and fingerspelled letters (WLASL + our own recordings).

For each new sign, up to TARGET_OK + SPARE clips that have no decision yet, one
per signer first (different signers make a better reference), pronouns first,
then letters A-Z. Each item says how the sign is made, so the reviewer can
check the clip against it. Written for the review tool, which runs from the
baseline repo (~/mouna/mouna, where review_decisions.csv lives):

  cd ~/mouna/mouna && MOUNA_QA_QUEUE=data/silver/qa/review_queue_v5_new_signs.json MOUNA_QA_PORT=8779 \\
      PYTHONPATH=src ./venv/bin/python scripts/qa_review_server.py      ->  http://127.0.0.1:8779

Run from the v5 repo root: ./venv/bin/python scripts/qa_build_v5_new_signs_queue.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

BASE = Path.home() / "mouna/mouna"                      # baseline repo: data/raw, decisions, the review tool
OUT = BASE / "data/silver/qa/review_queue_v5_new_signs.json"
TARGET_OK, SPARE = 8, 3
PRONOUN_TARGET_OK = 30   # pronouns: more signers make the part-score clouds usable (2026-11-30)
N_REFERENCE = 3          # approved clips shown first for each sign, so the reviewer sees what passed

PRONOUNS = {   # word -> how it's made (ASL Citizen glosses; THEY has two forms)
    "me": "Index finger points to your own chest (I / ME)",
    "you": "Index finger points at the person you're talking to",
    "he": "Index finger points to the side, at someone not here (HE / SHE / IT)",
    "we": "Index finger touches one shoulder, then arcs to the other",
    "they": "Index finger sweeps to the side across several people",
    "my": "Flat open hand on your chest",
    "your": "Flat open hand, palm out, toward the person",
    "our": "Bent hand touches one side of the chest, then arcs to the other",
    "his": "Flat open hand, palm out, toward the side (HIS / HER / ITS)",
}
LETTERS = {
    "a": "Fist, thumb straight up against the side of the index finger",
    "b": "Four fingers straight up together, thumb folded across the palm",
    "c": "Hand curved into a C",
    "d": "Index finger up, other fingers and thumb touch to make a circle",
    "e": "Fingertips bent down over the thumb, which is tucked under them",
    "f": "Index finger and thumb touch in a circle, other three fingers up",
    "g": "Index finger and thumb point sideways, parallel, palm toward you",
    "h": "Index and middle fingers point sideways together",
    "i": "Little finger up, others in a fist",
    "j": "Little finger up, draws a J in the air",
    "k": "Index and middle fingers up in a V, thumb touches the middle finger",
    "l": "Index finger up and thumb out, an L",
    "m": "Thumb tucked under the first three fingers",
    "n": "Thumb tucked under the first two fingers",
    "o": "All fingertips touch the thumb, an O",
    "p": "Like K, pointing down",
    "q": "Like G, pointing down",
    "r": "Index and middle fingers crossed",
    "s": "Fist, thumb across the front of the fingers",
    "t": "Thumb tucked between the index and middle fingers",
    "u": "Index and middle fingers straight up together",
    "v": "Index and middle fingers up and apart, a V",
    "w": "Index, middle and ring fingers up and apart, a W",
    "x": "Index finger bent like a hook",
    "y": "Thumb and little finger out",
    "z": "Index finger draws a Z in the air",
}


def decided() -> dict[str, str]:
    p = BASE / "data/silver/qa/review_decisions.csv"
    return {r["video_id"]: r["decision"] for r in csv.DictReader(open(p))} if p.exists() else {}


def main() -> None:
    done = decided()
    clips: dict[str, list[dict]] = defaultdict(list)
    # pronouns: ASL Citizen
    for r in json.load(open(BASE / "data/raw/asl_citizen/manifest.json")):
        w = r["word"].lower()
        if w in PRONOUNS and (BASE / "data/raw/asl_citizen/videos" / r["video_file"]).exists():
            form = r["asl_citizen_gloss"]
            clips[w].append({"video_id": r["video_file"], "gloss": w, "signer": r.get("participant_id"),
                             "video_path": f"data/raw/asl_citizen/videos/{r['video_file']}", "source": "asl_citizen",
                             "provenance": f"ASL Citizen ({form}): a signer recorded on webcam, already one sign per clip."})
    # letters: WLASL
    man = BASE / "data/raw/wlasl/manifest_words.json"
    for r in (json.load(open(man)) if man.exists() else []):
        w = r["gloss"]
        if w in LETTERS and (BASE / r["path"]).exists():
            clips[w].append({"video_id": r["video_id"], "gloss": w, "signer": r.get("signer_id"), "video_path": r["path"],
                             "source": "wlasl", "provenance": "WLASL: downloaded from the web, cut to the letter's declared frames."})
    # letters: our own recordings (lab "Record the alphabet" page, lab/stories/server.py)
    own = BASE / "data/raw/own_letters/manifest.json"
    for r in (json.load(open(own)) if own.exists() else []):
        w = r["letter"]
        if w in LETTERS and (BASE / r["path"]).exists():
            clips[w].append({"video_id": r["video_id"], "gloss": w, "signer": f"own:{r['recorder']}", "video_path": r["path"],
                             "source": "own_recording", "provenance": f"Recorded for Mouna by {r['recorder']} on {r['date']} (webcam, one letter per clip)."})
    queue, summary = [], []
    for w in list(PRONOUNS) + list(LETTERS):
        todo = [c for c in clips.get(w, []) if c["video_id"] not in done]
        n_ok = len([c for c in clips.get(w, []) if c["video_id"] in done and done[c["video_id"]] == "ok"])
        target = PRONOUN_TARGET_OK if w in PRONOUNS else TARGET_OK
        if n_ok >= target:                    # enough approved already: nothing more to review
            summary.append(f"{w.upper()}:done ({n_ok} ok)")
            continue
        seen, first, rest = set(), [], []
        for c in todo:                        # one clip per signer first
            (rest if c["signer"] in seen else first).append(c)
            seen.add(c["signer"])
        pick = (first + rest)[:max(target - n_ok, 0) + SPARE]
        kind = "pronoun" if w in PRONOUNS else "letter"
        if not pick:
            continue
        approved = [c for c in clips.get(w, []) if done.get(c["video_id"]) == "ok"]
        refs, seen_r = [], set()
        for c in approved:                    # different signers first
            if c["signer"] not in seen_r:
                refs.append(c); seen_r.add(c["signer"])
        refs = (refs + [c for c in approved if c not in refs])[:N_REFERENCE]
        examples = ["/raw/" + c["video_path"].removeprefix("data/raw/") for c in refs]
        for c in refs:
            queue.append({**{k: v for k, v in c.items() if k != "signer"}, "reference": True,
                          "description": (PRONOUNS.get(w) or f"Letter {w.upper()}: {LETTERS[w]}"),
                          "start_time": None, "end_time": None, "trim_status": "whole_file",
                          "hand_detect_rate": None, "num_frames": None, "confidence": None, "flags": [],
                          "reason": f"ALREADY APPROVED {kind} {w.upper()}: shown for comparison before the new clips"})
        for c in pick:
            queue.append({**{k: v for k, v in c.items() if k != "signer"},
                          "description": (PRONOUNS.get(w) or f"Letter {w.upper()}: {LETTERS[w]}"),
                          "start_time": None, "end_time": None, "trim_status": "whole_file",
                          "hand_detect_rate": None, "num_frames": None, "confidence": None, "flags": [],
                          "approved_examples": examples,
                          "reason": f"v5 new {kind} {w.upper()}: {n_ok} approved so far, reviewing {len(pick)} more"})
        summary.append(f"{w.upper()}:{len(pick)}/{len(clips.get(w, []))}" + (f" ({n_ok} decided)" if n_ok else ""))
    OUT.write_text(json.dumps(queue, indent=1))
    print(f"{len(queue)} clips -> {OUT}")
    print("  " + "  ".join(summary))
    missing = [w.upper() for w in list(PRONOUNS) + list(LETTERS) if not clips.get(w)]
    if missing:
        print("  no clips for: " + ", ".join(missing))


if __name__ == "__main__":
    main()
