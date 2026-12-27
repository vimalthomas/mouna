#!/usr/bin/env python3
"""Build each practice sign's critical points (mouna.coach.critical_points).

1. Seed from ASL-LEX 2.0 (expert phonology coding): two hands (SignType), the
   hands touching (Contact, two-handed signs), the place on the face/body
   (MinorLocation; touching -> tight, not touching -> looser), repetition.
2. Hand-written per sign (OVERRIDES below): what ASL-LEX can't say, or says for
   another variant than our example video -- DARK: hands cross; WHO: brows
   furrowed; ACCIDENT/CAN/WORK: fists; HELP: thumbs-up on a flat palm, ...
   An override replaces the seeded point with the same id, or adds one;
   "drop" removes seeded ones.
Writes data/references/critical_points.json. Reliability is added by
scripts/critical_points_benchmark.py.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app/backend")]
OUT = ROOT / "data/references/critical_points.json"

PLACE = {"Mouth": "mouth", "Lips": "lips", "Chin": "chin", "UnderChin": "chin", "Forehead": "forehead", "Eye": "eyes",
         "CheekNose": "nose", "TorsoTop": "chest", "TorsoMid": "chest"}
PLACE_WORDS = {"mouth": "your mouth", "lips": "your lips", "chin": "your chin", "forehead": "your forehead", "eyes": "your eyes",
               "nose": "your face", "chest": "your chest"}

# what the app highlights when it SHOWS a point (landmark groups the frontend knows)
SHOW = {"contact": {"focus": "both_hands", "what": "where the hands meet"},
        "cross": {"focus": "both_wrists", "what": "the hands crossing"},
        "near": {"focus": "hand_and_face", "what": "where the hand is"},
        "handshape": {"focus": "fingers", "what": "the handshape"},
        "two_hands": {"focus": "both_hands", "what": "both hands"},
        "repeat": {"focus": "path", "what": "the repeated movement"},
        "moves": {"focus": "path", "what": "the movement"},
        "brows": {"focus": "brows", "what": "the eyebrows"},
        "both_move": {"focus": "both_hands", "what": "both hands moving"}}


def P(id, kind, part, say, when="any", **params):
    return {"id": id, "kind": kind, "part": part, "say": say, "when": when, "params": params, "show": SHOW[kind]}


OVERRIDES = {
    "accident": {"note": "Our example: two fists collide (ASL-LEX codes a 5-hand variant).",
                 "add": [P("fists", "handshape", "handshape", "Make both hands fists.", "end", shape="fist", min_share=0.4),
                         P("contact", "contact", "movement", "Bring your fists together until they knock.", "end", max_gap=0.6)]},
    "dark": {"drop": ["contact"],
             "add": [P("cross", "cross", "movement", "Cross your hands in front of your face as they come down.", "any", overlap=0.1),
                     P("near_face", "near", "location", "Start with your hands up in front of your face.", "start", place="nose", max_dist=0.7)]},
    "who": {"add": [P("brows", "brows", "facial", "Furrow your eyebrows: WHO is a question.", "any", dir="down", min=0.25),
                    P("near_lips", "near", "location", "Keep your hand at your lips.", "any", place="lips", max_dist=0.3)],
            "drop": ["near"]},
    "can": {"add": [P("fists", "handshape", "handshape", "Make both hands fists.", "any", shape="fist", min_share=0.4),
                    P("down", "moves", "movement", "Move both fists down firmly.", "any", dir="down", min=0.12)]},
    "help": {"add": [P("thumb_up", "handshape", "handshape", "Make a fist with your thumb up on top.", "any", shape="thumb_up", min_share=0.3),
                     P("flat_base", "handshape", "handshape", "Keep your other hand flat, palm up, under the fist.", "any", shape="flat", hand="other", min_share=0.4),
                     P("contact", "contact", "movement", "Rest the fist on your flat palm.", "any", max_gap=0.7),
                     P("up", "moves", "movement", "Lift both hands up together.", "any", dir="up", min=0.1)],
             "drop": ["repeat"]},
    "eat": {"add": [P("near", "near", "location", "Bring your fingertips to your mouth.", "any", place="mouth", max_dist=0.3)]},
    "black": {"add": [P("index", "handshape", "handshape", "Point with your index finger only.", "any", shape="index", min_share=0.4),
                      P("near", "near", "location", "Draw it across your forehead.", "any", place="forehead", max_dist=0.35),
                      P("across", "moves", "movement", "Slide your finger across your forehead.", "any", dir="across", min=0.12)]},
    "drink": {"add": [P("near", "near", "location", "Bring the hand to your mouth, like holding a cup.", "end", place="mouth", max_dist=0.35)]},
    "birthday": {"add": [P("near", "near", "location", "Touch your chin with your middle finger.", "start", place="chin", max_dist=0.35)]},
    "hot": {"add": [P("near", "near", "location", "Start with your hand at your mouth, then turn it away.", "start", place="mouth", max_dist=0.4)]},
    "his": {"add": [P("flat", "handshape", "handshape", "Use a flat hand, palm facing out.", "any", shape="flat", min_share=0.4)]},
    "me": {"add": [P("index", "handshape", "handshape", "Point with your index finger.", "any", shape="index", min_share=0.4),
                   P("near", "near", "location", "Point at your own chest.", "any", place="chest", max_dist=0.45)]},
    "book": {"add": [P("contact", "contact", "movement", "Start with your palms together, like a closed book.", "start", max_gap=0.6)]},
    "school": {"add": [P("contact", "contact", "movement", "Clap your top hand onto your bottom palm.", "any", max_gap=0.6)]},
    "work": {"add": [P("fists", "handshape", "handshape", "Make both hands fists.", "any", shape="fist", min_share=0.4),
                     P("contact", "contact", "movement", "Tap one wrist on the other.", "any", max_gap=0.6)]},
    "mother": {"add": [P("near", "near", "location", "Touch your thumb to your chin.", "any", place="chin", max_dist=0.3)]},
}


def asl_lex() -> dict:
    rows = {}
    for r in csv.DictReader(open(ROOT / "data/external/asl_lex/signdata.csv", encoding="utf-8", errors="replace")):
        rows.setdefault(re.sub(r"_\d+$", "", r["EntryID"].lower()), r)
    return rows


def seed(r: dict) -> list[dict]:
    pts = []
    two = r.get("SignType.2.0", "") not in ("OneHanded", "", "NA")
    if two:
        pts.append(P("two_hands", "two_hands", "hand_count", "Use both hands: bring both up in front of you, not just one.", "any", min_share=0.25))
    if r.get("SignType.2.0") == "SymmetricalOrAlternating" and r.get("Movement.2.0") not in ("None", "", "NA"):
        pts.append(P("both_move", "both_move", "movement", "Move both hands, not just one.", "any", min_ratio=0.2))
    if r.get("Contact.2.0") == "1" and two and r.get("MajorLocation.2.0") in ("Hand", "Neutral"):
        pts.append(P("contact", "contact", "movement", "Bring your hands together until they touch.", "any", max_gap=0.6))
    place = PLACE.get(r.get("MinorLocation.2.0", ""))
    if place:
        touch = r.get("Contact.2.0") == "1"
        pts.append(P("near", "near", "location", f"Bring your hand {'to' if touch else 'near'} {PLACE_WORDS[place]}.", "any",
                     place=place, max_dist=0.3 if touch else 0.5))
    if r.get("RepeatedMovement.2.0") == "1":
        # repetition: measured but not yet reliable (fluent EAT/MOTHER clips mostly show one stroke); kept for the record
        pts.append(P("repeat", "repeat", "movement", "Do the movement twice.", "any"))
    return pts


def add_example_moments(out: dict) -> None:
    """When each point happens in the sign's EXAMPLE video (seconds), from the example's 3D skin tracking,
    so 'Show me the moment' can freeze the example and the learner's try on the same moment."""
    import gzip
    import numpy as np
    sys.path[:0] = [str(ROOT / "src")]
    from mouna.coach import critical_points as cp
    from mouna.data.handedness import canonicalize_handedness
    for sign, v in out.items():
        f = ROOT / "data/references/skin" / f"{sign}.json.gz"
        if not f.exists():
            continue
        d = json.load(gzip.open(f))
        W, H, fps = d["width"], d["height"], d["fps"]
        seq = np.zeros((d["n_frames"], 75, 3), np.float32)
        for i, fr in enumerate(d["frames"]):
            if fr.get("p"):
                pp = np.asarray(fr["p"], np.float32)[:25]
                seq[i, :len(pp)] = pp / [W, H, W]
            for slot, blk in ((0, slice(54, 75)), (1, slice(33, 54))):
                h = fr["h"][slot]
                if h:
                    seq[i, blk] = np.asarray(h, np.float32) / [W, H, W]
        canon = canonicalize_handedness(seq.reshape(len(seq), -1), target="right")
        m = cp.measure(canon, W / H)
        for p in v["points"]:
            try:
                r = cp.check_point(p, m)
            except Exception:  # noqa: BLE001
                continue
            p["example_s"] = round(r["moment"] / fps, 2) if r.get("moment") is not None else None
            p["example_met"] = r.get("met")


def main() -> None:
    from services.example_videos import practice_ready
    examples = json.loads((ROOT / "data/references/example_videos.json").read_text())
    signs = sorted(w for w in examples if practice_ready(w))
    lex = asl_lex()
    out = {}
    for s in signs:
        pts = seed(lex[s]) if s in lex else []
        o = OVERRIDES.get(s, {})
        pts = [p for p in pts if p["id"] not in set(o.get("drop", []))]
        for p in o.get("add", []):
            pts = [q for q in pts if q["id"] != p["id"]] + [p]
        out[s] = {"points": pts, "source": ("ASL-LEX 2.0" if s in lex else "") + (" + hand-written" if o else ""), "note": o.get("note")}
    add_example_moments(out)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} signs, {sum(len(v['points']) for v in out.values())} critical points -> {OUT.relative_to(ROOT)}")
    for s in ("accident", "dark", "who", "can", "help", "eat", "black"):
        print(s.upper(), [p["id"] for p in out.get(s, {}).get("points", [])])


if __name__ == "__main__":
    main()
