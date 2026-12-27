#!/usr/bin/env python3
"""Is each sign's critical point (mouna.coach.critical_points) reliable?

For every point of every practice sign, on the judgement benchmark's held-out clips:
  fluent_pass   share of correct attempts (signers never used for anything) that pass it
  catches       share of wrong-sign attempts that fail it, among those where ASL-LEX 2.0
                says the point really is absent (one-handed sign for 'two hands', no
                contact for 'hands meet', another place for 'near', another handshape,
                no repetition); points ASL-LEX can't judge (cross, moves, brows) report
                how often they fire on other signs ('fires_on_others') instead
  reliable      fluent_pass >= 0.85 and (catches >= 0.5 where measurable)
Writes the result into data/references/critical_points.json (reliable, fluent_pass,
catches per point) and data/references/judgement_benchmark/critical_points_summary.json.
Run:  ./venv/bin/python scripts/critical_points_benchmark.py
"""
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_sign_references_v2 import load_raw_lookup  # noqa: E402
from mouna.coach import critical_points as cp  # noqa: E402
from mouna.data.handedness import canonicalize_handedness  # noqa: E402

B = ROOT / "data/references/judgement_benchmark"
SIZES = json.loads((ROOT / "data/references/video_sizes.json").read_text())
PLACE = {"Mouth": "mouth", "Lips": "lips", "Chin": "chin", "UnderChin": "chin", "Forehead": "forehead", "Eye": "eyes",
         "CheekNose": "nose", "TorsoTop": "chest", "TorsoMid": "chest"}
NEAR_PLACES = {"mouth": {"mouth", "lips", "chin"}, "lips": {"mouth", "lips", "chin"}, "chin": {"mouth", "lips", "chin"},
               "forehead": {"forehead", "eyes"}, "eyes": {"forehead", "eyes", "nose"}, "nose": {"nose", "eyes", "mouth", "lips", "chin", "forehead"},
               "chest": {"chest"}}
SHAPES = {"fist": {"s", "a", "t", "e", "baby_o"}, "flat": {"b", "open_b", "5", "flatspread_5", "flat_b", "bent_b", "c"},
          "index": {"1", "d", "x"}, "thumb_up": {"a", "open_a"}}


def asl_lex() -> dict:
    rows = {}
    for r in csv.DictReader(open(ROOT / "data/external/asl_lex/signdata.csv", encoding="utf-8", errors="replace")):
        rows.setdefault(re.sub(r"_\d+$", "", r["EntryID"].lower()), r)
    return rows


def truly_absent(p: dict, other: dict | None):
    """Does ASL-LEX say the attempted (other) sign lacks this point? None = can't tell."""
    if not other:
        return None
    k, prm = p["kind"], p.get("params", {})
    one = other.get("SignType.2.0") == "OneHanded"
    if k == "two_hands":
        return one
    if k == "contact":
        return one or other.get("Contact.2.0") == "0"
    if k == "near":
        pl = PLACE.get(other.get("MinorLocation.2.0", ""))
        return pl is None or pl not in NEAR_PLACES.get(prm["place"], {prm["place"]})
    if k == "handshape":
        hs = (other.get("NonDominantHandshape.2.0") if prm.get("hand") == "other" else other.get("Handshape.2.0")) or ""
        if hs in ("", "NA"):
            return True if prm.get("hand") == "other" else None
        return hs.lower() not in SHAPES[prm["shape"]]
    if k == "repeat":
        return other.get("RepeatedMovement.2.0") == "0"
    if k == "both_move":
        # one hand moving alone: one-handed signs, or one hand held still as a base
        return one or other.get("SignType.2.0", "").startswith("Asymmetrical")
    return None


def main() -> None:
    raw, lex = load_raw_lookup(), asl_lex()
    spec = json.loads(cp.SPEC_PATH.read_text())
    rows = pd.read_csv(B / "rows.csv.gz")
    rows["video_id"] = rows.video_id.astype(str)
    rows = rows[rows.target.isin(spec) & rows.video_id.isin(raw.keys())]
    measured = {}

    def m_of(vid):
        if vid not in measured:
            w, h = SIZES.get(vid, (640, 480))
            measured[vid] = cp.measure(canonicalize_handedness(np.asarray(raw[vid], dtype=np.float32), target="right"), w / h if h else 4 / 3)
        return measured[vid]

    stats = defaultdict(lambda: {"pass": [], "catch": [], "fire": []})
    for r in rows.itertuples():
        m = m_of(r.video_id)
        for p in spec[r.target]["points"]:
            res = cp.check_point(p, m)
            if res["met"] is None:
                continue
            key = (r.target, p["id"])
            if r.same:
                stats[key]["pass"].append(res["met"])
            else:
                ab = truly_absent(p, lex.get(r.attempt_sign))
                if ab is True:
                    stats[key]["catch"].append(not res["met"])
                stats[key]["fire"].append(not res["met"])
    summary = {}
    for s, v in spec.items():
        for p in v["points"]:
            st = stats.get((s, p["id"]), {"pass": [], "catch": [], "fire": []})
            fp = float(np.mean(st["pass"])) if st["pass"] else None
            ca = float(np.mean(st["catch"])) if len(st["catch"]) >= 8 else None
            fo = float(np.mean(st["fire"])) if st["fire"] else None
            p["fluent_pass"] = None if fp is None else round(fp, 3)
            p["catches"] = None if ca is None else round(ca, 3)
            p["fires_on_others"] = None if fo is None else round(fo, 3)
            p["n_fluent"], p["n_catch"] = len(st["pass"]), len(st["catch"])
            # ...and the sign's OWN example video must pass it too: otherwise a learner who copies the
            # example exactly would be told they're wrong (HELP thumbs-up, SCHOOL contact on our examples)
            p["reliable"] = bool(fp is not None and len(st["pass"]) >= 5 and fp >= 0.85 and (ca is None or ca >= 0.5)
                                 and (ca is not None or (fo is not None and fo >= 0.3)) and p.get("example_met") is not False
                                 # ...and it must pass on its own example streamed LIVE at 10 fps (critical_points_live_check.py)
                                 and p.get("live_example_met") is not False)
            summary.setdefault(p["kind"], []).append({"sign": s, "id": p["id"], "fluent_pass": p["fluent_pass"], "catches": p["catches"],
                                                       "fires_on_others": p["fires_on_others"], "reliable": p["reliable"], "n": len(st["pass"])})
    cp.SPEC_PATH.write_text(json.dumps(spec, indent=1))
    (B / "critical_points_summary.json").write_text(json.dumps(summary, indent=1))
    for kind, lst in summary.items():
        ok = [x for x in lst if x["reliable"]]
        print(f"{kind:10s} {len(ok)}/{len(lst)} reliable")
    print()
    print("\nreliable points (said by the coach):")
    for s, v in sorted(spec.items()):
        for p in v["points"]:
            if p["reliable"]:
                print(f"  {s:10s} {p['id']:11s} fluent pass {p['fluent_pass']}  catches {p['catches']}  example at {p.get('example_s')}s")


if __name__ == "__main__":
    main()
