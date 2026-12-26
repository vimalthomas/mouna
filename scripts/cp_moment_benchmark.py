#!/usr/bin/env python3
"""Do the part checks get more trustworthy when measured at the sign's critical
moments instead of across the whole clip?

Today each part (handshape, location, palm) is the AVERAGE over every frame the hand
is visible, including the transition in (hand rising from the lap) and out. The
Movement-Hold view of sign structure (Liddell & Johnson 1989) says the sign proper
runs from the first hold to the last; transitions aren't part of it. This compares
three ways of measuring, everything else equal:
  whole  -- all frames with a hand (the app today)
  sign   -- first hold .. last hold (transitions cut off)
  holds  -- only the hold frames (the hand's target positions)
Holds = runs of >= 3 frames where the wrist moves slowly (below 30% of the clip's
fast speed), short wobbles merged -- the lab's event detector, in body-relative units.

For each variant the fluent-signer targets are rebuilt from the approved clips the
same way (majority vote), then held-out clips are graded against them, exactly like
scripts/judgement_benchmark.py: same sampling (seed 7, 10 correct + 2 per other sign),
same answer key (ASL-LEX 2.0). Reports per part and variant:
  false_alarm_correct  -- correct attempts flagged on that part
  catches              -- attempts where ASL-LEX says the part differs, flagged
  false_alarm_same     -- wrong signs that share the part, flagged anyway
Run from the repo root:  ./venv/bin/python scripts/cp_moment_benchmark.py
"""
import json
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mouna.coach.parameters import (classify_handshape_bucket, classify_location_bucket,  # noqa: E402
                                    classify_orientation_bucket, extract_dominant_hand_signal)
from mouna.data.handedness import canonicalize_handedness  # noqa: E402
from judgement_benchmark import asl_lex, code  # noqa: E402

PER_CORRECT, PER_WRONG = 10, 2
CLASSIFY = {"handshape": classify_handshape_bucket, "location": classify_location_bucket,
            "orientation": classify_orientation_bucket}
LEX_PART = {"handshape": "handshape", "location": "location"}   # palm isn't coded in ASL-LEX
TRAJ = ("location_traj", "handshape_curl", "orientation_traj")


def holds(loc: np.ndarray) -> list[tuple[int, int]]:
    """Runs of slow wrist movement (>= 3 frames), short gaps merged. loc: (T, 2) body-relative."""
    T = len(loc)
    if T < 5:
        return []
    sp = np.r_[0.0, np.linalg.norm(np.diff(loc, axis=0), axis=1)]
    sp = np.convolve(sp, np.ones(3) / 3, mode="same")
    fast = np.quantile(sp, 0.9)
    slow = max(0.3 * fast, 1e-3)
    runs, s = [], None
    for i, v in enumerate(sp < slow):
        if v and s is None:
            s = i
        if (not v or i == T - 1) and s is not None:
            e = i if v else i - 1
            if e - s + 1 >= 3:
                runs.append([s, e])
            s = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= 4:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [tuple(r) for r in merged]


def restrict(sig: dict | None, mode: str) -> dict | None:
    if sig is None or mode == "whole":
        return sig
    hs = holds(sig["location_traj"])
    if not hs:
        return sig                       # never stops: nothing to cut, keep the whole clip
    if mode == "sign":
        idx = np.arange(hs[0][0], hs[-1][1] + 1)
    else:
        idx = np.concatenate([np.arange(a, b + 1) for a, b in hs])
    if len(idx) < 3:
        return sig
    out = dict(sig)
    for k in TRAJ:
        out[k] = sig[k][idx]
    return out


def main() -> None:
    lex = asl_lex()
    from build_sign_references_v2 import load_raw_lookup
    raw = load_raw_lookup()
    dec = pd.read_csv(ROOT / "data/silver/qa/review_decisions.csv")
    dec["vid"] = dec.video_id.astype(str)
    approved = set(dec[dec.decision == "ok"].vid)
    reviewed = set(dec.vid)
    v4 = pd.read_parquet(ROOT / "data/silver/keypoints/keypoints_official_split_v4canon.parquet", columns=["video_id", "gloss", "source"])
    v4["vid"] = v4.video_id.astype(str)
    v4 = v4[(v4.source != "openpose_recovered") & v4.vid.map(lambda v: v in raw)]
    held = v4[~v4.vid.isin(reviewed)]
    pool = {g: list(s.vid) for g, s in held.groupby("gloss")}
    appr = {g: list(s.vid) for g, s in v4[v4.vid.isin(approved)].groupby("gloss")}

    refs = pickle.load(open(ROOT / "data/references/sign_references.pkl", "rb"))
    targets = sorted(w for w in refs if w in lex and refs[w].get("target_buckets") and w in pool and w in appr)
    others = sorted(g for g in pool if g in lex)

    sig_cache: dict[str, dict | None] = {}

    def signal(vid: str):
        if vid not in sig_cache:
            canon = canonicalize_handedness(np.asarray(raw[vid], dtype=np.float32), target="right")
            sig_cache[vid] = extract_dominant_hand_signal(canon)
        return sig_cache[vid]

    random.seed(7)
    jobs = []
    for a in targets:
        jobs += [(a, a, v) for v in random.sample(pool[a], min(PER_CORRECT, len(pool[a])))]
        for b in others:
            if b != a:
                jobs += [(a, b, v) for v in random.sample(pool[b], min(PER_WRONG, len(pool[b])))]
    print(f"{len(targets)} target signs, {len(jobs)} graded attempts", flush=True)

    results = {}
    for mode in ("whole", "sign", "holds"):
        tgt = {}
        for a in targets:
            sigs = [restrict(signal(v), mode) for v in appr[a]]
            sigs = [s for s in sigs if s is not None]
            tgt[a] = {p: Counter(f(s) for s in sigs).most_common(1)[0][0] for p, f in CLASSIFY.items()} if sigs else None
        rows = []
        for a, b, vid in jobs:
            s = restrict(signal(vid), mode)
            if s is None or tgt[a] is None:
                continue
            row = {"same": a == b}
            for p, f in CLASSIFY.items():
                row[f"flag_{p}"] = f(s) != tgt[a][p]
            for p, lp in LEX_PART.items():
                ca, cb = code(lex[a], lp), code(lex[b], lp)
                row[f"differs_{p}"] = None if ca is None or cb is None else ca != cb
            rows.append(row)
        df = pd.DataFrame(rows)
        res = {}
        for p in CLASSIFY:
            r = {"false_alarm_correct": round(df[df.same][f"flag_{p}"].mean(), 3)}
            if p in LEX_PART:
                d = df[~df.same & df[f"differs_{p}"].notna()]
                r["catches"] = round(d[d[f"differs_{p}"] == True][f"flag_{p}"].mean(), 3)        # noqa: E712
                r["false_alarm_same"] = round(d[d[f"differs_{p}"] == False][f"flag_{p}"].mean(), 3)  # noqa: E712
            res[p] = r
        results[mode] = res
        print(mode, json.dumps(res), flush=True)
    out = ROOT / "data/references/judgement_benchmark/cp_moment_comparison.json"
    out.write_text(json.dumps({"n_targets": len(targets), "n_attempts": len(jobs), "results": results}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
