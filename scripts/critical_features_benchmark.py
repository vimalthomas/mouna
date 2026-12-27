#!/usr/bin/env python3
"""Sign-specific critical features (mouna.coach.critical) vs today's CP-profile
checks, on the judgement benchmark's held-out attempts.

Models are learned from approved clips only (main form); benchmark attempts were
never approved, so they are unseen. Settings (margin, how many features, how
distinctive) are chosen on the TUNE signs (cp_tolerances.json) with false alarm
on correct signing <= 10%, then reported on the TEST signs.

Per method:
  false_alarm   correct attempts with any flag
  catches       wrong-sign attempts with any flag (all, and minimal pairs:
                signs that differ from the target in exactly one ASL-LEX part)
  explains      of flagged wrong attempts whose top flag's part has an answer
                key, the share where ASL-LEX says that part really differs
Writes data/references/critical_features.json (the models, chosen settings)
and data/references/judgement_benchmark/critical_summary.json.
Run from repo root:  ./venv/bin/python scripts/critical_features_benchmark.py
"""
import json
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_sign_references_v2 import load_raw_lookup  # noqa: E402
from mouna.coach import critical  # noqa: E402
from mouna.coach.cp_profile import compare as cp_compare, features as cp_features  # noqa: E402
from mouna.data.handedness import canonicalize_handedness  # noqa: E402

B = ROOT / "data/references/judgement_benchmark"
SPLIT = json.loads((ROOT / "data/references/cp_tolerances.json").read_text())
TUNE, TEST = set(SPLIT["tune_signs"]), set(SPLIT["test_signs"])
SIZES = json.loads((ROOT / "data/references/video_sizes.json").read_text())
# which ASL-LEX difference column answers each feature family
KEY = {"handshape": ["differs_handshape"], "location": ["differs_location", "differs_location_detail"],
       "movement": ["differs_movement"], "two_hands": ["differs_hands", "differs_movement", "differs_location_detail"]}
PARTS = ["differs_handshape", "differs_location", "differs_movement", "differs_hands"]


def aspect(vid: str) -> float:
    w, h = SIZES.get(vid, (640, 480))
    return w / h if h else 4 / 3


def main() -> None:
    raw = load_raw_lookup()
    rows = pd.read_csv(B / "rows.csv.gz")
    rows["video_id"] = rows.video_id.astype(str)
    signs = sorted(set(rows.target))
    dec = pd.read_csv(ROOT / "data/silver/qa/review_decisions.csv")
    ok = set(dec[dec.decision == "ok"].video_id.astype(str))
    v4 = pd.read_parquet(ROOT / "data/silver/keypoints/keypoints_official_split_v4canon.parquet", columns=["video_id", "gloss"])
    v4["vid"] = v4.video_id.astype(str)
    variants = json.loads((ROOT / "data/references/sign_variants.json").read_text())
    canon = lambda vid: canonicalize_handedness(np.asarray(raw[vid], dtype=np.float32), target="right")  # noqa: E731

    fluent = {}
    for sign, sub in v4[v4.vid.isin(ok) & v4.gloss.isin(signs)].groupby("gloss"):
        drop = {i for alt in variants.get(sign, {}).get("variations", []) for i in alt["video_ids"]}
        fs = []
        for vid in sub.vid:
            if vid in drop or vid not in raw:
                continue
            f = critical.features(canon(vid), aspect(vid))
            if f:
                fs.append(f)
        if len(fs) >= 6:
            fluent[sign] = fs
    print(f"fluent clips: {sum(map(len, fluent.values()))} over {len(fluent)} signs")

    att, att_cp = {}, {}
    for vid in rows.video_id.unique():
        if vid in raw:
            seq = canon(vid)
            att[vid] = critical.features(seq, aspect(vid))
            att_cp[vid] = cp_features(seq)
    rows = rows[rows.video_id.map(lambda v: att.get(v) is not None) & rows.target.isin(fluent)].copy()
    rows["minimal"] = (~rows.same) & (rows[PARTS].fillna(False).astype(int).sum(axis=1) == 1)
    print(f"benchmark attempts with features: {len(rows)} (correct {int(rows.same.sum())})")

    def models(margin, k, min_out):
        return {s: critical.learn(fluent[s], [c for t, cs in fluent.items() if t != s for c in cs[:25]],
                                  margin=margin, k=k, min_out=min_out) for s in fluent}

    def score(df, flags_fn):
        flags = [flags_fn(r) for r in df.itertuples()]
        df = df.assign(flag=[bool(f) for f in flags], top=[f[0] if f else None for f in flags])
        same, wrong = df[df.same], df[~df.same]
        mp = df[df.minimal]
        def explained(sub):
            out = []
            for r in sub[sub.flag].itertuples():
                cols = KEY.get(r.top)
                if not cols:
                    continue
                vals = [getattr(r, c) for c in cols if pd.notna(getattr(r, c))]
                if vals:
                    out.append(any(bool(v) for v in vals))
            return out
        exp, exp_mp = explained(wrong), explained(df[df.minimal])
        return {"false_alarm": round(float(same.flag.mean()), 3), "catches": round(float(wrong.flag.mean()), 3),
                "catches_minimal_pairs": round(float(mp.flag.mean()), 3) if len(mp) else None,
                "explains": round(float(np.mean(exp)), 3) if exp else None,
                # minimal pairs: only one part differs, so naming the part is a real test
                "explains_minimal_pairs": round(float(np.mean(exp_mp)), 3) if exp_mp else None,
                "right_reason_minimal_pairs": round(float(np.sum(exp_mp)) / len(mp), 3) if len(mp) else None,
                "n_correct": int(len(same)), "n_wrong": int(len(wrong)), "n_minimal": int(len(mp)), "n_explained": len(exp)}

    # today's checks (calibrated tolerances), top finding's part
    cp_prof = json.loads((ROOT / "data/references/cp_profiles.json").read_text())
    fam = {"handshape": "handshape", "location": "location", "movement": "movement"}

    def cp_flags(r):
        f, p = att_cp.get(r.video_id), cp_prof.get(r.target)
        if not f or not p:
            return []
        return [fam.get(x["part"], x["part"]) for x in cp_compare(f, p, r.target)]

    def cf_flags(ms):
        return lambda r: [critical.family(x["name"]) for x in critical.check(att[r.video_id], ms[r.target])]

    def combined(ms):
        # the coach's reason: a sign-specific critical detail when one is clearly missed, else today's top check
        def f(r):
            cf = [critical.family(x["name"]) for x in critical.check(att[r.video_id], ms[r.target])]
            return cf + [x for x in cp_flags(r) if x not in cf] if cf else cp_flags(r)
        return f

    tune, test = rows[rows.target.isin(TUNE)], rows[rows.target.isin(TEST)]
    grid = []
    for margin, k, min_out in product((1.0, 2.0, 3.0, 4.0), (1, 2, 3), (0.5, 0.7, 0.85)):
        ms = models(margin, k, min_out)
        s = score(tune, cf_flags(ms))
        sc = score(tune, combined(ms))
        grid.append({"margin": margin, "k": k, "min_out": min_out, **s, "combined": sc})
        print(f"  tune margin={margin} k={k} min_out={min_out}: critical FA {s['false_alarm']} catches {s['catches']} "
              f"right-reason(minimal) {s['right_reason_minimal_pairs']} | combined FA {sc['false_alarm']} "
              f"right-reason(minimal) {sc['right_reason_minimal_pairs']} explains(minimal) {sc['explains_minimal_pairs']}")
    # choose for the COMBINED method (what the coach would use): false alarm no worse than today's,
    # then the most attempts where the named part is the one that really differs (minimal pairs)
    today_fa = score(tune, cp_flags)["false_alarm"]
    okg = [g for g in grid if g["combined"]["false_alarm"] <= today_fa + 0.01]
    best = max(okg or grid, key=lambda g: (g["combined"]["explains_minimal_pairs"] or 0))
    ms = models(best["margin"], best["k"], best["min_out"])
    summary = {
        "chosen": {k: best[k] for k in ("margin", "k", "min_out")},
        "tune": {"critical": score(tune, cf_flags(ms)), "today": score(tune, cp_flags), "combined": score(tune, combined(ms))},
        "test": {"critical": score(test, cf_flags(ms)), "today": score(test, cp_flags), "combined": score(test, combined(ms))},
        "grid": grid,
    }
    (B / "critical_summary.json").write_text(json.dumps(summary, indent=1))
    (ROOT / "data/references/critical_features.json").write_text(json.dumps(
        {"settings": summary["chosen"], "test": summary["test"]["critical"], "signs": ms}, indent=1))
    print(json.dumps({k: summary[k] for k in ("chosen", "tune", "test")}, indent=1))
    for s in ("dark", "eat", "drink", "help", "birthday", "black", "who", "can", "hot"):
        if s in ms:
            print(s.upper(), [(f["name"], round(f["lo"], 2), round(f["hi"], 2), f["others_outside"]) for f in ms[s]["features"]])


if __name__ == "__main__":
    main()
