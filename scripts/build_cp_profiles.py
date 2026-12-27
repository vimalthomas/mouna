#!/usr/bin/env python3
"""Build each sign's CP profile: the range fluent signers use for every
measurable part (mouna.coach.cp_profile), from all its approved clips.

Writes data/references/cp_profiles.json  {sign: {feature: {p10,p50,p90,n}}}
Run from repo root:  ./venv/bin/python scripts/build_cp_profiles.py [--all-signers]

--all-signers: learn each sign from every main-form clip a reviewer did not
reject (approved + unreviewed), not only the ~11 approved ones. Cross-validated
in scripts/feedback_data_scaling.py: at the same false-alarm rate it names the
part that really differs about twice as often (minimal pairs, test signs).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_sign_references_v2 import load_raw_lookup  # noqa: E402
from mouna.coach.cp_profile import features, profile  # noqa: E402
from mouna.data.handedness import canonicalize_handedness  # noqa: E402

OUT = ROOT / "data/references/cp_profiles.json"
TOL_SCALE = 0.7   # chosen on tune signs (FA <= 10%, most right reasons): feedback_data_scaling.py, +all


def main() -> None:
    import os
    os.chdir(ROOT)
    raw = load_raw_lookup()
    dec = pd.read_csv(ROOT / "data/silver/qa/review_decisions.csv")
    ok = set(dec[dec.decision == "ok"].video_id.astype(str))
    v4 = pd.read_parquet(ROOT / "data/silver/keypoints/keypoints_official_split_v4canon.parquet", columns=["video_id", "gloss"])
    v4["vid"] = v4.video_id.astype(str)
    variants = json.loads((ROOT / "data/references/sign_variants.json").read_text()) if (ROOT / "data/references/sign_variants.json").exists() else {}
    rejected = set(dec[dec.decision != "ok"].video_id.astype(str))
    all_signers = "--all-signers" in sys.argv
    pool = v4[~v4.vid.isin(rejected) & v4.vid.isin(raw.keys())] if all_signers else v4[v4.vid.isin(ok)]
    out = {}
    for sign, sub in pool.groupby("gloss"):
        drop = {i for alt in variants.get(sign, {}).get("variations", []) for i in alt["video_ids"]}  # main form only
        feats = []
        for vid in sub.vid:
            if vid in drop or vid not in raw:
                continue
            f = features(canonicalize_handedness(np.asarray(raw[vid], dtype=np.float32), target="right"))
            if f:
                feats.append(f)
        if len(feats) >= 4:
            out[sign] = profile(feats)
            out[sign]["clips"] = len(feats)
            out[sign]["refs"] = "all_signers" if all_signers else "approved"
    # all-signers profiles go to their own file, used by the coach's findings (mouna.coach.compare.cp_findings)
    # with their cross-validated tolerance; the Score tab's calibrated cuts were fit on the approved-only file
    out_path = OUT.with_name("cp_profiles_all.json") if all_signers else OUT
    if all_signers:
        out["_meta"] = {"refs": "all_signers", "tolerance_scale": TOL_SCALE,
                        "chosen_by": "scripts/feedback_data_scaling.py: chosen on tune signs (5-fold), test signs FA 12.5% vs 16.9% today, right part 46% vs 44%"}
    out_path.write_text(json.dumps(out, indent=1))
    vals = [p for k, p in out.items() if not k.startswith("_")]
    print(f"{len(vals)} sign profiles -> {out_path.relative_to(ROOT)}; clips per sign: "
          f"min {min(p['clips'] for p in vals)}, median {int(np.median([p['clips'] for p in vals]))}")
    p = out.get("paper")
    if p:
        print("PAPER:", {k: (round(v['p10'], 2), round(v['p90'], 2)) for k, v in p.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
