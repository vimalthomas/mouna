#!/usr/bin/env python3
"""Does learning each sign from ALL its signers (not just the ~11 approved clips)
make the part feedback more accurate?  (TO-DO: sign-specific feedback, item 1.)

Reference sets per sign:
  approved   the human-approved main-form clips (today)
  + unused   plus the sign's clips that are neither approved, rejected nor in the benchmark
  + all      plus 4/5 of the benchmark's correct clips of that sign (5-fold: each
             correct attempt is scored by references that never saw it)
Methods: today's CP-profile checks (mouna.coach.cp_profile, calibrated
tolerances, swept by a scale factor) and the sign-specific critical features
(mouna.coach.critical). Measured on the TEST signs (cp_tolerances.json):
  false_alarm             correct attempts with any part flagged
  catches                 wrong-sign attempts with any part flagged
  right_reason_minimal    minimal pairs (only one ASL-LEX part differs) where the
                          TOP flagged part is the one that differs
Writes data/references/judgement_benchmark/data_scaling.json
"""
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from build_sign_references_v2 import load_raw_lookup  # noqa: E402
from mouna.coach import critical  # noqa: E402
from mouna.coach import cp_profile as cp  # noqa: E402
from mouna.data.handedness import canonicalize_handedness  # noqa: E402

B = ROOT / "data/references/judgement_benchmark"
SPLIT = json.loads((ROOT / "data/references/cp_tolerances.json").read_text())
TUNE, TEST = set(SPLIT["tune_signs"]), set(SPLIT["test_signs"])
SIZES = json.loads((ROOT / "data/references/video_sizes.json").read_text())
KEY = {"handshape": ["differs_handshape"], "location": ["differs_location", "differs_location_detail"],
       "movement": ["differs_movement"], "two_hands": ["differs_hands", "differs_movement", "differs_location_detail"]}
PARTS = ["differs_handshape", "differs_location", "differs_movement", "differs_hands"]
FOLDS = 5


def fold_of(vid: str) -> int:
    return zlib.crc32(vid.encode()) % FOLDS


def main() -> None:
    raw = load_raw_lookup()
    rows = pd.read_csv(B / "rows.csv.gz")
    rows["video_id"] = rows.video_id.astype(str)
    signs = sorted(set(rows.target))
    dec = pd.read_csv(ROOT / "data/silver/qa/review_decisions.csv")
    dec["video_id"] = dec.video_id.astype(str)
    ok, bad = set(dec[dec.decision == "ok"].video_id), set(dec[dec.decision != "ok"].video_id)
    v4 = pd.read_parquet(ROOT / "data/silver/keypoints/keypoints_official_split_v4canon.parquet", columns=["video_id", "gloss"])
    v4["vid"] = v4.video_id.astype(str)
    variants = json.loads((ROOT / "data/references/sign_variants.json").read_text())
    bench = set(rows.video_id)
    corr_bench = rows[rows.same].groupby("target").video_id.apply(set).to_dict()

    cf, cpf = {}, {}
    def feats(vid):
        if vid not in cf:
            if vid in raw:
                seq = canonicalize_handedness(np.asarray(raw[vid], dtype=np.float32), target="right")
                w, h = SIZES.get(vid, (640, 480))
                cf[vid], cpf[vid] = critical.features(seq, w / h if h else 4 / 3), cp.features(seq)
            else:
                cf[vid] = cpf[vid] = None
        return cf[vid], cpf[vid]

    pools = {}
    for sign, sub in v4[v4.gloss.isin(signs) & v4.vid.isin(raw.keys())].groupby("gloss"):
        drop = {i for alt in variants.get(sign, {}).get("variations", []) for i in alt["video_ids"]}
        vids = [v for v in sub.vid if v not in drop]
        pools[sign] = {"approved": [v for v in vids if v in ok],
                       "unused": [v for v in vids if v not in ok and v not in bad and v not in bench],
                       "bench_correct": [v for v in vids if v in corr_bench.get(sign, set())]}
    for vid in set(rows.video_id) | {v for p in pools.values() for l in p.values() for v in l}:
        feats(vid)
    print("features:", sum(x is not None for x in cf.values()), "clips")

    rows = rows[rows.target.isin(pools) & rows.video_id.map(lambda v: cf.get(v) is not None and cpf.get(v) is not None)].copy()
    rows["minimal"] = (~rows.same) & (rows[PARTS].fillna(False).astype(int).sum(axis=1) == 1)
    rows["fold"] = rows.video_id.map(fold_of)
    base_tol = cp.tolerances()

    def refs(sign, setting, fold):
        p = pools[sign]
        out = list(p["approved"])
        if setting in ("+unused", "+all"):
            out += p["unused"]
        if setting == "+all":
            out += [v for v in p["bench_correct"] if fold_of(v) != fold]
        return [v for v in out if cf.get(v) is not None]

    def evaluate(setting, method, param):
        flags_top = {}
        for fold in range(FOLDS):
            part = rows[rows.fold == fold]
            models = {}
            for sign in part.target.unique():
                rv = refs(sign, setting, fold)
                if len(rv) < 5:
                    continue
                if method == "today":
                    models[sign] = cp.profile([cpf[v] for v in rv if cpf[v]])
                else:
                    margin, k, min_out = param
                    others = [cf[v] for t in pools if t != sign for v in pools[t]["approved"][:25] if cf.get(v)]
                    models[sign] = critical.learn([cf[v] for v in rv], others, margin=margin, k=k, min_out=min_out)
            for r in part.itertuples():
                m = models.get(r.target)
                if m is None:
                    continue
                if method == "today":
                    tol = {k: v * param for k, v in base_tol.items()}
                    fl = [x["part"] for x in cp.compare(cpf[r.video_id], m, r.target, tol)]
                else:
                    fl = [critical.family(x["name"]) for x in critical.check(cf[r.video_id], m)]
                flags_top[r.Index] = fl[0] if fl else None
        d = rows.loc[list(flags_top)].assign(top=pd.Series(flags_top))
        d["flag"] = d.top.notna()
        out = {}
        for name, sub in (("tune", d[d.target.isin(TUNE)]), ("test", d[d.target.isin(TEST)])):
            same, wrong, mp = sub[sub.same], sub[~sub.same], sub[sub.minimal]
            rr = []
            for r in mp.itertuples():
                cols = KEY.get(r.top) if r.top else None
                vals = [getattr(r, c) for c in cols if pd.notna(getattr(r, c))] if cols else []
                rr.append(bool(vals) and any(bool(v) for v in vals))
            out[name] = {"false_alarm": round(float(same.flag.mean()), 3), "catches": round(float(wrong.flag.mean()), 3),
                         "right_reason_minimal": round(float(np.mean(rr)), 3) if rr else None,
                         "n_correct": int(len(same)), "n_minimal": int(len(mp))}
        return out

    results = []
    settings = os.environ.get("REFS", "approved,+unused,+all").split(",")
    scales = [float(x) for x in os.environ.get("SCALES", "0.5,1.0,1.5,2.5,4.0").split(",")]
    only_today = os.environ.get("ONLY_TODAY") == "1"
    for setting in settings:
        n = [len(refs(s, setting, 0)) for s in pools]
        for scale in scales:
            r = evaluate(setting, "today", scale)
            results.append({"refs": setting, "median_refs": int(np.median(n)), "method": "today", "param": scale, **r})
            print(setting, "today x%.1f" % scale, r["test"])
        for param in (() if only_today else ((2.0, 1, 0.5), (3.0, 2, 0.5), (3.0, 1, 0.7), (4.0, 2, 0.6))):
            r = evaluate(setting, "critical", param)
            results.append({"refs": setting, "median_refs": int(np.median(n)), "method": "critical", "param": list(param), **r})
            print(setting, "critical", param, r["test"])
    (B / os.environ.get("OUT", "data_scaling.json")).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
