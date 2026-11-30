#!/usr/bin/env python3
"""Can the five part scores alone (no sign model) tell the pronouns apart?
Retraining with pronouns is left to the later training phase, so for now their
verdict would come from the part scores. Per pronoun: clouds of handshape, palm,
location and movement built from half the signers (ASL Citizen participants),
tested on the other half, the same vectors as the live scores (mouna.coach.vectors).
A test clip "passes" a target when every part is within the fluent range
(unusualness <= CUT: at most as unusual as the most unusual 10% of fluent signers).
Reported: hit (right pronoun passes), false (another pronoun also passes as it),
top1 (closest pronoun by average unusualness is the right one).
Also the model fingerprint (cosine to the pronoun's centroid, same signer split) and
the two combined: "either" passes when parts OR fingerprint pass.
Run: ./venv/bin/python scripts/validate_pronoun_parts.py
"""
import pickle
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mouna.coach.vectors import Cloud, PathCloud, handshape_vector, location_vector, movement_path, palm_vector  # noqa: E402
from mouna.data.handedness import canonicalize_handedness  # noqa: E402

NEW = ROOT / "data/silver/keypoints_v2/keypoints_v5_pron_letters_raw.parquet"
BASE = Path.home() / "mouna/mouna"
CUT = 0.9
PARTS = {"handshape": handshape_vector, "palm": palm_vector, "location": location_vector, "movement": movement_path}


def size(path):
    c = cv2.VideoCapture(str(BASE / path)); wh = int(c.get(3)), int(c.get(4)); c.release(); return wh


def embedder():
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_sign_references_v2 import MAX_SEQ_LEN, MODEL_PATH
    from mouna.data.part_normalize import normalize_per_part
    from mouna.models.transformer import PoseTransformer
    ck = torch.load(ROOT / MODEL_PATH, map_location="cpu", weights_only=False); cfg = ck["config"]
    m = PoseTransformer(**{k: v for k, v in cfg.items() if k != "num_classes"}, num_classes=cfg["num_classes"])
    m.load_state_dict(ck["model_state_dict"]); m.eval()

    def emb(canon):
        n = normalize_per_part(canon); T = min(len(n), MAX_SEQ_LEN)
        x = np.zeros((MAX_SEQ_LEN, n.shape[1]), np.float32); x[:T] = n[:T]
        with torch.no_grad():
            e = m.forward_features(torch.from_numpy(x)[None], torch.tensor([T]))[0].numpy()
        return e / (np.linalg.norm(e) + 1e-8)
    return emb


def main():
    from mouna.coach.compare import GOOD_SIMILARITY_THRESHOLD as GOOD
    emb = embedder()
    df = pd.read_parquet(NEW).query("success and kind == 'pronoun'")
    rows = []
    for _, r in df.iterrows():
        seq = canonicalize_handedness(np.asarray(pickle.loads(r.keypoints_pickle), np.float32), target="right")
        w, h = size(r.path)
        v = {p: fn(seq, w, h) for p, fn in PARTS.items()}
        if all(x is not None for x in v.values()):
            rows.append({"sign": r.gloss, "signer": r.signer, "e": emb(seq), **v})
    d = pd.DataFrame(rows)
    print(f"{len(d)} pronoun clips with all parts measurable")
    rng = np.random.default_rng(0)
    tr, te = [], []
    for s, g in d.groupby("sign"):
        sg = g.signer.unique(); rng.shuffle(sg); half = set(sg[: len(sg) // 2])
        tr.append(g[g.signer.isin(half)]); te.append(g[~g.signer.isin(half)])
    tr, te = pd.concat(tr), pd.concat(te)
    signs = sorted(tr.sign.unique())
    clouds = {}
    for p, floor, own in (("handshape", 1.0, 0.5), ("palm", 0.05, 0.0), ("location", 0.05, 0.0)):
        allv = np.stack(tr[p].tolist()); scale = np.maximum(np.std(allv, 0), floor)
        clouds[p] = {s: Cloud(tr[tr.sign == s][p].tolist(), scale, own_weight=own) for s in signs}
    clouds["movement"] = {s: PathCloud(tr[tr.sign == s]["movement"].tolist()) for s in signs}

    def unusual(row, s):
        u = {p: clouds[p][s].unusualness(row[p]) for p in ("handshape", "palm", "location")}
        pc = clouds["movement"][s]
        u["movement"] = float(np.searchsorted(pc.null, pc.distances(row["movement"][None])[0], side="right") / len(pc.null))
        return u

    U = {(i, s): unusual(r, s) for i, r in te.iterrows() for s in signs}
    cen = {s: (lambda c: c / np.linalg.norm(c))(np.mean(np.stack(tr[tr.sign == s].e), 0)) for s in signs}
    FP = {(i, s): float(r.e @ cen[s]) >= GOOD for i, r in te.iterrows() for s in signs}
    out, fail_part = [], Counter()
    for s in signs:
        mine = te[te.sign == s]; others = te[te.sign != s]
        passes = lambda i, t: all(x <= CUT for x in U[(i, t)].values())  # noqa: E731
        hit = np.mean([passes(i, s) for i in mine.index])
        false = np.mean([passes(i, s) for i in others.index])
        either = lambda i, t: passes(i, t) or FP[(i, t)]  # noqa: E731
        both = lambda i, t: passes(i, t) and FP[(i, t)]  # noqa: E731
        ext = {"fp_hit": np.mean([FP[(i, s)] for i in mine.index]), "fp_false": np.mean([FP[(i, s)] for i in others.index]),
               "either_hit": np.mean([either(i, s) for i in mine.index]), "either_false": np.mean([either(i, s) for i in others.index]),
               "both_hit": np.mean([both(i, s) for i in mine.index]), "both_false": np.mean([both(i, s) for i in others.index])}
        top = [min(signs, key=lambda t: np.mean(list(U[(i, t)].values()))) for i in mine.index]
        for i in mine.index:
            for p, x in U[(i, s)].items():
                fail_part[p] += x > CUT
        wrong = Counter(t for t in top if t != s).most_common(2)
        out.append({"sign": s, "n_test": len(mine), "hit": hit, "false": false, "top1": np.mean([t == s for t in top]),
                    **ext, "mistaken_for": ", ".join(f"{w}({n})" for w, n in wrong)})
    r = pd.DataFrame(out)
    print(r.round(2).to_string(index=False))
    print("mean:", r.drop(columns=["sign", "n_test", "mistaken_for"]).mean().round(3).to_dict())
    print("right pronoun failed on (part counts):", dict(fail_part))
    r.to_csv(ROOT / "data/references/v5_pronoun_parts_validation.csv", index=False)


if __name__ == "__main__":
    main()
