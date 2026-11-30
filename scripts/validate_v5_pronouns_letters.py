#!/usr/bin/env python3
"""Can the recognizer's embedding grade the v5 pronouns and letters (never trained on)?
Same test as validate_untrained_signs.py: centroids from half the signers, tested on
the other half, against all trained practice signs too. Letters with clips from only
one signer (C, L, X, Y, Z: our own recordings) are split by clip instead, which is
optimistic. Also reports, among the new signs only, which ones get mistaken for which.
Run: ./venv/bin/python scripts/validate_v5_pronouns_letters.py
"""
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = ["src", "scripts"]
from build_sign_references_v2 import DECISIONS_PATH, MAX_SEQ_LEN, MODEL_PATH, V4CANON_PATH, load_raw_lookup  # noqa: E402
from mouna.coach.compare import GOOD_SIMILARITY_THRESHOLD as GOOD  # noqa: E402
from mouna.data.handedness import canonicalize_handedness  # noqa: E402
from mouna.data.part_normalize import normalize_per_part  # noqa: E402
from mouna.models.transformer import PoseTransformer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "data/silver/keypoints_v2/keypoints_v5_pron_letters_raw.parquet"


def main():
    ck = torch.load(ROOT / MODEL_PATH, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = PoseTransformer(**{k: v for k, v in cfg.items() if k != "num_classes"}, num_classes=cfg["num_classes"])
    m.load_state_dict(ck["model_state_dict"]); m.eval()

    def emb(flat):
        n = normalize_per_part(canonicalize_handedness(np.asarray(flat, dtype=np.float32), target="right"))
        T = min(len(n), MAX_SEQ_LEN); x = np.zeros((MAX_SEQ_LEN, n.shape[1]), np.float32); x[:T] = n[:T]
        with torch.no_grad():
            e = m.forward_features(torch.from_numpy(x)[None], torch.tensor([T]))[0].numpy()
        return e / (np.linalg.norm(e) + 1e-8)

    rows = []
    for _, r in pd.read_parquet(NEW).query("success").iterrows():
        rows.append((r.gloss, r.signer, emb(pickle.loads(r.keypoints_pickle)), r.kind))
    dec = pd.read_csv(ROOT / DECISIONS_PATH); ok = set(dec[dec.decision == "ok"].video_id.astype(str))
    v4 = pd.read_parquet(ROOT / V4CANON_PATH, columns=["video_id", "gloss", "source"])
    v4["vid"] = v4.video_id.astype(str); v4 = v4[v4.vid.isin(ok) & (v4.source != "openpose_recovered")]
    raw = load_raw_lookup()
    for _, r in v4.iterrows():
        f = raw.get(r.vid)
        if f is not None:
            rows.append((r.gloss, r.vid.split("-")[0] if r.source == "asl_citizen" else r.vid, emb(f), "trained"))
    df = pd.DataFrame(rows, columns=["sign", "signer", "e", "kind"])
    df = df[df.groupby("sign").sign.transform("size") >= 6]

    rng = np.random.default_rng(0)
    train, test = [], []
    for s, g in df.groupby("sign"):
        signers = g.signer.unique(); rng.shuffle(signers)
        if len(signers) >= 2:
            half = set(signers[: max(1, len(signers) // 2)])
            tr, te = g[g.signer.isin(half)], g[~g.signer.isin(half)]
        else:                                   # one signer: split by clip
            idx = rng.permutation(len(g)); tr, te = g.iloc[idx[: len(g) // 2]], g.iloc[idx[len(g) // 2:]]
        train.append(tr); test.append(te)
    train, test = pd.concat(train), pd.concat(test)
    signs = sorted(train.sign.unique())
    C = np.stack([np.mean(np.stack(train[train.sign == s].e), 0) for s in signs])
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    E = np.stack(test.e); sims = E @ C.T
    lab = np.array([signs.index(s) for s in test.sign])
    kind = dict(zip(df.sign, df.kind))
    out = []
    for i, s in enumerate(signs):
        mine = lab == i
        top = sims[mine].argmax(1)
        wrong = Counter(signs[j] for j in top if j != i).most_common(2)
        out.append({"sign": s, "kind": kind[s], "n_test": int(mine.sum()),
                    "hit": (sims[mine, i] >= GOOD).mean(), "false": (sims[~mine, i] >= GOOD).mean(),
                    "top1": (top == i).mean(), "sim": sims[mine, i].mean(),
                    "mistaken_for": ", ".join(f"{w}({n})" for w, n in wrong)})
    r = pd.DataFrame(out)
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 40)
    for k in ("pronoun", "letter"):
        print(f"\n== {k}s"); print(r[r.kind == k].drop(columns="kind").round(2).to_string(index=False))
    for k in ("pronoun", "letter", "trained"):
        print(f"mean {k:8s}:", r[r.kind == k][["hit", "false", "top1", "sim"]].mean().round(3).to_dict())
    r.to_csv(ROOT / "data/references/v5_pron_letters_validation.csv", index=False)


if __name__ == "__main__":
    main()
