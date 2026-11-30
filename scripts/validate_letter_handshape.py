#!/usr/bin/env python3
"""Letters are held handshapes, which the sign model can't tell apart
(validate_v5_pronouns_letters.py: right letter named 42% of the time). Test a
dedicated handshape check instead: per clip, the signing hand's shape while held
(wrist-centred, scaled by palm size, left hands mirrored, orientation kept since
G/H, K/P, U/H differ only in orientation; finger bend angles; J and Z also get
the tip's path), then a simple classifier. The shape is taken from the steadiest
10 frames (clips include raising and lowering the hand).
Tested on people it never saw: each signer's clips are held out in turn
(our own recordings are one signer, so when they're held out C, L, X, Y, Z can't
be tested: no other signer made them).
Run: ./venv/bin/python scripts/validate_letter_handshape.py
"""
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "data/silver/keypoints_v2/keypoints_v5_pron_letters_raw.parquet"
CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]


def hand_frames(flat):
    k = np.asarray(flat, np.float32).reshape(len(flat), 75, 3)
    L, R = k[:, 33:54], k[:, 54:75]
    nl, nr = (np.abs(L).sum((1, 2)) > 0).sum(), (np.abs(R).sum((1, 2)) > 0).sum()
    H, left = (L, True) if nl > nr else (R, False)
    present = np.abs(H).sum((1, 2)) > 0
    return H[present], left, k[present, :33]


def held(P, H, win=10):
    """The steadiest stretch of the clip: clips include raising the hand into the
    letter and lowering it after, so use the window where the shape and the hand's
    place change least."""
    n = len(P)
    if n <= win:
        return P
    shape_move = np.r_[0, np.abs(np.diff(P[:, :, :2], axis=0)).mean((1, 2))]
    place_move = np.r_[0, np.linalg.norm(np.diff(H[:, 0, :2], axis=0), axis=1) * 20]
    m = shape_move + place_move
    cost = np.convolve(m, np.ones(win), "valid")
    i = int(np.argmin(cost))
    return P[i:i + win]


def features(flat):
    H, left, pose = hand_frames(flat)
    if len(H) < 5:
        return None
    H = H.copy()
    if left:
        H[..., 0] = 1 - H[..., 0]
    P = H - H[:, :1]
    scale = np.linalg.norm(P[:, 9], axis=1, keepdims=True)[..., None] + 1e-6
    P = P / scale
    shape = np.median(held(P, H), 0)                               # 21x3 held shape
    ang = []
    for ch in CHAINS:                                              # finger bend: cos of each joint
        for a, b, c in zip(ch, ch[1:], ch[2:]):
            u, v = shape[a] - shape[b], shape[c] - shape[b]
            ang.append(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6))
    tips = shape[[4, 8, 12, 16, 20]]
    d = [np.linalg.norm(tips[i] - tips[j]) for i in range(5) for j in range(i + 1, 5)]
    sw = np.linalg.norm(pose[:, 11, :2] - pose[:, 12, :2], axis=1).mean() + 1e-6   # shoulder width
    path = []
    for t in (8, 20):                                              # index and little-finger tip paths (Z, J)
        xy = H[:, t, :2] / sw
        path += [np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), np.abs(np.diff(xy, axis=0)).sum() / max(len(xy), 1)]
    return np.concatenate([shape[1:, :2].ravel(), shape[1:, 2].ravel() * 0.5, ang, d, path])


def main():
    df = pd.read_parquet(NEW).query("success and kind == 'letter'")
    X, y, g = [], [], []
    for _, r in df.iterrows():
        f = features(pickle.loads(r.keypoints_pickle))
        if f is not None:
            X.append(f); y.append(r.gloss); g.append(r.signer)
    X, y, g = np.array(X), np.array(y), np.array(g)
    print(f"{len(y)} letter clips, {len(set(g))} signers, {X.shape[1]} features")
    models = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)),
              "nearest-3": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(3))}
    for name, mk in models.items():
        right, total, own_r, own_t, conf, per = 0, 0, 0, 0, Counter(), {}
        for s in sorted(set(g)):
            te = g == s
            m = mk().fit(X[~te], y[~te])
            known = np.isin(y[te], y[~te])                         # letters another signer also made
            pred = m.predict(X[te][known]); truth = y[te][known]
            right += (pred == truth).sum(); total += len(truth)
            if s.startswith("own"):
                own_r, own_t = (pred == truth).sum(), len(truth)
            for t, p in zip(truth, pred):
                per.setdefault(t, []).append(t == p)
                if t != p:
                    conf[(t.upper(), p.upper())] += 1
        print(f"\n{name}: right letter for an unseen person {right}/{total} = {right / total:.0%}"
              f"  (trained on dataset signers only, tested on your recordings: {own_r}/{own_t} = {own_r / max(own_t, 1):.0%})")
        print("  per letter:", " ".join(f"{k.upper()}:{np.mean(v):.0%}" for k, v in sorted(per.items())))
        print("  most confused (true->said):", ", ".join(f"{a}->{b}({n})" for (a, b), n in conf.most_common(10)))


if __name__ == "__main__":
    main()
