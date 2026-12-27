"""Sign-specific critical features: the few details that EVERY fluent signer of a
sign does the same way and that set the sign apart from other signs (DARK: the
two hands cross; EAT: thumb meets fingertips at the mouth).

1. features(seq, aspect) measures ~100 details of one clip at the start, middle
   and end of the sign: per-finger extension and bend, finger spread, thumb
   contacts, index/middle crossing, palm and finger direction, location vs the
   nose, the other hand (gap, crossing, relative place, its shape), and how the
   hand changes (opening/closing, turning, net path, repetition).
2. learn(fluent, others) keeps, per sign, the details that fluent signers agree
   on (leave-one-out: each fluent clip falls inside the range built from the
   others) AND that most other signs' clips fall outside. Only approved clips are
   used, so the held-out benchmark attempts stay unseen.
3. check(att, model) flags only those details, worst first, in plain words.

Validated by scripts/critical_features_benchmark.py before the coach trusts it.
"""
from __future__ import annotations

import numpy as np

R, L = slice(54, 75), slice(33, 54)
TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "little": 20}
MCP = {"thumb": 2, "index": 5, "middle": 9, "ring": 13, "little": 17}
PIP = {"thumb": 3, "index": 6, "middle": 10, "ring": 14, "little": 18}
PHASES = ("start", "mid", "end")

# what each feature is about (family) and how to say it
FAMILY = {"ext": "handshape", "bend": "handshape", "spread": "handshape", "thumbto": "handshape", "cross": "handshape",
          "palm": "orientation", "point": "orientation", "loc": "location", "gap": "two_hands", "other": "two_hands",
          "xcross": "two_hands", "oshape": "two_hands", "opalm": "two_hands", "move": "movement", "change": "movement",
          "turn": "movement", "strokes": "movement", "travel": "movement"}


def family(name: str) -> str:
    return FAMILY.get(name.split("_")[0].split("@")[0], "other")


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _hand_feats(h: np.ndarray) -> dict:
    """h: (n, 21, 3) frames of one hand in true proportions -> per-frame arrays."""
    size = np.linalg.norm(h[:, 9] - h[:, 0], axis=1)
    size = np.where(size > 1e-6, size, np.nan)
    f = {}
    for k in TIPS:
        reach = np.linalg.norm(h[:, TIPS[k]] - h[:, 0], axis=1)
        base = np.linalg.norm(h[:, MCP[k]] - h[:, 0], axis=1)
        f[f"ext_{k}"] = reach / np.where(base > 1e-6, base, np.nan)
        a, b, c = h[:, MCP[k]], h[:, PIP[k]], h[:, TIPS[k] - 1]
        cos = np.sum(_unit(a - b) * _unit(c - b), axis=1)
        f[f"bend_{k}"] = 180 - np.degrees(np.arccos(np.clip(cos, -1, 1)))
    for a, b in (("index", "middle"), ("middle", "ring"), ("ring", "little")):
        da, db = _unit(h[:, TIPS[a]] - h[:, MCP[a]]), _unit(h[:, TIPS[b]] - h[:, MCP[b]])
        f[f"spread_{a}_{b}"] = np.degrees(np.arccos(np.clip(np.sum(da * db, axis=1), -1, 1)))
    for k in ("index", "middle", "little"):
        f[f"thumbto_{k}"] = np.linalg.norm(h[:, 4] - h[:, TIPS[k]], axis=1) / size
    f["thumbto_palm"] = np.linalg.norm(h[:, 4] - h[:, 17], axis=1) / size
    # index/middle crossing: fingertips' order across the knuckle line flips when crossed (R, crossed fingers)
    knuck = h[:, 5, :2] - h[:, 9, :2]
    tips = h[:, 8, :2] - h[:, 12, :2]
    f["cross_index_middle"] = np.sum(knuck * tips, axis=1) / np.maximum(np.linalg.norm(knuck, axis=1) ** 2, 1e-9)
    n = _unit(np.cross(h[:, 5] - h[:, 0], h[:, 17] - h[:, 0]))
    p = _unit(h[:, 12] - h[:, 9])
    for i, ax in enumerate("xyz"):
        f[f"palm_{ax}"] = n[:, i]
        f[f"point_{ax}"] = p[:, i]
    return f


def _phase_masks(n_core: int) -> dict:
    q = max(1, int(round(n_core * 0.25)))
    i = np.arange(n_core)
    return {"start": i < q, "mid": (i >= n_core // 2 - q // 2) & (i <= n_core // 2 + q // 2), "end": i >= n_core - q}


def features(seq, aspect: float = 4 / 3) -> dict | None:
    """One clip (canonical: dominant hand in the right slot), 225 floats per frame,
    normalized image coords. aspect = width / height of the video."""
    a = np.asarray(seq, dtype=np.float64).reshape(len(seq), 75, 3).copy()
    zero = np.all(a == 0, axis=2)
    a[:, :, 0] *= aspect          # true proportions: x and z in height units
    a[:, :, 2] *= aspect
    a[zero] = 0
    r_ok = ~np.all(zero[:, R], axis=1)
    sh_ok = ~zero[:, 11] & ~zero[:, 12] & ~zero[:, 0]
    if r_ok.sum() < 4 or sh_ok.sum() < 3:
        return None
    sw = float(np.median(np.linalg.norm(a[sh_ok, 11, :2] - a[sh_ok, 12, :2], axis=1))) or 1.0
    up = np.where(r_ok)[0]
    trim = int(round((up[-1] - up[0]) * 0.15))
    core = np.zeros(len(a), bool)
    core[up[0] + trim: up[-1] - trim + 1] = True
    core &= r_ok
    if core.sum() < 4:
        core = r_ok
    idx = np.where(core)[0]
    h = a[idx][:, R]
    hf = _hand_feats(h)
    masks = _phase_masks(len(idx))
    nose = np.where(sh_ok[idx, None], a[idx, 0, :2], np.nan)
    nose = np.where(np.isnan(nose), np.nanmedian(a[sh_ok, 0, :2], axis=0), nose)
    centre = h[:, [0, 5, 9, 13, 17], :2].mean(1)
    rel = (centre - nose) / sw
    l_ok = ~np.all(zero[idx][:, L], axis=1)
    hl = a[idx][:, L]
    size = np.nanmedian(np.linalg.norm(h[:, 9] - h[:, 0], axis=1))
    f: dict = {}
    for ph, m in masks.items():
        for k, v in hf.items():
            f[f"{k}@{ph}"] = float(np.nanmedian(v[m])) if m.any() else None
        f[f"loc_x@{ph}"], f[f"loc_y@{ph}"] = (float(v) for v in np.nanmedian(rel[m], axis=0))
        both = m & l_ok
        if both.sum() >= 1:
            cl = hl[both][:, [0, 5, 9, 13, 17], :2].mean(1)
            cr = centre[both]
            d = np.min(np.linalg.norm(h[both][:, :, None, :2] - hl[both][:, None, :, :2], axis=3), axis=(1, 2))
            f[f"gap@{ph}"] = float(np.median(d) / size)
            f[f"xcross@{ph}"] = float(np.median((cr[:, 0] - cl[:, 0]) / sw))   # sign flips when the hands cross
            f[f"other_dy@{ph}"] = float(np.median((cr[:, 1] - cl[:, 1]) / sw))
        else:
            f[f"gap@{ph}"] = f[f"xcross@{ph}"] = f[f"other_dy@{ph}"] = None
    f["two_hands"] = float(l_ok.mean())
    if l_ok.sum() >= 3:
        lf = _hand_feats(hl[l_ok])
        for k in ("ext_index", "ext_middle", "ext_little", "ext_thumb", "palm_x", "palm_y", "palm_z"):
            f[f"oshape_{k}" if k.startswith("ext") else f"opalm_{k[5:]}"] = float(np.nanmedian(lf[k]))
    # change over the sign: opening/closing, turning, net path, repetition
    s, e = masks["start"], masks["end"]
    f["change_open"] = float(np.nanmean([np.nanmedian(hf[f"ext_{k}"][e]) - np.nanmedian(hf[f"ext_{k}"][s]) for k in TIPS]))
    ns = _unit(np.nanmedian(np.stack([hf["palm_x"], hf["palm_y"], hf["palm_z"]], 1)[s], axis=0))
    ne = _unit(np.nanmedian(np.stack([hf["palm_x"], hf["palm_y"], hf["palm_z"]], 1)[e], axis=0))
    f["turn"] = float(np.degrees(np.arccos(np.clip(ns @ ne, -1, 1))))
    w = (h[:, 0, :2] - nose) / sw
    f["move_dx"], f["move_dy"] = (float(v) for v in (np.nanmedian(w[e], 0) - np.nanmedian(w[s], 0)))
    f["travel"] = float(np.nansum(np.linalg.norm(np.diff(w, axis=0), axis=1)))
    f["strokes"] = float(_strokes(w))
    return {k: v for k, v in f.items() if v is not None and np.isfinite(v)}


def _strokes(w: np.ndarray, min_amp=0.08) -> int:
    w = w[np.all(np.isfinite(w), axis=1)]
    if len(w) < 4:
        return 1
    c = w - w.mean(0)
    x = c @ np.linalg.svd(c, full_matrices=False)[2][0]
    turns, last, direction = 0, x[0], 0
    for v in x[1:]:
        d = v - last
        if abs(d) < min_amp:
            continue
        s_ = 1 if d > 0 else -1
        if direction and s_ != direction:
            turns += 1
        direction, last = s_, v
    return turns // 2 + 1


# smallest meaningful range half-width per feature kind (so a tight fluent cluster
# doesn't flag tiny tracker noise): units are the feature's own
FLOOR = {"ext": 0.15, "bend": 15.0, "spread": 8.0, "thumbto": 0.25, "cross": 0.25, "palm": 0.25, "point": 0.25,
         "loc": 0.25, "gap": 0.5, "xcross": 0.25, "other": 0.25, "oshape": 0.2, "opalm": 0.3, "change": 0.15,
         "turn": 25.0, "move": 0.25, "travel": 0.6, "strokes": 0.9, "two": 0.3}


def _kind(name: str) -> str:
    return name.split("_")[0].split("@")[0]


def _range(v: np.ndarray, name: str, margin: float):
    lo, hi = np.percentile(v, 10), np.percentile(v, 90)
    med = float(np.median(v))
    half = max((hi - lo) / 2 * (1 + margin), FLOOR.get(_kind(name), 0.2))
    return med - half, med + half, med


def learn(fluent: list[dict], others: list[dict], margin: float = 1.0, k: int = 4,
          min_loo: float = 0.95, min_out: float = 0.5, max_corr: float = 0.8) -> dict:
    """Pick this sign's critical features. fluent: approved clips of the sign;
    others: approved clips of other signs."""
    names = sorted({n for c in fluent for n in c})
    cand = []
    for n in names:
        v = np.array([c[n] for c in fluent if n in c], float)
        if len(v) < max(5, 0.8 * len(fluent)):
            continue
        # leave-one-out: does each fluent clip fall inside the range built without it?
        inside = []
        for i in range(len(v)):
            lo, hi, _ = _range(np.delete(v, i), n, margin)
            inside.append(lo <= v[i] <= hi)
        loo = float(np.mean(inside))
        if loo < min_loo:
            continue
        lo, hi, med = _range(v, n, margin)
        ov = np.array([c[n] for c in others if n in c], float)
        if len(ov) < 10:
            continue
        out = float(np.mean((ov < lo) | (ov > hi)))
        if out < min_out:
            continue
        cand.append((out * loo, n, lo, hi, med, out, loo))
    cand.sort(reverse=True)
    chosen = []
    for score, n, lo, hi, med, out, loo in cand:
        if len(chosen) >= k:
            break
        # skip details that just repeat one already chosen (same thing at another moment)
        redundant = False
        for c in chosen:
            pairs = [(x[n], x[c["name"]]) for x in fluent + others if n in x and c["name"] in x]
            if len(pairs) > 10:
                p = np.array(pairs)
                if np.std(p[:, 0]) > 1e-9 and np.std(p[:, 1]) > 1e-9 and abs(np.corrcoef(p.T)[0, 1]) > max_corr:
                    redundant = True
                    break
        if not redundant:
            chosen.append({"name": n, "lo": lo, "hi": hi, "median": med, "others_outside": round(out, 3), "fluent_loo": round(loo, 3)})
    return {"features": chosen, "clips": len(fluent)}


def check(att: dict, model: dict) -> list[dict]:
    """Critical details this attempt misses, worst first: {name, family, value, lo, hi, how_far, direction}."""
    out = []
    for c in model.get("features", []):
        x = att.get(c["name"])
        if x is None:
            if _kind(c["name"]) in ("gap", "xcross", "other", "oshape", "opalm"):
                out.append({**c, "family": family(c["name"]), "value": None, "how_far": 9.0, "direction": "missing"})
            continue
        if x < c["lo"] or x > c["hi"]:
            width = max(c["hi"] - c["lo"], 1e-6)
            far = (c["lo"] - x if x < c["lo"] else x - c["hi"]) / width
            out.append({**c, "family": family(c["name"]), "value": x, "how_far": round(float(far), 3),
                        "direction": "low" if x < c["lo"] else "high"})
    return sorted(out, key=lambda d: -d["how_far"])
