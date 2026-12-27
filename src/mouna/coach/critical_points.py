"""Sign-specific critical points: the few things a sign MUST have, written per sign
(ACCIDENT: the fists meet; DARK: the hands cross in front of the face; WHO: brows
furrowed; EAT: the hand taps the mouth). Each point is a typed check with the
moment it belongs to, plain words for the learner, and the joints to highlight
when the app SHOWS it (show-and-tell).

The spec (data/references/critical_points.json) is seeded from ASL-LEX 2.0's
expert coding (contact, one/two hands, minor location, repetition) and then
hand-edited (data/references/critical_points_overrides.json) for what ASL-LEX
can't say. scripts/critical_points_benchmark.py measures every point on
held-out signers; the coach only states a point that proved reliable.

check(sign, seq, aspect, face) -> [{id, kind, met (True/False/None), value,
need, moment (frame), say, show}] for one attempt (canonical 225-float frames,
dominant hand in the right slot; face = per-frame blendshape dicts or None).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning, module=__name__)

ROOT = Path(__file__).resolve().parents[3]
SPEC_PATH = ROOT / "data/references/critical_points.json"
R, L = slice(54, 75), slice(33, 54)
TIP = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "little": 20}
MCP = {"thumb": 2, "index": 5, "middle": 9, "ring": 13, "little": 17}


# ---------------------------------------------------------------- measurement
def _prep(seq, aspect: float):
    a = np.asarray(seq, dtype=np.float64).reshape(len(seq), 75, 3).copy()
    zero = np.all(a == 0, axis=2)
    a[:, :, 0] *= aspect
    a[:, :, 2] *= aspect          # MediaPipe z is on x's scale
    a[zero] = np.nan
    return a


def _sw(a) -> float:
    d = np.linalg.norm(a[:, 11, :2] - a[:, 12, :2], axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) else 1.0


def _hand_ok(h):
    return np.isfinite(h[:, 0, 0])


def _ext(h, finger):
    """finger straightness per frame: tip->wrist / knuckle->wrist (~2 straight, ~1 curled), in 3D so a flat
    hand seen edge-on (HELP's palm-up base hand) isn't read as curled."""
    reach = np.linalg.norm(h[:, TIP[finger]] - h[:, 0], axis=1)
    base = np.linalg.norm(h[:, MCP[finger]] - h[:, 0], axis=1)
    return reach / np.where(base > 1e-9, base, np.nan)


def _face_points(a):
    """Approximate face landmarks from the body pose (always present): nose, eyes, mouth, chin, forehead."""
    nose = a[:, 0, :2]
    eyes = np.nanmean(a[:, [2, 5], :2], axis=1)
    mouth = np.nanmean(a[:, [9, 10], :2], axis=1)
    chin = mouth + (mouth - nose) * 0.9
    forehead = eyes + (eyes - mouth) * 0.8
    chest = np.nanmean(a[:, [11, 12], :2], axis=1)
    chest = chest + np.array([0, 1]) * 0.35 * _sw(a)
    return {"nose": nose, "eyes": eyes, "mouth": mouth, "lips": mouth, "chin": chin, "forehead": forehead, "chest": chest}


def _first_true(mask):
    idx = np.where(mask)[0]
    return int(idx[0]) if len(idx) else None


def measure(seq, aspect: float = 4 / 3, face: list | None = None) -> dict:
    """Per-frame series the checks read. Everything in shoulder widths (sw) or hand sizes."""
    a = _prep(seq, aspect)
    sw = _sw(a)
    r, l = a[:, R], a[:, L]
    rok, lok = _hand_ok(r), _hand_ok(l)
    size = np.nanmedian(np.linalg.norm(r[:, 9, :2] - r[:, 0, :2], axis=1)) if rok.any() else sw * 0.4
    centre_r = np.nanmean(r[:, [0, 5, 9, 13, 17], :2], axis=1)
    centre_l = np.nanmean(l[:, [0, 5, 9, 13, 17], :2], axis=1)
    out = {"n": len(a), "sw": sw, "size": float(size), "r_ok": rok, "l_ok": lok, "centre_r": centre_r, "centre_l": centre_l,
           "face": _face_points(a), "r": r, "l": l}
    both = rok & lok
    gap = np.full(len(a), np.nan)
    if both.any():
        d = np.linalg.norm(r[both][:, :, None, :2] - l[both][:, None, :, :2], axis=3)
        gap[both] = np.nanmin(d, axis=(1, 2)) / size
    out["gap"] = gap
    sh_y = np.nanmean(a[:, [11, 12], 1], axis=1)
    out["l_raised"] = lok & (l[:, 0, 1] < sh_y + 0.85 * sw)
    out["r_raised"] = rok & (r[:, 0, 1] < sh_y + 0.85 * sw)
    out["xorder"] = (centre_r[:, 0] - centre_l[:, 0]) / sw          # sign flips when the hands cross
    out["ext"] = {f: _ext(r, f) for f in TIP}
    out["ext_l"] = {f: _ext(l, f) for f in TIP}
    if face:
        bd = [np.mean([fr.get("browDownLeft", 0), fr.get("browDownRight", 0)]) if fr else np.nan for fr in face]
        bu = [np.mean([fr.get("browInnerUp", 0), fr.get("browOuterUpLeft", 0), fr.get("browOuterUpRight", 0)]) if fr else np.nan for fr in face]
        out["brow_down"], out["brow_up"] = np.asarray(bd, float), np.asarray(bu, float)
    return out


def _shape(m, ext, which, h=None):
    """handshape classes from finger straightness: fist (S/A), flat (B/5), index (1/L), thumb_up (A with thumb out)."""
    four = np.nanmedian(np.stack([ext["index"], ext["middle"], ext["ring"], ext["little"]]), axis=0)
    if which == "fist":
        return four < 1.35
    if which == "flat":
        return four > 1.65
    if which == "index":
        others = np.nanmedian(np.stack([ext["middle"], ext["ring"], ext["little"]]), axis=0)
        return (ext["index"] > 1.6) & (others < 1.4)
    if which == "thumb_up":
        # A-hand thumbs up: a fist with the thumb tip above the knuckles (image y grows downward)
        size = np.linalg.norm(h[:, 9, :2] - h[:, 0, :2], axis=1)
        return (four < 1.45) & (h[:, 4, 1] < np.nanmin(h[:, [5, 9], 1], axis=1) - 0.15 * size)
    raise ValueError(which)


def _window(n, when):
    lo, hi = {"start": (0.0, 0.4), "middle": (0.25, 0.75), "end": (0.6, 1.0), "any": (0.0, 1.0)}[when]
    i = np.arange(n)
    return (i >= int(lo * n)) & (i <= int(np.ceil(hi * n)))


def _signing(m):
    """frames the hand is up and signing (trim the raise from rest and the drop)."""
    ok = m["r_ok"]
    if not ok.any():
        return ok
    idx = np.where(ok)[0]
    trim = int(round((idx[-1] - idx[0]) * 0.1))
    s = np.zeros_like(ok)
    s[idx[0] + trim: idx[-1] - trim + 1] = True
    return s & ok


def check_point(p: dict, m: dict) -> dict:
    """{met, value, need, moment}: met None = can't tell (not enough tracking)."""
    k, prm = p["kind"], p.get("params", {})
    sig = _signing(m)
    if sig.sum() < 3:
        return {"met": None, "value": None, "need": None, "moment": None}
    sub = np.where(sig)[0]
    win = np.zeros(m["n"], bool)
    win[sub[_window(len(sub), p.get("when", "any"))]] = True
    if k == "two_hands":
        # both hands UP in signing space: a hand resting at the side is seen but isn't signing (CLOTHES)
        share = float(np.mean(m["l_raised"][sig]))
        return {"met": share >= prm.get("min_share", 0.4), "value": round(share, 2), "need": prm.get("min_share", 0.4), "moment": int(sub[len(sub) // 2]),
                "unit": "share of the sign with both hands seen"}
    if k == "contact":
        g = np.where(win, m["gap"], np.nan)
        if np.all(np.isnan(g)):
            return {"met": False if m["l_ok"][sig].mean() < 0.2 else None, "value": None, "need": prm.get("max_gap", 0.6), "moment": None}
        i = int(np.nanargmin(g))
        return {"met": bool(g[i] <= prm.get("max_gap", 0.6)), "value": round(float(g[i]), 2), "need": prm.get("max_gap", 0.6), "moment": i,
                "unit": "hand widths apart at the closest"}
    if k == "cross":
        x = m["xorder"][sig]
        x = x[np.isfinite(x)]
        if len(x) < 3:
            return {"met": None, "value": None, "need": None, "moment": None}
        # the hands' left-right order flips (or they sit on top of each other) at some moment
        start = np.median(x[: max(2, len(x) // 4)])
        flipped = (np.sign(x) != np.sign(start)) & (np.abs(x) > 0.02) | (np.abs(x) < prm.get("overlap", 0.08))
        i = _first_true(flipped)
        return {"met": i is not None, "value": round(float(np.min(np.abs(x))), 2), "need": prm.get("overlap", 0.08),
                "moment": int(np.where(sig)[0][np.where(np.isfinite(m["xorder"][sig]))[0][i]]) if i is not None else None}
    if k == "near":
        place = m["face"][prm["place"]]
        # the hand's CLOSEST point (fingertips/thumb touch the face in WHO, EAT, MOTHER, not the palm centre)
        d = np.nanmin(np.linalg.norm(m["r"][:, :, :2] - place[:, None, :], axis=2), axis=1) / m["sw"]
        d = np.where(win, d, np.nan)
        if np.all(np.isnan(d)):
            return {"met": None, "value": None, "need": prm.get("max_dist", 0.35), "moment": None}
        i = int(np.nanargmin(d))
        # which way the hand should move (body terms; image y grows downward)
        h = m["r"][i, :, :2]
        j = int(np.nanargmin(np.linalg.norm(h - place[i], axis=1)))
        dx, dy = (place[i] - h[j]) / m["sw"]
        nose_x = m["face"]["nose"][i, 0]
        toward = []
        if abs(dy) > 0.06:
            toward.append("up" if dy < 0 else "down")
        if abs(dx) > 0.06:
            toward.append("toward the middle" if abs(place[i, 0] - nose_x) < abs(h[j, 0] - nose_x) else "out to the side")
        return {"met": bool(d[i] <= prm.get("max_dist", 0.35)), "value": round(float(d[i]), 2), "need": prm.get("max_dist", 0.35), "moment": i,
                "toward": toward, "unit": "shoulder widths"}
    if k == "handshape":
        other = prm.get("hand") == "other"
        ext, h = (m["ext_l"], m["l"]) if other else (m["ext"], m["r"])
        ok = _shape(m, ext, prm["shape"], h) & win
        share = float(np.mean(ok[win])) if win.any() else 0.0
        return {"met": share >= prm.get("min_share", 0.5), "value": round(share, 2), "need": prm.get("min_share", 0.5), "moment": _first_true(ok)}
    if k == "repeat":
        c = m["centre_r"][sig]
        c = c[np.all(np.isfinite(c), axis=1)]
        if len(c) < 4:
            return {"met": None, "value": None, "need": 2, "moment": None}
        x = (c - c.mean(0)) @ np.linalg.svd(c - c.mean(0), full_matrices=False)[2][0] / m["sw"]
        # a stroke must be a real share of the hand's own range (small taps count; tracker jitter doesn't)
        amp = max(prm.get("min_amp", 0.02), prm.get("rel_amp", 0.3) * float(np.ptp(x)))
        turns, last, direction = 0, x[0], 0
        for v in x[1:]:
            if abs(v - last) < amp:
                continue
            s = 1 if v > last else -1
            if direction and s != direction:
                turns += 1
            direction, last = s, v
        strokes = turns // 2 + 1
        return {"met": strokes >= 2, "value": strokes, "need": 2, "moment": int(sub[len(sub) // 2])}
    if k == "moves":
        c = m["centre_r"][sig]
        ok = np.all(np.isfinite(c), axis=1)
        if ok.sum() < 3:
            return {"met": None, "value": None, "need": None, "moment": None}
        c = c[ok]
        d = (c[-max(1, len(c) // 4):].mean(0) - c[: max(1, len(c) // 4)].mean(0)) / m["sw"]
        v = {"down": d[1], "up": -d[1], "across": abs(d[0])}[prm["dir"]]
        return {"met": bool(v >= prm.get("min", 0.15)), "value": round(float(v), 2), "need": prm.get("min", 0.15), "moment": int(sub[-1])}
    if k == "both_move":
        # symmetrical signs: both hands travel (one hand left hanging still is the mistake)
        def travel(c):
            c = c[sig]; c = c[np.all(np.isfinite(c), axis=1)]
            return float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)) / m["sw"]) if len(c) >= 3 else 0.0
        tr, tl = travel(m["centre_r"]), travel(np.where(m["l_raised"][:, None], m["centre_l"], np.nan))
        hi = max(tr, tl)
        if hi < 0.15:
            return {"met": None, "value": None, "need": prm.get("min_ratio", 0.4), "moment": None}
        ratio = min(tr, tl) / hi
        return {"met": bool(ratio >= prm.get("min_ratio", 0.4)), "value": round(ratio, 2), "need": prm.get("min_ratio", 0.4),
                "moment": int(sub[len(sub) // 2]), "unit": "how far the quieter hand moved, as a share of the other"}
    if k == "brows":
        key = "brow_down" if prm["dir"] == "down" else "brow_up"
        s = m.get(key)
        if s is None or np.all(np.isnan(s)):
            return {"met": None, "value": None, "need": prm.get("min", 0.25), "moment": None}
        s = np.where(win[: len(s)], s, np.nan)
        i = int(np.nanargmax(s))
        return {"met": bool(s[i] >= prm.get("min", 0.25)), "value": round(float(s[i]), 2), "need": prm.get("min", 0.25), "moment": i}
    raise ValueError(k)


# ---------------------------------------------------------------- spec
UNTESTABLE = {"brows", "cross"}


def detail(p: dict, r: dict) -> str | None:
    """What was measured, in plain words (for the AI coach and the show-and-tell caption)."""
    v, need = r.get("value"), r.get("need")
    if v is None:
        return None
    k = p["kind"]
    if k == "near":
        place = {"lips": "lips", "mouth": "mouth", "chin": "chin", "forehead": "forehead", "nose": "face", "eyes": "eyes", "chest": "chest"}.get(p["params"].get("place"), "target")
        s = f"closest point of the hand {v:.2f} shoulder widths from the {place} (needs within {need:.2f})"
        return s + (f"; move it {' and '.join(r['toward'])}" if r.get("toward") and not r.get("met") else "")
    if k == "contact":
        return f"hands came within {v:.2f} hand widths of each other (needs touching, within {need:.2f})"
    if k == "two_hands":
        return f"both hands up in signing space for {round(100 * v)}% of the sign (needs {round(100 * need)}%)"
    if k == "both_move":
        return f"the quieter hand moved {round(100 * v)}% as far as the other (needs {round(100 * need)}%)"
    if k == "handshape":
        return f"the {p['params'].get('shape', '').replace('_', ' ')} handshape held in {round(100 * v)}% of the sign"
    if k == "brows":
        return f"brow {'furrow' if p['params'].get('dir') == 'down' else 'raise'} {v:.2f} (needs {need:.2f})"
    return None
_SPEC: dict | None = None


def spec() -> dict:
    global _SPEC
    if _SPEC is None:
        try:
            _SPEC = json.loads(SPEC_PATH.read_text())
        except (OSError, ValueError):
            _SPEC = {}
    return _SPEC


def check(sign: str, seq, aspect: float = 4 / 3, face: list | None = None, only_reliable: bool = False) -> list[dict]:
    pts = spec().get(sign, {}).get("points", [])
    if not pts:
        return []
    m = measure(seq, aspect, face)
    out = []
    for p in pts:
        if only_reliable and not p.get("reliable"):
            continue
        r = check_point(p, m)
        out.append({"id": p["id"], "kind": p["kind"], **r, "say": p.get("say"), "show": p.get("show"), "params": p.get("params", {}),
                    "detail": detail(p, r),
                    "part": p.get("part"), "reliable": bool(p.get("reliable")), "example_s": p.get("example_s"),
                    # unproven points are only listed (as "worth a look") when they define the sign and the
                    # benchmark can't test them (WHO's brows: no face data there; DARK's crossing)
                    "listed": bool(p.get("reliable")) or p["kind"] in UNTESTABLE})
    return out
