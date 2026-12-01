#!/usr/bin/env python3
"""Audit the 3D skin data of two-handed signs for coordination problems the user sees:
a second hand that drops out, or hands that should meet but don't (BOOK touch, ORANGE
squeeze). Reads data/references/skin/<sign>.json.gz (what the app renders).
For each two-handed sign:
  both%   - frames where BOTH hands are present (low = a hand drops out)
  gap     - closest the two hands get over the clip, in hand-lengths (0 = touching)
Run: ./venv/bin/python scripts/audit_two_hand_skins.py
"""
import gzip, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SKIN = ROOT / "data/references/skin"
EX = json.loads((ROOT / "data/references/example_videos.json").read_text())


def hands_of(frame):
    return [np.asarray(h, float) for h in frame.get("h", []) if h]


def main():
    two = {w: v for w, v in EX.items() if v.get("n_hands") == 2}
    print(f"{len(two)} two-handed signs\n")
    rows = []
    for w in sorted(two):
        f = SKIN / f"{w}.json.gz"
        if not f.exists():
            rows.append((w, None, None, None, "no skin")); continue
        d = json.loads(gzip.decompress(f.read_bytes()))
        frames = d["frames"]; n = len(frames)
        both = 0; mingap = 1e9; handlen = []
        for fr in frames:
            hs = hands_of(fr)
            for h in hs:
                handlen.append(np.linalg.norm(h[12] - h[0]))   # wrist->middle tip
            if len(hs) == 2:
                both += 1
                # closest point between the two hands' landmark clouds
                dd = np.linalg.norm(hs[0][:, None, :] - hs[1][None, :, :], axis=2).min()
                mingap = min(mingap, dd)
        hl = np.median(handlen) if handlen else 1
        gap = (mingap / hl) if (both and hl) else None
        rows.append((w, round(both / n, 2), round(gap, 2) if gap is not None else None, n,
                     EX[w].get("both_hands_share")))
    print(f"{'sign':12s} {'both%':>6s} {'gap(hand-len)':>13s} {'frames':>6s} {'ex_both':>7s}  note")
    for w, both, gap, n, exb in rows:
        note = ""
        if both is None: note = "NO SKIN"
        elif both < 0.5: note = "<< second hand mostly missing"
        elif gap is not None and gap > 1.2: note = "hands never come close"
        print(f"{w:12s} {str(both):>6s} {str(gap):>13s} {str(n):>6s} {str(exb):>7s}  {note}")
    print("\nWorst (second hand missing or hands never meet):")
    bad = [r for r in rows if r[1] is None or r[1] < 0.5 or (r[2] is not None and r[2] > 1.2)]
    for w, both, gap, n, exb in bad:
        print(f"  {w}: both%={both} gap={gap}")


if __name__ == "__main__":
    main()
