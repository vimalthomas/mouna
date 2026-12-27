"""The evaluation study's fixed materials: two matched sign sets, each a short story,
and which set a participant learns with the Dictionary ("today's way") and which
with Mouna -- decided by the participant's number so every session is the same.

data/references/study_sets.json (v2, 2026-12-27: signs where the app's feedback is strongest -- judged
reliably on held-out signers, a proven key detail for show-and-tell, clean 3D tracking; matched on
two-handedness, ASL-LEX frequency and iconicity):
  A "Black Chair at Home":   CHAIR BLACK GO EAT WHO        ("The chair is black. Who goes to eat?")
  B "The Dark Orange Book":  BOOK ORANGE DARK LATER COOK   ("The orange book is dark. Cook later.")
  odd  P1, P3, ...: Dictionary A, Mouna B
  even P2, P4, ...: Dictionary B, Mouna A
"""
import json
import re
from functools import lru_cache
from pathlib import Path

STUDY_PATH = Path(__file__).resolve().parents[3] / "data/references/study_sets.json"


@lru_cache(maxsize=1)
def materials() -> dict | None:
    try:
        return json.loads(STUDY_PATH.read_text())
    except (OSError, ValueError):
        return None


def assignment(label: str | None) -> dict | None:
    """{"dictionary": {set, title, signs}, "mouna": {set, title, signs, sentences, structure, story_key}} for P<n>."""
    m = materials()
    num = re.search(r"(\d+)$", label or "")
    if not m or not num:
        return None
    rule = m["assignment"]["odd" if int(num.group(1)) % 2 else "even"]
    out = {}
    for block in ("dictionary", "mouna"):
        key = rule[block]
        s = m["sets"][key]
        out[block] = {"set": key, "title": s["title"], "signs": s["signs"]}
        if block == "mouna":
            out[block].update({"sentences": s["sentences"], "structure": s["structure"], "story_key": s["story_key"]})
    out["tries_per_sign"] = m.get("tries_per_sign", 3)
    return out
