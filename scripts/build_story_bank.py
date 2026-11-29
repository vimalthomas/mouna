#!/usr/bin/env python3
"""Write the shared bank of ready-made Practice stories (data/references/story_bank.json).

A bank story can be served to any learner who has learned ALL its signs, at no
AI cost and with no wait (services/story_bank.py). So stories are written from
small pools of signs, weighted toward the signs learners meet first (frequent
and "essential" signs, data/references/sign_catalog.json), each checked in code
like a live story (services/story_service.check). Duplicates are dropped.
Re-run to add more; existing stories are kept.

Run from repo root:  ./venv/bin/python scripts/build_story_bank.py [n_new] [parallel]
"""
import asyncio
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app/backend"), str(ROOT / "src")]
os.chdir(ROOT / "app/backend")
from services import story_service  # noqa: E402
from services import example_videos  # noqa: E402
from mouna.skin import sentence  # noqa: E402

OUT = ROOT / "data/references/story_bank.json"
N_NEW = int(sys.argv[1]) if len(sys.argv) > 1 else 200
PARALLEL = int(sys.argv[2]) if len(sys.argv) > 2 else 4
POOL_SIZES = [5, 5, 6, 6, 7, 8, 10, 12]       # mostly small: a story fits only learners who know all its signs
SHORT_SHARE = 0.4                               # one sentence of 2-3 signs: fits far more early learners


def key_of(story: dict) -> str:
    return hashlib.sha1(" / ".join(" ".join(s["gloss"]) for s in story["sentences"]).encode()).hexdigest()[:16]


def signs_of(story: dict) -> list[str]:
    return [g.lower() for s in story["sentences"] for g in s["gloss"]]


def weights(words: list[str]) -> dict[str, float]:
    cat = json.loads((ROOT / "data/references/sign_catalog.json").read_text())
    out = {}
    for w in words:
        c = cat.get(w, {})
        out[w] = (max(float(c.get("frequency") or 3.0), 1.0) ** 1.5) * (2.0 if c.get("essential") else 1.0)
    return out


def sample_pool(words: list[str], wt: dict[str, float], k: int) -> list[str]:
    pool, left = [], list(words)
    for _ in range(min(k, len(left))):
        tot = sum(wt[w] for w in left)
        r, acc = random.uniform(0, tot), 0.0
        for w in left:
            acc += wt[w]
            if acc >= r:
                pool.append(w)
                left.remove(w)
                break
    return pool


def coverage(stories: list[dict], words: list[str], wt: dict[str, float]) -> str:
    """How many bank stories fit typical learners: the first N signs in order of frequency,
    and random learners who know N signs (weighted like the pools)."""
    by_freq = sorted(words, key=lambda w: -wt[w])
    lines = []
    for n in (5, 8, 12, 20):
        first = set(by_freq[:n])
        fit_first = sum(set(signs_of(s)) <= first for s in stories)
        rnd = [sum(set(signs_of(s)) <= set(sample_pool(words, wt, n)) for s in stories) for _ in range(200)]
        rnd.sort()
        lines.append(f"  knows {n:2d} signs: most common {n} -> {fit_first} stories; random learners -> median {rnd[100]}, "
                     f"{sum(r >= 2 for r in rnd) / 2:.0f}% have 2+")
    return "\n".join(lines)


async def main() -> None:
    if not story_service.enabled():
        sys.exit("needs GEMINI_API_KEY in app/backend/.env")
    words = sorted(w for w in sentence.available() if example_videos.practice_ready(w))
    wt = weights(words)
    bank = json.loads(OUT.read_text()) if OUT.exists() else {"stories": []}
    have = {s["key"] for s in bank["stories"]}
    print(f"{len(words)} practice signs; bank has {len(have)} stories; writing {N_NEW} more ({PARALLEL} at a time)", flush=True)
    sem = asyncio.Semaphore(PARALLEL)
    t0, made, dup, failed = time.time(), 0, 0, 0

    async def one(i: int):
        nonlocal made, dup, failed
        async with sem:
            short = random.random() < SHORT_SHARE
            pool = sample_pool(words, wt, random.choice(POOL_SIZES))
            try:
                st = await story_service.write_story(pool, short=short)
            except RuntimeError:
                failed += 1
                return
            k = key_of(st)
            if k in have:
                dup += 1
                return
            have.add(k)
            bank["stories"].append({"key": k, "title": st["title"], "sentences": st["sentences"], "structure": st["structure"],
                                    "signs": sorted(set(signs_of(st))), "pool": pool, "model": st["model"]})
            made += 1
            if made % 10 == 0:
                OUT.write_text(json.dumps({**bank, "made": time.strftime("%Y-%m-%d")}, indent=1))
                print(f"  {made} new ({dup} duplicates, {failed} failed)  {time.time() - t0:.0f}s", flush=True)
    await asyncio.gather(*(one(i) for i in range(N_NEW)))
    bank["made"] = time.strftime("%Y-%m-%d")
    OUT.write_text(json.dumps(bank, indent=1))
    print(f"done: {made} new, {dup} duplicates, {failed} failed -> {len(bank['stories'])} stories in {OUT.relative_to(ROOT)}")
    print(coverage(bank["stories"], words, wt))


if __name__ == "__main__":
    asyncio.run(main())
