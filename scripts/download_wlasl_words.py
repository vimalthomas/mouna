#!/usr/bin/env python3
"""Download WLASL clips for chosen glosses (e.g. the fingerspelled letters), for review.

Unlike download_wlasl.py (top-100 glosses, rewrites its manifest), this fetches
only the glosses asked for and keeps a separate manifest. Several WLASL
instances are short windows inside one long source video (an alphabet video
has every letter), so each source URL is downloaded once and each instance is
cut out at its declared frames (frame_start / frame_end at the instance's fps).

Writes data/raw/wlasl/videos/<video_id>.mp4 and data/raw/wlasl/manifest_words.json.
Run from repo root:  ./venv/bin/python scripts/download_wlasl_words.py a,b,c,...
"""
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WLASL_JSON = ROOT / "app/wlasl/WLASL_v0.3.json"
OUT = ROOT / "data/raw/wlasl/videos"
MANIFEST = ROOT / "data/raw/wlasl/manifest_words.json"


def fetch(url: str, dest: Path) -> str | None:
    """Download a source video; returns None on success, else the reason."""
    if "youtube.com" in url or "youtu.be" in url:
        r = subprocess.run(["yt-dlp", "--js-runtimes", "node", "-f", "mp4/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                            "--merge-output-format", "mp4", "-o", str(dest), "--quiet", "--no-warnings", url],
                           capture_output=True, text=True, timeout=180)
        if r.returncode == 0 and dest.exists() and dest.stat().st_size > 1000:
            return None
        return ((r.stderr or r.stdout).strip().splitlines() or ["yt-dlp failed"])[-1][:120]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        if len(data) < 1000:
            return "empty response"
        dest.write_bytes(data)
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:80]}"


def cut(src: Path, dest: Path, start_f: int, end_f: int, fps: float) -> bool:
    """The instance's frames only (WLASL frames are 1-based; end -1 = to the end)."""
    args = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0, start_f - 1) / fps:.3f}", "-i", str(src)]
    if end_f and end_f > 0:
        args += ["-t", f"{max(1, end_f - start_f + 1) / fps:.3f}"]
    args += ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(dest)]
    return subprocess.run(args, capture_output=True).returncode == 0 and dest.exists() and dest.stat().st_size > 1000


def main() -> None:
    words = [w.strip().lower() for w in sys.argv[1].split(",")] if len(sys.argv) > 1 else []
    if not words:
        sys.exit("usage: download_wlasl_words.py a,b,c")
    OUT.mkdir(parents=True, exist_ok=True)
    wlasl = {e["gloss"]: e["instances"] for e in json.load(open(WLASL_JSON))}
    manifest = json.load(open(MANIFEST)) if MANIFEST.exists() else []
    have = {m["video_id"] for m in manifest}
    sources: dict[str, Path | str] = {}     # url -> downloaded file, or the failure reason
    tmp = Path(tempfile.mkdtemp(prefix="wlasl_src_"))
    for w in words:
        insts = wlasl.get(w, [])
        ok = 0
        for inst in insts:
            vid, url = str(inst["video_id"]), inst.get("url", "")
            dest = OUT / f"{vid}.mp4"
            if vid in have and dest.exists():
                ok += 1
                continue
            if not url:
                continue
            if url not in sources:
                src = tmp / f"src_{len(sources)}.mp4"
                reason = fetch(url, src)
                sources[url] = src if reason is None else reason
                time.sleep(0.3)
            src = sources[url]
            if isinstance(src, str):
                print(f"  {w} {vid}: source unavailable ({src})", flush=True)
                continue
            whole = inst.get("frame_start", 1) in (0, 1) and inst.get("frame_end", -1) in (-1, 0)
            if whole:
                dest.write_bytes(src.read_bytes())
            elif not cut(src, dest, int(inst["frame_start"]), int(inst["frame_end"]), float(inst.get("fps") or 25)):
                print(f"  {w} {vid}: couldn't cut the clip", flush=True)
                continue
            manifest.append({"video_id": vid, "gloss": w, "path": str(dest.relative_to(ROOT)), "signer_id": inst.get("signer_id"),
                             "source_url": url, "frame_start": inst.get("frame_start"), "frame_end": inst.get("frame_end")})
            have.add(vid)
            ok += 1
        print(f"{w}: {ok} of {len(insts)} clips", flush=True)
        MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"done: {len(manifest)} clips in {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
