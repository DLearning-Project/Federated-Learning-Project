"""Copy the 45 curated test-split windows into the repository, so the deployed app has real audio.

  .venv/Scripts/python.exe bundle_web_clips.py                 # full dataset at data/qiandaoear22_full
  .venv/Scripts/python.exe bundle_web_clips.py --full <folder> # or elsewhere

Reads backend/app/data/acoustics_clips.json (curate_web_clips.py) and, for each clip, writes the
exact 3 s window the models scored to backend/app/data/acoustics_clips/<id>.wav: same sample rate,
sample width and channels, samples copied byte for byte (ship clips are already 3 s; background
windows are cut from the 5-minute file at the listed offset). Also writes manifest.json there with
the source file, offset and SHA-256 of every copy. Standard library only.

QiandaoEar22 is licensed CC BY 4.0; the attribution and the change made (cut to 3 s windows) are in
backend/app/data/acoustics_clips/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CURATED = REPO / "backend" / "app" / "data" / "acoustics_clips.json"
OUT = REPO / "backend" / "app" / "data" / "acoustics_clips"
WINDOW_S = 3.0  # matches the backend's read window (dsp.MAX_READ_SECONDS) and the training windows


def copy_window(src: Path, offset_s: float, dst: Path) -> dict:
    with wave.open(str(src), "rb") as wf:
        rate, channels, width, total = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        window = int(round(WINDOW_S * rate))
        # Same start rule as the backend's dsp.read_wav: shift earlier if the file is too short.
        start = min(max(int(round(offset_s * rate)), 0), max(total - window, 0))
        count = min(window, total - start)
        wf.setpos(start)
        frames = wf.readframes(count)
    with wave.open(str(dst), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(frames)
    return {"sample_rate_hz": rate, "channels": channels, "sample_width_bytes": width,
            "start_frame": start, "frames": count,
            "samples_sha256": hashlib.sha256(frames).hexdigest(),
            "file_sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", type=Path, default=HERE / "data" / "qiandaoear22_full")
    args = ap.parse_args()
    data = json.loads(CURATED.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for c in data["clips"]:
        src = args.full / c["file"]
        if not src.is_file():
            raise SystemExit(f"missing source audio for {c['id']}: {src}")
        info = copy_window(src, float(c["offset_s"]), OUT / f"{c['id']}.wav")
        entries.append({"id": c["id"], "source_file": c["file"], "offset_s": c["offset_s"], **info})
    manifest = {"source": "QiandaoEar22 (Du & Hong, 2024), CC BY 4.0",
                "change": "each file is one 3 s window cut from the original recording; samples unchanged",
                "curated_list": "backend/app/data/acoustics_clips.json",
                "made_by": "training/acoustics/bundle_web_clips.py",
                "clips": entries}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in OUT.glob("*.wav"))
    print(f"wrote {len(entries)} clips to {OUT} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
