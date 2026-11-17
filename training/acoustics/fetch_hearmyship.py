"""Download the HearMyShip small-vessel recordings (Šibenik channel, Croatia) into data/hearmyship/.

  .venv/Scripts/python.exe fetch_hearmyship.py            # metadata + every vessel's 20 s CPA WAV
  .venv/Scripts/python.exe fetch_hearmyship.py --limit 5  # trial

Source: https://hearmyship.fer.hr (University of Zagreb FER / University of Haifa); paper: Shipton et al.,
"A Database of Underwater Radiated Noise from Small Vessels in the Coastal Area", Scientific Data
(2025), doi:10.1038/s41597-025-04584-x. One vessel per recording, 20 s around the closest point of
approach, 48 kHz mono 24-bit, with measured length (m), speed and type. The license of the audio is
not stated on the site (paper CC BY-NC-ND 4.0); confirm before redistributing anything derived.

The site gives no checksums, so finished files are kept (an interrupted run resumes) and the SHA-256
of every file is written to data/hearmyship/sha256.json. Audio stays out of Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE / "data" / "hearmyship"
BASE = "https://hearmyship.fer.hr"
META_URL = f"{BASE}/api/vessels-download?page=all"


def sound_url(sound: str) -> str:
    """The site stores Windows-style paths: '\\Yachts\\...wav' in the page API and
    '\\data\\sounds-and-images\\Yachts\\...wav' in the full download; both map to the same URL."""
    parts = [p for p in sound.replace("\\", "/").split("/") if p]
    if parts[:2] == ["data", "sounds-and-images"]:
        parts = parts[2:]
    # the server does not decode %28 / %29, so parentheses ("Sail Boat (with motor)") stay as they are;
    # some names are stored already encoded ("Tourboat_%231_..."), so "%" is not encoded again
    return f"{BASE}/data/sounds-and-images/" + "/".join(urllib.parse.quote(p, safe="()%") for p in parts)


def local_name(sound: str) -> str:
    return sound.replace("\\", "/").rstrip("/").split("/")[-1]


def fetch(url: str, path: Path, retries: int = 5) -> None:
    for attempt in range(retries):
        try:
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as out:
                while b := r.read(1 << 20):
                    out.write(b)
            tmp.replace(path)
            return
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    meta_path = DEST / "vessels.json"
    if not meta_path.exists():
        fetch(META_URL, meta_path)
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    vessels = raw["vessels"] if isinstance(raw, dict) else raw
    if args.limit:
        vessels = vessels[:args.limit]
    names = [local_name(v["sound"]) for v in vessels]
    if len(set(names)) != len(names):
        raise RuntimeError("two vessels share a sound file name")
    audio = DEST / "audio"
    audio.mkdir(exist_ok=True)
    todo = [(v, n) for v, n in zip(vessels, names) if not (audio / n).exists()]
    print(f"{len(vessels)} vessels, {len(vessels) - len(todo)} already here, {len(todo)} to download", flush=True)
    failed, done = [], [0]

    def one(item):
        v, n = item
        try:
            fetch(sound_url(v["sound"]), audio / n)
            done[0] += 1
            if done[0] % 50 == 0:
                print(f"  {done[0]} / {len(todo)}", flush=True)
        except Exception as e:  # keep going; report at the end
            failed.append(n)
            print(f"  FAILED {n}: {e}", flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(one, todo))
    sums = {n: hashlib.sha256((audio / n).read_bytes()).hexdigest() for n in names if (audio / n).exists()}
    (DEST / "sha256.json").write_text(json.dumps({"vessels_json_sha256": hashlib.sha256(meta_path.read_bytes())
                                                  .hexdigest(), "files": sums}, indent=1), encoding="utf-8")
    print("all files here" if not failed else f"failed: {len(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
