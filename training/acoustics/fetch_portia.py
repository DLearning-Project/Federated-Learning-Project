"""Download the PORTIA port acoustic dataset (Zenodo v2) into data/portia/.

  .venv/Scripts/python.exe fetch_portia.py              # label tables only (about 2.4 MB)
  .venv/Scripts/python.exe fetch_portia.py --audio      # also the split audio archive (7 parts, 74.7 GB)
  .venv/Scripts/python.exe fetch_portia.py --list       # show the file list only
  .venv/Scripts/python.exe fetch_portia.py --audio --jobs 7 [--only PORTIA_audio.z02 ...]

Zenodo serves each connection at about 0.4 MB/s (measured 2026-11-16), so
--jobs downloads several files at once.

Source: Zenodo record 21409381, doi:10.5281/zenodo.21409381 ("PORTIA Dataset",
Port of Valencia, collected 2025-05), supplement to the Scientific Data paper
doi:10.1038/s41597-026-08384-9. License CC BY 4.0: credit the authors.

Used for stage 2 (large craft) only. Labels are AIS-derived: craft without AIS
may be heard but are not labelled. Audio stays out of Git (data/ is ignored).
Downloads resume from a .part file; every file is checked against Zenodo's MD5
and a mismatch is deleted and reported. The audio parts may be deleted after
the selected windows are extracted; the run records keep the DOI, hashes and
window IDs, so the selection can be rebuilt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE / "data" / "portia"
RECORD = "21409381"
API = f"https://zenodo.org/api/records/{RECORD}"
CHUNK = 1 << 20


def file_list(api: dict) -> list[dict]:
    out = []
    for f in api["files"]:
        algo, digest = f["checksum"].split(":", 1)
        if algo != "md5":
            raise RuntimeError(f"{f['key']}: unexpected checksum type {algo}")
        out.append({"filename": f["key"], "filesize": f["size"], "md5": digest, "url": f["links"]["self"]})
    return sorted(out, key=lambda f: f["filename"])


def is_audio(f: dict) -> bool:
    return f["filename"].startswith("PORTIA_audio.")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while b := fh.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def still_needed(files: list[dict], dest: Path) -> list[dict]:
    return [f for f in files if not ((dest / f["filename"]).exists() and md5_file(dest / f["filename"]) == f["md5"])]


def download(f: dict, dest: Path) -> None:
    """Resume from <name>.part with an HTTP Range request when the server honours it."""
    part = dest / (f["filename"] + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(f["url"], headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        if have and r.status != 206:  # server sent the whole file: start over
            have = 0
        with open(part, "ab" if have else "wb") as out:
            done, step = have, 512 * CHUNK
            while b := r.read(CHUNK):
                out.write(b)
                done += len(b)
                if done // step != (done - len(b)) // step:
                    print(f"  {f['filename']}: {done / 1e9:,.2f} / {f['filesize'] / 1e9:,.2f} GB", flush=True)
    got = md5_file(part)
    if got != f["md5"]:
        part.unlink()
        raise RuntimeError(f"{f['filename']}: MD5 {got} does not match Zenodo's {f['md5']}")
    part.replace(dest / f["filename"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--audio", action="store_true", help="also download the 7-part audio archive")
    ap.add_argument("--jobs", type=int, default=1, help="files downloaded at once")
    ap.add_argument("--only", nargs="+", default=None, help="only these file names")
    args = ap.parse_args()
    with urllib.request.urlopen(API, timeout=60) as r:
        api = json.loads(r.read())
    files = file_list(api)
    lic = api["metadata"].get("license", {}).get("id")
    print(f"record {RECORD}, doi {api.get('doi')}, license {lic}, {len(files)} files, "
          f"{sum(f['filesize'] for f in files) / 1e9:.1f} GB")
    if args.list:
        for f in files:
            print(f"  {f['filename']}  {f['filesize'] / 1e6:,.1f} MB  md5 {f['md5']}")
        return 0
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "zenodo_record.json").write_text(json.dumps(api, indent=2), encoding="utf-8")
    wanted = [f for f in files if (args.audio or not is_audio(f)) and (not args.only or f["filename"] in args.only)]
    todo = still_needed(wanted, DEST)
    print(f"{len(wanted) - len(todo)} already verified, {len(todo)} to download")
    failed = []

    def one(f):
        try:
            download(f, DEST)
            print(f"  verified {f['filename']}", flush=True)
        except Exception as e:  # keep going; report at the end
            print(f"  FAILED {f['filename']}: {e}", flush=True)
            failed.append(f["filename"])

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        list(pool.map(one, todo))
    print("all files verified" if not failed else f"failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
