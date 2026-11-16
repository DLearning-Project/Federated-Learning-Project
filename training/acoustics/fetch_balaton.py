"""Download the Lake Balaton AS-1 dataset (Aradi et al. 2026) into data/balaton/.

  .venv/Scripts/python.exe fetch_balaton.py            # all files, skips ones already verified
  .venv/Scripts/python.exe fetch_balaton.py --list     # show the file list only

Source: ARP - Hungarian Research Data Repository, hdl:21.15109/ARP/ZJQKND
(https://hdl.handle.net/21.15109/ARP/ZJQKND). License CC BY-NC 4.0: credit the
authors, non-commercial use only. Paper: Data in Brief 67 (2026) 113044,
doi:10.1016/j.dib.2026.113044.

Used as an external TEST set only (same AS-1 hydrophone as KRAKEN); never
trained on. Audio stays out of Git (data/ is ignored). Every file is checked
against the MD5 the repository lists; a mismatch is deleted and reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE / "data" / "balaton"
BASE = "https://repo.researchdata.hu"
PID = "hdl:21.15109/ARP/ZJQKND"
API = f"{BASE}/api/datasets/:persistentId/?persistentId={PID}"
CHUNK = 1 << 20


def parse_api(raw: bytes) -> dict:
    try:
        d = json.loads(raw)
    except ValueError:
        raise RuntimeError(f"repository reply is not JSON (maintenance page?): {raw[:120]!r}") from None
    if d.get("status") != "OK":
        raise RuntimeError(f"repository reply status {d.get('status')!r}")
    return d


def file_list(api: dict) -> list[dict]:
    return [{"id": f["dataFile"]["id"], "filename": f["dataFile"]["filename"],
             "filesize": f["dataFile"]["filesize"], "md5": f["dataFile"]["md5"]}
            for f in api["data"]["latestVersion"]["files"]]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while b := fh.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def still_needed(files: list[dict], dest: Path) -> list[dict]:
    return [f for f in files if not ((dest / f["filename"]).exists() and md5_file(dest / f["filename"]) == f["md5"])]


def download(f: dict, dest: Path) -> None:
    part = dest / (f["filename"] + ".part")
    url = f"{BASE}/api/access/datafile/{f['id']}"
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as out:
        done = 0
        while b := r.read(CHUNK):
            out.write(b)
            done += len(b)
            print(f"\r  {f['filename']}: {done / 1e6:,.0f} / {f['filesize'] / 1e6:,.0f} MB", end="", flush=True)
    print()
    got = md5_file(part)
    if got != f["md5"]:
        part.unlink()
        raise RuntimeError(f"{f['filename']}: MD5 {got} does not match the repository's {f['md5']}")
    part.replace(dest / f["filename"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    with urllib.request.urlopen(API, timeout=60) as r:
        api = parse_api(r.read())
    files = file_list(api)
    v = api["data"]["latestVersion"]
    print(f"version {v.get('versionNumber')}, license {v.get('license', {}).get('name')}, {len(files)} files, "
          f"{sum(f['filesize'] for f in files) / 1e9:.1f} GB")
    if args.list:
        for f in files:
            print(f"  {f['id']}  {f['filename']}  {f['filesize'] / 1e6:,.0f} MB  {f['md5']}")
        return 0
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "dataset_api.json").write_text(json.dumps(api, indent=2), encoding="utf-8")
    todo = still_needed(files, DEST)
    print(f"{len(files) - len(todo)} already verified, {len(todo)} to download")
    failed = []
    for f in todo:
        try:
            download(f, DEST)
        except Exception as e:  # keep going; report at the end
            print(f"  FAILED {f['filename']}: {e}")
            failed.append(f["filename"])
    print("all files verified" if not failed else f"failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
