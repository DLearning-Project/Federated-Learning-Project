"""PORTIA large-craft windows for stage 2 (decided 2026-11-16, see TRAINING.md).

  .venv/Scripts/python.exe portia.py survey     # why PORTIA's own split is not used -> results/portia_survey.json
  .venv/Scripts/python.exe portia.py select     # choose windows, split by ship -> results/portia_selection.*
  .venv/Scripts/python.exe portia.py fetch-selected   # only the chosen WAVs (~3.4 GB) by HTTP byte range; resumes
  .venv/Scripts/python.exe portia.py channels   # clipping per hydrophone channel -> results/portia_channels.json
  .venv/Scripts/python.exe portia.py extract    # or: from the full downloaded archive (7-Zip)
  .venv/Scripts/python.exe portia.py cache      # channel 0 into float32 caches + craft labels per split
  .venv/Scripts/python.exe portia.py breakdown <run_dir>   # large-craft recall on PORTIA val rows of a craft_portia run
  .venv/Scripts/python.exe portia.py score-run <run_dir>   # score any two-output run on PORTIA val (e.g. run 2)

Rule: PORTIA's Single_Vessel_Classification windows (exactly one AIS-linked
vessel) of class cargo, passenger, tanker or tug, with the vessel within
1 km. Pilot, support and other are left out (pilot boats are fast launches
of unknown length; support and other are mixed groups). Each ship goes wholly
into train, val or test (PORTIA's own split shares ships and passes across
splits, see results/portia_survey.json), balanced per class by windows, after
capping each ship at 200 windows spread evenly over its time on record.
Labels: large craft = 1; small craft = -1 (masked: craft without AIS are not
labelled and may be heard). Audio: channel 0, 32 kHz, 3 s (96,000 samples),
the model's input as is.
"""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "portia"
LABELS = DATA / "labels" / "Single_Vessel_Classification"
WAV_DIR = DATA / "selected_wavs"
CACHE_DIR = HERE / "data" / "cache"
SELECTION_CSV = HERE / "results" / "portia_selection.csv"
SELECTION_JSON = HERE / "results" / "portia_selection.json"
SEVEN_ZIP = Path(r"C:\Program Files\7-Zip\7z.exe")

LARGE_CLASSES = ("cargo", "passenger", "tanker", "tug")
MAX_KM = 1.0
CAP = 200
SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 20261116
RATE, SAMPLES, CHANNEL = 32000, 96000, 0
RULE = {"source": "PORTIA Zenodo 21409381 v2, Single_Vessel_Classification (all three CSVs; PORTIA's split ignored)",
        "large_classes": list(LARGE_CLASSES), "left_out": ["pilot", "support", "other"], "max_km": MAX_KM,
        "cap_per_ship": CAP, "shares": SHARES, "seed": SEED, "split_unit": "ship (primary_mmsi)",
        "labels": "large_craft 1, small_craft -1 (masked)", "channel": CHANNEL}


def load_tables(labels_dir: Path = LABELS) -> pd.DataFrame:
    return pd.concat([pd.read_csv(Path(labels_dir) / f"{s}.csv").assign(portia_split=s)
                      for s in ("train", "val", "test")], ignore_index=True)


def select(t: pd.DataFrame) -> pd.DataFrame:
    keep = t["primary_class"].isin(LARGE_CLASSES) & (t["primary_dist"] <= MAX_KM) & t["primary_mmsi"].notna()
    return t[keep].reset_index(drop=True)


def cap_per_ship(t: pd.DataFrame, cap: int = CAP) -> pd.DataFrame:
    """At most `cap` windows per ship, evenly spaced over its windows in time order."""
    parts = []
    for _, g in t.assign(_t=pd.to_datetime(t["start_utc"])).sort_values(["_t", "window_id"]).groupby(
            "primary_mmsi", sort=True):
        if len(g) > cap:
            g = g.iloc[np.unique(np.linspace(0, len(g) - 1, cap).round().astype(int))]
        parts.append(g)
    return pd.concat(parts).drop(columns="_t").sort_values(["primary_mmsi", "start_utc", "window_id"]).reset_index(drop=True)


def split_by_ship(t: pd.DataFrame, shares: dict = SHARES, seed: int = SEED) -> pd.DataFrame:
    """Each ship in one split. Per class: with 3+ ships, one random ship each to val and test first;
    with 2, one to train and one to test; the rest go one by one (largest first) to the split
    furthest below its share of the class's windows."""
    classes = t.groupby("primary_mmsi")["primary_class"].nunique()
    if (classes > 1).any():
        raise ValueError(f"ships with more than one class: {classes[classes > 1].index.tolist()}")
    rng = np.random.default_rng(seed)
    assign = {}
    for cls, g in t.groupby("primary_class", sort=True):
        sizes = g.groupby("primary_mmsi").size().sort_index()
        ships = list(sizes.index)
        total = sizes.sum()
        got = {s: 0 for s in shares}
        order = [ships[i] for i in rng.permutation(len(ships))]
        seeded = ["val", "test"] if len(ships) >= 3 else (["train", "test"] if len(ships) == 2 else ["train"])
        for split, ship in zip(seeded, order):
            assign[ship] = split
            got[split] += sizes[ship]
        rest = sorted(order[len(seeded):], key=lambda s: (-sizes[s], s))
        for ship in rest:
            split = max(shares, key=lambda s: (shares[s] * total - got[s], s == "train"))
            assign[ship] = split
            got[split] += sizes[ship]
    return t.assign(split=t["primary_mmsi"].map(assign)).reset_index(drop=True)


def build_selection(t: pd.DataFrame) -> pd.DataFrame:
    s = split_by_ship(cap_per_ship(select(t)))  # cap first, so the split balances the windows kept
    return s[["window_id", "start_utc", "primary_class", "primary_dist", "primary_mmsi", "split",
                            "portia_split"]]


DETECTION_CSV = HERE / "results" / "portia_detection_selection.csv"


def select_detection(t: pd.DataFrame, n_per_class: int = 800, seed: int = SEED) -> pd.DataFrame:
    """Vessel vs background windows from PORTIA's Binary_Detection tables, for a cross-site stage 1 check:
    n per class, spread evenly over days; vessels within 1 km. Background = no AIS vessel nearby
    (craft without AIS can still be heard)."""
    t = t.assign(day=pd.to_datetime(t["start_utc"]).dt.strftime("%Y-%m-%d"))
    t = t[(t["label_vessel"] == 0) | ((t["label_vessel"] == 1) & (t["primary_dist"] <= MAX_KM))]
    rng = np.random.default_rng(seed)
    parts = []
    for label, g in t.groupby("label_vessel"):
        days = sorted(g["day"].unique())
        per_day = {d: g[g["day"] == d].sort_values("window_id") for d in days}
        quota, left = {d: 0 for d in days}, n_per_class
        while left > 0:  # round-robin over days that still have windows
            open_days = [d for d in days if quota[d] < len(per_day[d])]
            if not open_days:
                break
            for d in open_days[:left]:
                quota[d] += 1
            left = n_per_class - sum(quota.values())
        for d in days:
            pick = rng.choice(len(per_day[d]), quota[d], replace=False)
            parts.append(per_day[d].iloc[np.sort(pick)])
    cols = ["window_id", "start_utc", "day", "label_vessel", "primary_class", "primary_dist", "primary_mmsi"]
    out = pd.concat(parts)
    return out[[c for c in cols if c in out]].sort_values(["label_vessel", "window_id"]).reset_index(drop=True)


def craft_labels(n: int) -> np.ndarray:
    """(n, 2): small craft masked, large craft yes."""
    return np.tile(np.array([[-1, 1]], np.int64), (n, 1))


def read_window(path: Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != RATE:
        raise ValueError(f"{path}: {sr} Hz, expected {RATE}")
    if len(x) != SAMPLES:
        raise ValueError(f"{path}: {len(x)} samples, expected {SAMPLES}")
    return np.ascontiguousarray(x[:, CHANNEL])


# --- fetching only the selected members of the split archive (HTTP byte ranges) ----------------
# The audio is one zip split into PORTIA_audio.z01 ... .z06 (disks 0-5) and .zip (disk 6, which holds
# the central directory). Zenodo serves byte ranges, so each selected WAV is read from its disk at its
# local-header offset, inflated and checked against the CRC-32 in the central directory. Finished
# files are kept, so an interrupted fetch resumes where it stopped.

def find_central_directory(tail: bytes, total_size: int) -> tuple[int, int]:
    """(offset, size) of the central directory within the last part, from the part's last bytes."""
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("no end-of-central-directory record in the last bytes")
    _, _, _, _, _, cd_size, cd_off, _ = struct.unpack("<4s4H2LH", tail[i:i + 22])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        k = tail.rfind(b"PK\x06\x06")
        if k < 0:
            raise ValueError("zip64 end record not found in the last bytes")
        z = struct.unpack("<4sQ2H2L4Q", tail[k:k + 56])
        cd_size, cd_off = z[8], z[9]
    return int(cd_off), int(cd_size)


def parse_central_directory(cd: bytes) -> dict:
    """base name -> {name, method, csize, usize, disk, offset, crc}; directories skipped."""
    out, p = {}, 0
    while p < len(cd):
        (sig, _vm, _vn, _fl, method, _t, _d, crc, csize, usize, nlen, xlen, clen, disk, _ia, _ea,
         loff) = struct.unpack("<4s6H3L5H2L", cd[p:p + 46])
        if sig != b"PK\x01\x02":
            raise ValueError(f"bad central directory entry at {p}")
        name = cd[p + 46:p + 46 + nlen].decode("utf-8")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<2H", extra[q:q + 4])
            if hid == 1:  # zip64 fields, present only for the values set to their maximum, in this order
                vals, r = extra[q + 4:q + 4 + hlen], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                if loff == 0xFFFFFFFF:
                    loff = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                if disk == 0xFFFF:
                    disk = struct.unpack("<L", vals[r:r + 4])[0]
            q += 4 + hlen
        if not name.endswith("/"):
            out[Path(name).name] = {"name": name, "method": method, "csize": csize, "usize": usize,
                                    "disk": disk, "offset": loff, "crc": crc}
        p += 46 + nlen + xlen + clen
    return out


class PartReader:
    """Reads (disk, offset, length) from a split archive whose parts are fetched by fetch(part, a, b),
    a and b inclusive; a read may run on into the following parts."""

    def __init__(self, sizes: list[int], fetch):
        self.sizes, self.fetch = list(sizes), fetch
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)]).tolist()

    def read(self, disk: int, offset: int, length: int) -> bytes:
        pos, end, chunks = self.starts[disk] + offset, self.starts[disk] + offset + length, []
        part = disk
        while pos < end:
            while pos >= self.starts[part + 1]:
                part += 1
            a = pos - self.starts[part]
            b = min(end, self.starts[part + 1]) - self.starts[part] - 1
            chunks.append(self.fetch(part, a, b))
            pos = self.starts[part] + b + 1
        data = b"".join(chunks)
        if len(data) != length:
            raise IOError(f"read {len(data)} bytes, expected {length}")
        return data


def fetch_member(reader: PartReader, e: dict, out_path: Path) -> Path:
    """Read one member's local header and data, inflate, check size and CRC-32, then write it."""
    import zlib
    head = reader.read(e["disk"], e["offset"], 30)
    sig, nlen, xlen = head[:4], *struct.unpack("<2H", head[26:30])
    if sig != b"PK\x03\x04":
        raise ValueError(f"{e['name']}: no local header at disk {e['disk']} offset {e['offset']}")
    raw = reader.read(e["disk"], e["offset"] + 30 + nlen + xlen, e["csize"])
    data = zlib.decompressobj(-15).decompress(raw) if e["method"] == 8 else raw
    if e["method"] not in (0, 8):
        raise ValueError(f"{e['name']}: compression method {e['method']} not supported")
    if len(data) != e["usize"] or zlib.crc32(data) != e["crc"]:
        raise ValueError(f"{e['name']}: size or CRC-32 does not match the central directory")
    out_path = Path(out_path)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(out_path)
    return out_path


def _http_fetcher(urls: list[str], retries: int = 5):
    import time
    import urllib.request

    def fetch(part: int, a: int, b: int) -> bytes:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(urls[part], headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise IOError(f"HTTP {r.status} for a byte range")
                    data = r.read()
                if len(data) != b - a + 1:
                    raise IOError(f"got {len(data)} bytes, asked for {b - a + 1}")
                return data
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(5 * (attempt + 1))
    return fetch


def fetch_selected(selection: pd.DataFrame, out_dir: Path = WAV_DIR, jobs: int = 8) -> dict:
    """Fetch the selected WAVs only (about 3.4 GB of the 74.7 GB archive), resuming over finished files."""
    from concurrent.futures import ThreadPoolExecutor
    import fetch_portia
    record = json.loads((DATA / "zenodo_record.json").read_text(encoding="utf-8"))
    parts = [f for f in fetch_portia.file_list(record) if fetch_portia.is_audio(f)]  # z01..z06, zip
    sizes, urls = [f["filesize"] for f in parts], [f["url"] for f in parts]
    fetch = _http_fetcher(urls)
    cd_path = DATA / "central_directory.bin"
    if not cd_path.exists():
        tail = fetch(len(parts) - 1, sizes[-1] - 65536, sizes[-1] - 1)
        cd_off, cd_size = find_central_directory(tail, sizes[-1])
        cd_path.write_bytes(fetch(len(parts) - 1, cd_off, cd_off + cd_size - 1))
    entries = parse_central_directory(cd_path.read_bytes())
    missing = sorted(set(selection["window_id"]) - set(entries))
    if missing:
        raise KeyError(f"{len(missing)} selected windows not in the archive, e.g. {missing[:3]}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [w for w in selection["window_id"] if not (out_dir / w).exists()]
    reader = PartReader(sizes, fetch)
    failed, done = [], [0]

    def one(w):
        try:
            fetch_member(reader, entries[w], out_dir / w)
            done[0] += 1
            if done[0] % 100 == 0:
                print(f"  {done[0]} / {len(todo)}", flush=True)
        except Exception as ex:  # keep going; report at the end
            failed.append(w)
            print(f"  FAILED {w}: {ex}", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(one, todo))
    have = sum((out_dir / w).exists() for w in selection["window_id"])
    return {"selected": int(len(selection)), "already_had": int(len(selection) - len(todo)),
            "fetched": done[0], "failed": failed, "complete": have == len(selection),
            "bytes_compressed": int(sum(entries[w]["csize"] for w in selection["window_id"]))}


HYDROPHONE_CHANNELS = (0, 2, 3)  # channel 1 is an unused, silent input (PORTIA documentation)


def channel_stats(path: Path) -> dict:
    """Per hydrophone channel: share of samples at full scale (|x| >= 0.999) and RMS in dBFS."""
    import soundfile as sf
    x, _ = sf.read(str(path), dtype="float64", always_2d=True)
    return {c: {"clip_share": float((np.abs(x[:, c]) >= 0.999).mean()),
                "rms_dbfs": float(20 * np.log10(np.sqrt((x[:, c] ** 2).mean()) + 1e-12))}
            for c in HYDROPHONE_CHANNELS}


def channel_check(selection: pd.DataFrame, wav_dir: Path) -> dict:
    """One window per ship (the middle one in time), fetched if needed: which channel clips least."""
    one = (selection.sort_values(["primary_mmsi", "start_utc", "window_id"]).groupby("primary_mmsi")
           .apply(lambda g: g.iloc[len(g) // 2]).reset_index(drop=True))
    fetched = fetch_selected(one, wav_dir)
    rows = [{"channel": c, **v} for w in one["window_id"] for c, v in channel_stats(Path(wav_dir) / w).items()]
    d = pd.DataFrame(rows)
    per = {int(c): {"windows": int(len(g)), "median_clip_share": float(g["clip_share"].median()),
                    "p90_clip_share": float(g["clip_share"].quantile(0.9)),
                    "windows_over_1pct_clipped": int((g["clip_share"] > 0.01).sum()),
                    "median_rms_dbfs": float(g["rms_dbfs"].median())} for c, g in d.groupby("channel")}
    return {"windows": one["window_id"].tolist(), "fetch": fetched, "per_channel": per,
            "rule": "one window per selected ship (middle in time); clipped = |x| >= 0.999"}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archive_members(archive: Path) -> dict:
    """basename -> path inside the archive, from 7-Zip's technical listing."""
    out = subprocess.run([str(SEVEN_ZIP), "l", "-slt", str(archive)], capture_output=True, text=True, check=True)
    members = {}
    for line in out.stdout.splitlines():
        if line.startswith("Path = ") and line.lower().endswith(".wav"):
            p = line[len("Path = "):]
            members[Path(p.replace("\\", "/")).name] = p
    return members


def extract(selection: pd.DataFrame, archive: Path = DATA / "PORTIA_audio.zip", out_dir: Path = WAV_DIR) -> dict:
    members = archive_members(archive)
    missing = sorted(set(selection["window_id"]) - set(members))
    if missing:
        raise KeyError(f"{len(missing)} selected windows not in the archive, e.g. {missing[:3]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    listfile = out_dir.parent / "selected_members.txt"
    listfile.write_text("\n".join(members[w] for w in selection["window_id"]) + "\n", encoding="utf-8")
    subprocess.run([str(SEVEN_ZIP), "e", str(archive), f"-o{out_dir}", f"@{listfile}", "-y"], check=True,
                   capture_output=True)
    got = sum((out_dir / w).exists() for w in selection["window_id"])
    if got != len(selection):
        raise RuntimeError(f"extracted {got} of {len(selection)} windows")
    return {"archive_members": len(members), "extracted": got}


def build_cache(selection: pd.DataFrame, split: str, wav_dir: Path = WAV_DIR, cache_dir: Path = CACHE_DIR) -> dict:
    """Channel-0 waveforms, craft labels and meta for one split (windows in selection order).
    Windows that are not 32 kHz and exactly 3 s are left out and listed in meta["left_out"]
    (PORTIA documents 96,000 samples per window; one selected window has 64,000)."""
    import soundfile as sf
    cache_dir = Path(cache_dir)
    rows = selection[selection["split"] == split].reset_index(drop=True)
    key = hashlib.sha256(json.dumps({"rule": RULE, "windows": rows["window_id"].tolist(), "left_out": "not 3 s"},
                                    sort_keys=True).encode()).hexdigest()
    stem = f"portia_{split}_{key[:8]}"
    paths = {"waves": cache_dir / f"{stem}_waves.npy", "labels": cache_dir / f"{stem}_labels.npy",
             "meta": cache_dir / f"{stem}_meta.json"}
    if not all(p.exists() for p in paths.values()):
        cache_dir.mkdir(parents=True, exist_ok=True)
        left_out = []
        for w in rows["window_id"]:
            info = sf.info(str(Path(wav_dir) / w))
            if info.samplerate != RATE or info.frames != SAMPLES:
                left_out.append({"window_id": w, "reason": f"{info.frames} samples, expected {SAMPLES}"
                                 if info.samplerate == RATE else f"{info.samplerate} Hz, expected {RATE}"})
        skip = {d["window_id"] for d in left_out}
        rows = rows[~rows["window_id"].isin(skip)].reset_index(drop=True)
        waves = np.lib.format.open_memmap(paths["waves"], mode="w+", dtype=np.float32, shape=(len(rows), SAMPLES))
        for i, w in enumerate(rows["window_id"]):
            waves[i] = read_window(Path(wav_dir) / w)
        waves.flush()
        del waves
        np.save(paths["labels"], craft_labels(len(rows)))
        meta = [{"clip_id": w, "offset_s": "0.0", "source": "portia", "class": c, "dist_km": float(d),
                 "mmsi": int(m)} for w, c, d, m in zip(rows["window_id"], rows["primary_class"],
                                                         rows["primary_dist"], rows["primary_mmsi"])]
        paths["meta"].write_text(json.dumps({"key": key, "rule": RULE, "rows": meta, "left_out": left_out},
                                            indent=1), encoding="utf-8")
    return {**paths, "key": key}


def breakdown(run_dir: Path, split: str = "val", scores_name: str | None = None, thresholds: dict | None = None,
              out_name: str | None = None) -> Path:
    """Large-craft recall on the run's PORTIA rows (selection windows of this split) at the run's
    large-craft threshold, by class, ship and distance band, with 95% Wilson intervals.
    Writes <split>_portia_breakdown.json."""
    import runs
    import stage2
    run_dir = Path(run_dir)
    rec = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    thr = (thresholds or rec["selection"]["threshold"])["large_craft"]
    scores_name = scores_name or f"{split}_scores.csv"
    sel = pd.read_csv(SELECTION_CSV)
    sel = sel[sel["split"] == split]
    df = pd.read_csv(run_dir / scores_name).merge(sel, left_on="clip_id", right_on="window_id", how="inner")
    df["correct"] = df["score_large_craft"] >= thr
    df["band"] = np.where(df["primary_dist"] < 0.5, "<0.5", "0.5-1.0")

    def acc(c) -> dict:
        n, k = int(len(c)), int(c.sum())
        lo, hi = stage2.wilson(k, n)
        return {"clips": n, "accuracy": k / n if n else None, "ci95": [lo, hi]}

    out = {"run_id": rec["run_id"], "split": split, "scores": scores_name, "large_craft_threshold": thr,
           "made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(HERE),
           "note": "PORTIA windows are all large craft = yes, so accuracy = large-craft recall; small craft is "
                   "masked. Ships are few, so ci95 (clips treated as independent) is too narrow; see by_ship.",
           "windows": int(len(df)), "ships": int(df["primary_mmsi"].nunique()),
           "large_craft_recall": acc(df["correct"]),
           "by_class": {c: acc(g["correct"]) for c, g in df.groupby("primary_class")},
           "by_ship": {str(int(m)): {**acc(g["correct"]), "class": g["primary_class"].iloc[0]}
                       for m, g in df.groupby("primary_mmsi")},
           "by_distance_km": {b: acc(g["correct"]) for b, g in df.groupby("band")}}
    return runs.save_json(run_dir / (out_name or f"{split}_portia_breakdown.json"), out)


def score_run(run_dir: Path, split: str = "val") -> Path:
    """Score a two-output run's selected checkpoint on PORTIA's windows of one split (validation for
    comparing runs; never test outside the one-time evaluation). Writes <split>_portia_scores.csv."""
    import dataset
    import evaluate
    import train
    from torch.utils.data import DataLoader
    run_dir = Path(run_dir)
    if split == "test":
        raise ValueError("test is scored only by the one-time evaluation")
    rec, net, device, _ = evaluate._load_selected(run_dir)
    cache = build_cache(pd.read_csv(SELECTION_CSV), split)
    loader = DataLoader(dataset.WaveformDataset(cache), batch_size=rec["training"]["batch_size"], shuffle=False)
    scores, labels = train.predict(net, loader, device)
    path = run_dir / f"{split}_portia_scores.csv"
    train.save_scores_csv(path, cache, scores, labels, outputs=rec["data"]["outputs"])
    return path


def survey(tables: dict) -> dict:
    """Why PORTIA's own split is not used, and what each class holds (all splits together)."""
    allw = pd.concat([x.assign(split=s) for s, x in tables.items()])
    ships = {s: set(x["primary_mmsi"].dropna()) for s, x in tables.items()}
    train_t = np.sort(pd.to_datetime(tables["train"]["start_utc"]).values)
    near = {}
    for s in ("val", "test"):
        t = pd.to_datetime(tables[s]["start_utc"]).values
        i = np.searchsorted(train_t, t).clip(1, len(train_t) - 1)
        gap = np.minimum(abs(t - train_t[i - 1]), abs(train_t[i] - t)).astype("timedelta64[s]").astype(int)
        near[s] = {"median_s_to_nearest_train_window": float(np.median(gap)),
                   "share_within_60_s": float((gap <= 60).mean())}
    return {
        "source": "Zenodo 21409381 v2, Single_Vessel_Classification/{train,val,test}.csv",
        "windows_per_split": {s: int(len(x)) for s, x in tables.items()},
        "ships_per_split": {s: len(v) for s, v in ships.items()},
        "ships_shared": {"train_val": len(ships["train"] & ships["val"]),
                         "train_test": len(ships["train"] & ships["test"]),
                         "val_test": len(ships["val"] & ships["test"])},
        "time_to_nearest_train_window": near,
        "by_class_all_splits": {c: {"windows": int(len(g)), "ships": int(g["primary_mmsi"].nunique()),
                                    "windows_within_1_km": int((g["primary_dist"] <= MAX_KM).sum()),
                                    "max_windows_one_ship": int(g["primary_mmsi"].value_counts().max())}
                                for c, g in allw.groupby("primary_class")},
        "distance_km_quantiles": {str(q): float(v) for q, v in allw["primary_dist"].quantile([.1, .5, .9]).items()},
    }


def main() -> int:
    import runs
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "detection":  # select vessel/background windows for the stage 1 check and fetch them
        code_git = runs.envinfo.git_info(HERE)
        tables = pd.concat([pd.read_csv(DATA / "labels" / "Binary_Detection" / f"{s}.csv") for s in
                            ("train", "val", "test")], ignore_index=True)
        sel = select_detection(tables)
        sel.to_csv(DETECTION_CSV, index=False, lineterminator="\n")
        runs.save_json(DETECTION_CSV.with_suffix(".json"), {
            "made_at": runs.now_iso(), "code_git": code_git, "rule": "Binary_Detection (all three CSVs), 800 per class "
            "spread over days, vessels within 1 km; background = no AIS vessel nearby", "seed": SEED,
            "selection_sha256": _sha(DETECTION_CSV),
            "per_class": {int(k): int(v) for k, v in sel["label_vessel"].value_counts().items()},
            "days": int(sel["day"].nunique())})
        print(json.dumps(fetch_selected(sel, DATA / "detection_wavs"), indent=1))
        return 0
    if cmd == "survey":
        tables = {s: pd.read_csv(LABELS / f"{s}.csv") for s in ("train", "val", "test")}
        out = {"made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(HERE), **survey(tables)}
        print(runs.save_json(HERE / "results" / "portia_survey.json", out))
        return 0
    if cmd == "select":
        code_git = runs.envinfo.git_info(HERE)  # before writing outputs, which would count as changes
        sel = build_selection(load_tables())
        sel.to_csv(SELECTION_CSV, index=False, lineterminator="\n")
        summary = {
            "made_at": runs.now_iso(), "code_git": code_git, "rule": RULE,
            "label_tables_sha256": {p.name: _sha(p) for p in sorted(LABELS.glob("*.csv"))},
            "selection_csv": SELECTION_CSV.relative_to(HERE).as_posix(), "selection_sha256": _sha(SELECTION_CSV),
            "per_split": {s: {"windows": int(len(g)), "ships": int(g["primary_mmsi"].nunique()),
                              "by_class": {c: {"windows": int(len(x)), "ships": int(x["primary_mmsi"].nunique())}
                                           for c, x in g.groupby("primary_class")}}
                          for s, g in sel.groupby("split")},
        }
        print(json.dumps(summary["per_split"], indent=1))
        print(runs.save_json(SELECTION_JSON, summary))
        return 0
    if cmd == "breakdown" and len(sys.argv) == 3:
        print(breakdown(Path(sys.argv[2]).resolve(), "val"))
        return 0
    if cmd == "score-run" and len(sys.argv) == 3:  # e.g. run 2, trained without PORTIA
        run_dir = Path(sys.argv[2]).resolve()
        scores = score_run(run_dir, "val")
        print(breakdown(run_dir, "val", scores_name=scores.name, out_name="val_portia_breakdown.json"))
        return 0
    sel = pd.read_csv(SELECTION_CSV)
    if cmd == "fetch-selected":  # optional: --limit N --out DIR for a trial
        args = sys.argv[2:]
        limit = int(args[args.index("--limit") + 1]) if "--limit" in args else 0
        out = Path(args[args.index("--out") + 1]) if "--out" in args else WAV_DIR
        print(json.dumps(fetch_selected(sel.head(limit) if limit else sel, out), indent=1))
        return 0
    if cmd == "channels":
        import runs
        out = {"made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(HERE), **channel_check(sel, WAV_DIR),
               "chosen_channel": CHANNEL}
        print(json.dumps(out["per_channel"], indent=1))
        print(runs.save_json(HERE / "results" / "portia_channels.json", out))
        return 0
    if cmd == "extract":
        print(extract(sel))
        return 0
    if cmd == "cache":
        for split in ("train", "val", "test"):
            c = build_cache(sel, split)
            print(split, c["waves"].name, c["key"][:8])
        return 0
    raise SystemExit("usage: portia.py survey | select | fetch-selected | channels | extract | cache | breakdown <run> | score-run <run>")


if __name__ == "__main__":
    raise SystemExit(main())
