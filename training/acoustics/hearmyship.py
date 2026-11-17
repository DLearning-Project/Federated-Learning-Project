"""HearMyShip recordings as stage 2 data (proposed 2026-11-17, see TRAINING.md).

  .venv/Scripts/python.exe hearmyship.py survey   # vessels by type and length -> results/hearmyship_survey.json
  .venv/Scripts/python.exe hearmyship.py cache    # 3 s windows at 32 kHz + craft labels -> data/cache/

Data: fetch_hearmyship.py (data/hearmyship/). One vessel per recording, 20 s around its closest point
of approach (CPA), 48 kHz mono, with measured length and type.

Labels (the 12 m rule on measured length): small craft yes = powered craft under 12 m (motorboats,
fishing and tour boats); large craft yes = any vessel 12 m or longer. Sailboats are left out entirely,
whatever their length (decided 2026-11-17: the metadata does not say whether the engine was running). Windows: the middle
18 s as six 3 s windows (centred on the CPA), resampled 48 -> 32 kHz with soxr HQ as in training.
Cross-validation groups by recording day; each recording is one pass.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "hearmyship"
AUDIO = DATA / "audio"
CACHE_DIR = HERE / "data" / "cache"
RATE = 32000
WINDOW_S, MAX_WINDOWS = 3, 6
LARGE_M = 12.0
RULE = {"source": "HearMyShip (hearmyship.fer.hr), vessels.json + 20 s CPA WAVs",
        "small_craft": "1 if length < 12 m, 0 if >= 12 m", "left_out": "sailboats (any length)",
        "large_craft": "1 if length >= 12 m, else 0", "windows": "middle 18 s as six 3 s windows, 48 -> 32 kHz soxr HQ",
        "group": "recording day (UTC date)", "pass": "one recording"}


def is_sailboat(category: str) -> bool:
    return category.lower().startswith("sail")


def craft_labels(category: str, length: float) -> tuple[int, int] | None:
    """(small, large) by measured length; None for sailboats, which are left out."""
    if is_sailboat(category):
        return None
    return (0, 1) if length >= LARGE_M else (1, 0)


def cpa_windows(x: np.ndarray, rate: int = RATE) -> np.ndarray:
    """Up to six consecutive 3 s windows centred on the middle of the recording (the CPA)."""
    size = WINDOW_S * rate
    k = min(MAX_WINDOWS, len(x) // size)
    start = int(round(len(x) / 2 - k * size / 2))
    return np.stack([x[start + i * size:start + (i + 1) * size] for i in range(k)]) if k else np.zeros((0, size),
                                                                                                    np.float32)


def file_name(sound: str) -> str:
    return sound.replace("\\", "/").rstrip("/").split("/")[-1]


def vessel_table(vessels: list[dict]) -> pd.DataFrame:
    t = pd.DataFrame([{"id": v["id"], "file": file_name(v["sound"]), "category": v["category"],
                       "subcategory": v["subcategory"], "length": float(v["length"]), "speed": float(v["speed"]),
                       "time": v["time"]} for v in vessels])
    t["day"] = pd.to_datetime(t["time"]).dt.strftime("%Y-%m-%d")
    t = t[~t["category"].map(is_sailboat)].reset_index(drop=True)
    labels = [craft_labels(c, l) for c, l in zip(t["category"], t["length"])]
    t["small"] = [a for a, _ in labels]
    t["large"] = [b for _, b in labels]
    return t


def load_vessels() -> pd.DataFrame:
    """Vessel table without sailboats."""
    raw = json.loads((DATA / "vessels.json").read_text(encoding="utf-8"))
    return vessel_table(raw["vessels"] if isinstance(raw, dict) else raw)


def load_all_vessels() -> list[dict]:
    raw = json.loads((DATA / "vessels.json").read_text(encoding="utf-8"))
    return raw["vessels"] if isinstance(raw, dict) else raw


def load_32k(path: Path) -> np.ndarray:
    import soundfile as sf
    import soxr
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x[:, 0]
    return x if sr == RATE else soxr.resample(x, sr, RATE, quality="HQ").astype(np.float32)


def survey(t: pd.DataFrame) -> dict:
    size = np.where(t["length"] >= LARGE_M, ">=12 m", "<12 m")
    return {"vessels": int(len(t)), "days": int(t["day"].nunique()),
            "by_category_and_size": {c: {s: int(n) for s, n in g.groupby(size[g.index]).size().items()}
                                     for c, g in t.groupby("category")},
            "small_craft": {k: int((t["small"] == v).sum()) for k, v in (("yes", 1), ("no", 0))},
            "large_craft": {k: int((t["large"] == v).sum()) for k, v in (("yes", 1), ("no", 0))},
            "length_m": {k: float(v) for k, v in t["length"].describe().items()},
            "speed": {k: float(v) for k, v in t["speed"].describe().items()},
            "per_day_vessels": {k: int(v) for k, v in t.groupby("day").size().items()}}


def build_cache(t: pd.DataFrame, audio_dir: Path = AUDIO, cache_dir: Path = CACHE_DIR) -> dict:
    """Six CPA windows per recording: waves (n, 96000) float32, labels (n, 2), meta rows."""
    t = t[[(Path(audio_dir) / f).exists() for f in t["file"]]].reset_index(drop=True)
    key = hashlib.sha256(json.dumps({"rule": RULE, "files": t["file"].tolist()}).encode()).hexdigest()
    stem = f"hearmyship_{key[:8]}"
    paths = {"waves": cache_dir / f"{stem}_waves.npy", "labels": cache_dir / f"{stem}_labels.npy",
             "meta": cache_dir / f"{stem}_meta.json"}
    if not all(p.exists() for p in paths.values()):
        cache_dir.mkdir(parents=True, exist_ok=True)
        waves, labels, rows = [], [], []
        for r in t.itertuples():
            w = cpa_windows(load_32k(Path(audio_dir) / r.file))
            for i in range(len(w)):
                rows.append({"clip_id": r.file, "offset_s": f"{i * WINDOW_S}", "day": r.day, "pass_id": r.file,
                             "category": r.category, "length": r.length, "speed": r.speed})
                labels.append([r.small, r.large])
            waves.append(w)
        np.save(paths["waves"], np.concatenate(waves).astype(np.float32))
        np.save(paths["labels"], np.array(labels, np.int64))
        paths["meta"].write_text(json.dumps({"key": key, "rule": RULE, "rows": rows}, indent=1), encoding="utf-8")
    return {**paths, "key": key}


def main() -> int:
    import runs
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "survey":
        out = {"made_at": runs.now_iso(), "code_git": runs.envinfo.git_info(HERE), "rule": RULE,
               "vessels_json_sha256": hashlib.sha256((DATA / "vessels.json").read_bytes()).hexdigest(),
               "sailboats_left_out": sum(is_sailboat(v["category"]) for v in load_all_vessels()),
               **survey(load_vessels())}
        print(runs.save_json(HERE / "results" / "hearmyship_survey.json", out))
        return 0
    if cmd == "cache":
        c = build_cache(load_vessels())
        print(c["waves"].name, len(np.load(c["labels"])))
        return 0
    raise SystemExit("usage: hearmyship.py survey | cache")


if __name__ == "__main__":
    raise SystemExit(main())
