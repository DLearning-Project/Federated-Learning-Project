"""Catalog of QiandaoEar22 recordings: a committed curated set, or a local download.

Only the 45 curated 3 s windows (below) are part of the repository. Any other
audio is read from a local folder with this layout, and the catalog works
without it:

    <data_dir>/speedboat_target/*.wav     3 s clips, a speedboat is among the vessels
    <data_dir>/speedboat_other/*.wav      3 s clips, ships but no speedboat
    <data_dir>/noise/<group>/DATA####.WAV 5-minute background recordings

A clip is addressed by its path relative to the data folder. Requests never
supply a filesystem path directly: `resolve_clip` rejects anything that is not
a .wav file inside the data folder.

Curated test set: the catalog prefers the windows listed in
backend/app/data/acoustics_clips.json (made by
training/acoustics/curate_web_clips.py): test-split windows only, each with the
score every trained model gave it. Their audio is the committed 3 s copies in
backend/app/data/acoustics_clips/ (byte-identical samples, made by
training/acoustics/bundle_web_clips.py), or else the full extracted dataset
(training/acoustics/data/qiandaoear22_full). Those clips are addressed by their
list id (`test-01` ...), never by a path.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

# Ship clip names: <YYYYMMDDHHMMSS>_<M|S>_<vessel>&<vessel>..._<n>_label__<k>__<i>.wav
# where <vessel> is <Name>_<distance N/M/F>_<audibility S/M/W>. The 14-digit
# timestamp is the start of the original 5-minute recording (meaning inferred
# from file names and times, to be confirmed in the dataset audit).
_SHIP_NAME = re.compile(r"^(?P<ts>\d{14})_(?P<multi>[MS])_(?P<vessels>.+?)_(?P<n>\d+)_label__(?P<label>\d+)__(?P<idx>\d+)$")
_DISTANCE = {"N": "near", "M": "medium", "F": "far"}
_AUDIBILITY = {"S": "strong", "M": "middle", "W": "weak"}

NOISE_WINDOW_OFFSET_S = 60.0  # background files are 5 minutes: skip the first minute
_CATEGORIES = ("speedboat_target", "speedboat_other", "noise")
# Windows names a copied file "<name> - 副本" ("copy"). In QiandaoEar22 most copies
# have no original in the same folder, so a copy is only skipped when it is
# byte-identical to "<name>" next to it.
_COPY_SUFFIX = " - 副本"


@dataclass(frozen=True)
class Clip:
    id: str  # path relative to the data folder, with forward slashes
    path: Path
    category: str  # speedboat_target | speedboat_other | noise
    label: str
    recording_id: str
    offset_s: float
    # Curated test-set clips only:
    group: str | None = None
    note: str | None = None
    closest_distance: str | None = None
    scores: tuple = field(default_factory=tuple)  # ((run id, score), ...)


def _vessels(text: str) -> list[str]:
    out = []
    for token in text.split("&"):
        parts = token.rsplit("_", 2)
        if len(parts) == 3 and parts[1] in _DISTANCE and parts[2] in _AUDIBILITY:
            out.append(f"{parts[0]} ({_DISTANCE[parts[1]]}, {_AUDIBILITY[parts[2]]})")
        else:
            out.append(token)
    return out


def describe(category: str, stem: str) -> tuple[str, str]:
    """(human-readable label, recording id) from a category and file stem."""
    stem = stem.removesuffix(_COPY_SUFFIX)
    if category == "noise":
        return f"Background noise, recording {stem}", stem
    match = _SHIP_NAME.match(stem)
    if not match:
        return stem, stem
    vessels = ", ".join(_vessels(match["vessels"]))
    return f"{vessels}", match["ts"]


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _is_identical_copy(path: Path) -> bool:
    if not path.stem.endswith(_COPY_SUFFIX):
        return False
    original = path.with_name(path.stem.removesuffix(_COPY_SUFFIX) + path.suffix)
    return (
        original.is_file()
        and original.stat().st_size == path.stat().st_size
        and _sha256(original) == _sha256(path)
    )


def _is_wav(path: Path) -> bool:
    return path.suffix.lower() == ".wav" and not _is_identical_copy(path)


def _make_clip(root: Path, path: Path, category: str) -> Clip:
    label, recording_id = describe(category, path.stem)
    offset = NOISE_WINDOW_OFFSET_S if category == "noise" else 0.0
    return Clip(path.relative_to(root).as_posix(), path, category, label, recording_id, offset)


def scan_clips(root: Path, per_category: int = 12) -> list[Clip]:
    """Up to `per_category` clips per category, spread evenly over the sorted files."""
    if not root.is_dir():
        return []
    clips: list[Clip] = []
    for category in _CATEGORIES:
        folder = root / category
        if not folder.is_dir():
            continue
        files = sorted(p for p in folder.rglob("*") if p.is_file() and _is_wav(p))
        if len(files) > per_category:
            picks = np.linspace(0, len(files) - 1, per_category).round().astype(int)
            files = [files[i] for i in sorted(set(picks.tolist()))]
        clips.extend(_make_clip(root, p, category) for p in files)
    return clips


class ClipNotFound(LookupError):
    """The requested clip id is not a usable recording in the data folder."""


def resolve_clip(root: Path, clip_id: str) -> Clip:
    """Map a clip id to a file, refusing anything outside the data folder."""
    if not root.is_dir():
        raise ClipNotFound("The QiandaoEar22 data folder was not found on the server.")
    root_resolved = root.resolve()
    path = (root_resolved / clip_id).resolve()
    category = clip_id.replace("\\", "/").split("/", 1)[0]
    if (
        category not in _CATEGORIES
        or not path.is_relative_to(root_resolved)
        or not path.is_file()
        or not _is_wav(path)
    ):
        raise ClipNotFound("Unknown clip. Choose one from the clip list.")
    return _make_clip(root_resolved, path, category)


CURATED_FILE = Path(__file__).resolve().parents[2] / "data" / "acoustics_clips.json"
# 3 s copies of the curated windows, committed so the deployed app has real audio
# (made by training/acoustics/bundle_web_clips.py; QiandaoEar22, CC BY 4.0, see README.md there).
BUNDLED_DIR = Path(__file__).resolve().parents[2] / "data" / "acoustics_clips"
_CURATED_ID = re.compile(r"test-\d{2,3}")


@lru_cache(maxsize=4)
def _load_curated(path: Path, mtime: float) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _curated_audio(c: dict, bundled: Path, full_root: Path) -> tuple[Path, float] | None:
    """(file, offset) for one curated window: the bundled copy if present, else the full dataset."""
    if _CURATED_ID.fullmatch(c["id"]):
        copy = bundled / f"{c['id']}.wav"
        if copy.is_file():
            return copy, 0.0
    if full_root.is_dir():
        root = full_root.resolve()
        file = (root / c["file"]).resolve()
        if file.is_relative_to(root) and file.is_file() and _is_wav(file):
            return file, float(c["offset_s"])
    return None


def curated_set(
    full_root: Path, path: Path | None = None, bundled: Path | None = None
) -> tuple[list[Clip], list[dict]] | None:
    """The curated test-split clips whose audio is available, plus the runs that scored them.

    Audio comes from the bundled 3 s copies (backend/app/data/acoustics_clips/<id>.wav) when
    present, otherwise from the full dataset under `full_root`. None when the list is missing or
    no clip has audio (the caller then falls back to scan_clips)."""
    path = path or CURATED_FILE
    bundled = bundled or BUNDLED_DIR
    if not path.is_file():
        return None
    data = _load_curated(path, path.stat().st_mtime)
    out = []
    for c in data["clips"]:
        found = _curated_audio(c, bundled, full_root)
        if found is None:
            continue
        file, offset = found
        out.append(Clip(
            id=c["id"], path=file, category="test_vessel" if c["is_vessel"] else "test_noise",
            label=c["label"], recording_id=c["recording_id"], offset_s=offset,
            group=c["group"], note=c.get("note"), closest_distance=c.get("closest_distance"),
            scores=tuple((s["run"], float(s["score"])) for s in c.get("scores", [])),
        ))
    return (out, data.get("runs", [])) if out else None
