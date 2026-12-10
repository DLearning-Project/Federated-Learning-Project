"""HTTP-level checks for the spectrogram explorer endpoints.

Run with the rest of the backend tests (`pytest` from backend/, with
requirements-dev.txt installed). The audio comes from a tiny fake dataset built
in a temporary folder, so no real recordings are needed.
"""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.test_acoustics_dsp import SHIP_NAME, sine, write_wav

client = TestClient(app)
API = "/api/v1/acoustics"


class _FakeSettings:
    def __init__(self, path: Path, full: Path | None = None):
        self.acoustics_data_path = path
        self.acoustics_full_data_path = full if full is not None else path.parent / "no_full_dataset"


@pytest.fixture(autouse=True)
def _no_bundled_clips(tmp_path, monkeypatch):
    """Keep the committed curated clips out of tests unless a test opts in."""
    from app.modules.acoustics import clips as clips_mod

    monkeypatch.setattr(clips_mod, "BUNDLED_DIR", tmp_path / "no_bundled_clips")


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "qiandaoear22"
    write_wav(root / "speedboat_target" / SHIP_NAME, sine(1000, 52734, 3.0), 4, 52734)
    monkeypatch.setattr("app.modules.acoustics.router.get_settings", lambda: _FakeSettings(root))
    return root


def test_clips_lists_the_dataset(data_dir):
    body = client.get(f"{API}/clips").json()
    assert body["dataset_found"] is True
    assert [c["id"] for c in body["clips"]] == [f"speedboat_target/{SHIP_NAME}"]
    assert body["clips"][0]["recording_id"] == "20220628151815"


def test_clips_without_a_dataset_is_empty_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr("app.modules.acoustics.router.get_settings", lambda: _FakeSettings(tmp_path / "missing"))
    res = client.get(f"{API}/clips")
    assert res.status_code == 200
    assert res.json()["dataset_found"] is False and res.json()["clips"] == []


def test_synthetic_spectrogram_works_without_data(tmp_path, monkeypatch):
    monkeypatch.setattr("app.modules.acoustics.router.get_settings", lambda: _FakeSettings(tmp_path / "missing"))
    body = client.post(f"{API}/spectrogram", json={}).json()
    assert body["mode"] == "illustrative"
    assert body["results"]["frames"] == 301 and body["results"]["mel_bins"] == 64
    assert np.array(body["results"]["spectrogram_db"]).shape == (64, 301)


def test_recording_spectrogram_is_measured(data_dir):
    payload = {"source": "recording", "clip_id": f"speedboat_target/{SHIP_NAME}", "n_mels": 32}
    body = client.post(f"{API}/spectrogram", json=payload).json()
    assert body["mode"] == "measured"
    assert body["results"]["mel_bins"] == 32
    assert body["inputs"]["n_mels"] == 32


def test_unknown_clip_is_404_with_a_message(data_dir):
    res = client.post(f"{API}/spectrogram", json={"source": "recording", "clip_id": "speedboat_target/nope.wav"})
    assert res.status_code == 404
    assert "clip" in res.json()["detail"].lower()


def test_path_traversal_is_refused(data_dir):
    res = client.post(f"{API}/spectrogram", json={"source": "recording", "clip_id": "../../etc/passwd"})
    assert res.status_code == 404


@pytest.mark.parametrize(
    "bad",
    [
        {"n_fft": 256, "hop_length": 512},
        {"sample_rate_hz": 16000, "fmax_hz": 14000},
        {"source": "recording"},
        {"n_mels": 500},
        {"unknown_field": 1},
    ],
)
def test_invalid_settings_return_422(data_dir, bad):
    res = client.post(f"{API}/spectrogram", json=bad)
    assert res.status_code == 422
    assert isinstance(res.json()["detail"], str)


# --- measured training results ----------------------------------------------------

def test_experiments_returns_measured_envelope(tmp_path, monkeypatch):
    import json

    from app.modules.acoustics import service

    data = {
        "generated_at": "2026-12-05T00:00:00+00:00", "source": "test", "task": "binary",
        "dataset": {"name": "QiandaoEar22"}, "partitions": {"iid": [], "day": []}, "partition_rule": "r",
        "model": {}, "selection_rule": "s", "limitations": ["l"],
        "experiments": [{"id": "centralized", "curve": [{"step": 1, "val_roc_auc": 0.9}]}],
    }
    path = tmp_path / "acoustics_experiments.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(service, "EXPERIMENTS_FILE", path)
    monkeypatch.setattr(service.experiments, "__defaults__", (path,))
    r = client.get(f"{API}/experiments")
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "measured"
    assert body["results"]["experiments"][0]["id"] == "centralized"


def test_experiments_missing_file_is_404(tmp_path, monkeypatch):
    from app.modules.acoustics import service

    monkeypatch.setattr(service.experiments, "__defaults__", (tmp_path / "none.json",))
    r = client.get(f"{API}/experiments")
    assert r.status_code == 404
    assert "export_web.py" in r.json()["detail"]


# --- curated test-split clip set ------------------------------------------------------

def _curated(tmp_path, monkeypatch, with_audio=True):
    import json

    from app.modules.acoustics import clips as clips_mod

    full = tmp_path / "full"
    if with_audio:
        write_wav(full / "SpeedBoat" / "target" / f"{SHIP_NAME}", sine(1000, 52734, 3.0), 4, 52734)
    full.mkdir(exist_ok=True)
    data = {"runs": [{"id": "centralized", "label": "Centralized", "threshold": 0.9}],
            "clips": [{"id": "test-01", "file": f"SpeedBoat/target/{SHIP_NAME}", "offset_s": 0.0,
                       "group": "One vessel: speedboat", "label": "SpeedBoat (near, strong)", "note": "n",
                       "is_vessel": True, "recording_id": "20220625124843", "closest_distance": "near",
                       "scores": [{"run": "centralized", "score": 0.97}]}]}
    path = tmp_path / "acoustics_clips.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(clips_mod, "CURATED_FILE", path)
    sample = tmp_path / "sample"
    write_wav(sample / "speedboat_target" / SHIP_NAME, sine(1000, 52734, 3.0), 4, 52734)
    monkeypatch.setattr("app.modules.acoustics.router.get_settings", lambda: _FakeSettings(sample, full))
    return full


def test_curated_set_listed_with_scores(tmp_path, monkeypatch):
    _curated(tmp_path, monkeypatch)
    body = client.get(f"{API}/clips").json()
    assert body["clip_set"] == "test"
    assert [c["id"] for c in body["clips"]] == ["test-01"]
    assert body["clips"][0]["scores"] == [{"run": "centralized", "score": 0.97}]
    assert body["runs"][0]["threshold"] == 0.9


def test_curated_clip_spectrogram_by_id(tmp_path, monkeypatch):
    _curated(tmp_path, monkeypatch)
    r = client.post(f"{API}/spectrogram", json={"source": "recording", "clip_id": "test-01"})
    assert r.status_code == 200
    assert r.json()["mode"] == "measured"


def test_curated_ids_only_no_paths_into_full_dataset(tmp_path, monkeypatch):
    _curated(tmp_path, monkeypatch)
    r = client.post(f"{API}/spectrogram", json={"source": "recording", "clip_id": f"SpeedBoat/target/{SHIP_NAME}"})
    assert r.status_code == 404


def test_falls_back_to_sample_without_full_audio(tmp_path, monkeypatch):
    _curated(tmp_path, monkeypatch, with_audio=False)
    body = client.get(f"{API}/clips").json()
    assert body["clip_set"] == "sample"
    assert body["clips"][0]["category"] == "speedboat_target"


def _bundle(tmp_path, monkeypatch) -> Path:
    from app.modules.acoustics import clips as clips_mod

    bundled = tmp_path / "bundled"
    write_wav(bundled / "test-01.wav", sine(1000, 52734, 3.0), 4, 52734)
    monkeypatch.setattr(clips_mod, "BUNDLED_DIR", bundled)
    return bundled


def test_bundled_clips_work_without_full_dataset(tmp_path, monkeypatch):
    _curated(tmp_path, monkeypatch, with_audio=False)
    _bundle(tmp_path, monkeypatch)
    body = client.get(f"{API}/clips").json()
    assert body["clip_set"] == "test"
    assert [c["id"] for c in body["clips"]] == ["test-01"]
    r = client.post(f"{API}/spectrogram", json={"source": "recording", "clip_id": "test-01"})
    assert r.status_code == 200
    assert r.json()["results"]["clip_seconds"] == 3.0


def test_bundled_copy_is_read_from_the_start(tmp_path):
    """A bundled copy is already the window, so the list's offset must not be applied again."""
    from app.modules.acoustics import clips as clips_mod

    path = tmp_path / "list.json"
    path.write_text('{"clips": [{"id": "test-02", "file": "noise_target/x/DATA0001.WAV", "offset_s": 120.0,'
                    ' "group": "g", "label": "l", "is_vessel": false, "recording_id": "r"}]}', encoding="utf-8")
    bundled = tmp_path / "b"
    write_wav(bundled / "test-02.wav", sine(1000, 52734, 3.0), 3, 52734)
    found, _ = clips_mod.curated_set(tmp_path / "missing", path=path, bundled=bundled)
    assert found[0].path == bundled / "test-02.wav" and found[0].offset_s == 0.0


def test_bundled_ids_cannot_escape_the_folder(tmp_path):
    from app.modules.acoustics import clips as clips_mod

    path = tmp_path / "list.json"
    path.write_text('{"clips": [{"id": "../secret", "file": "x.wav", "offset_s": 0,'
                    ' "group": "g", "label": "l", "is_vessel": true, "recording_id": "r"}]}', encoding="utf-8")
    write_wav(tmp_path / "secret.wav", sine(1000, 52734, 3.0), 4, 52734)
    assert clips_mod.curated_set(tmp_path / "missing", path=path, bundled=tmp_path / "b") is None


def test_committed_bundle_matches_the_curated_list():
    """Every curated clip has a committed 3 s copy (regenerate with bundle_web_clips.py)."""
    import json

    from app.modules.acoustics import clips as clips_mod

    root = Path(clips_mod.__file__).resolve().parents[2] / "data"
    ids = [c["id"] for c in json.loads((root / "acoustics_clips.json").read_text(encoding="utf-8"))["clips"]]
    manifest = json.loads((root / "acoustics_clips" / "manifest.json").read_text(encoding="utf-8"))
    assert [e["id"] for e in manifest["clips"]] == ids
    assert all((root / "acoustics_clips" / f"{i}.wav").is_file() for i in ids)


def _with_noise(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "qiandaoear22_bg"
    write_wav(root / "speedboat_target" / SHIP_NAME, sine(1000, 52734, 3.0), 4, 52734)
    write_wav(root / "noise" / "DATA0001.WAV", sine(2000, 52734, 3.0, amp=0.01), 2, 52734)
    write_wav(root / "noise" / "DATA0002.WAV", sine(3000, 52734, 3.0, amp=0.01), 2, 52734)
    monkeypatch.setattr("app.modules.acoustics.router.get_settings", lambda: _FakeSettings(root))
    return root


def test_recording_comes_with_a_background_reference(tmp_path, monkeypatch):
    _with_noise(tmp_path, monkeypatch)
    res = client.post(f"{API}/spectrogram", json={"source": "recording", "clip_id": f"speedboat_target/{SHIP_NAME}"}).json()["results"]
    assert len(res["background_db"]) == res["mel_bins"] == 64
    assert res["background_clips"] == 2
    # The vessel's 1 kHz tone stands well above the quiet background in its own band.
    band = int(np.argmin(np.abs(np.array(res["mel_center_hz"]) - 1000)))
    assert max(res["spectrogram_db"][band]) - res["background_db"][band] > 20


def test_background_leaves_out_the_clip_shown(tmp_path, monkeypatch):
    _with_noise(tmp_path, monkeypatch)
    res = client.post(f"{API}/spectrogram", json={"source": "recording", "clip_id": "noise/DATA0001.WAV"}).json()["results"]
    assert res["background_clips"] == 1


def test_synthetic_has_no_background(tmp_path, monkeypatch):
    _with_noise(tmp_path, monkeypatch)
    res = client.post(f"{API}/spectrogram", json={}).json()["results"]
    assert res["background_db"] is None and res["background_clips"] == 0
