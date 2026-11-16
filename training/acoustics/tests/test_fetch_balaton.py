"""Tests for fetch_balaton.py: which files to fetch and MD5 checks (no network)."""
import hashlib

import pytest

import fetch_balaton


def _api(files):
    return {"status": "OK", "data": {"latestVersion": {
        "versionNumber": 1, "license": {"name": "CC BY-NC 4.0"},
        "files": [{"dataFile": {"id": i, "filename": n, "filesize": len(b), "md5": hashlib.md5(b).hexdigest()}}
                  for i, (n, b) in enumerate(files, start=100)]}}}


def test_lists_every_file_with_id_size_and_md5():
    files = fetch_balaton.file_list(_api([("00001.wav", b"abc"), ("metadata.csv", b"x")]))
    assert [(f["id"], f["filename"], f["filesize"]) for f in files] == [(100, "00001.wav", 3), (101, "metadata.csv", 1)]
    assert files[0]["md5"] == hashlib.md5(b"abc").hexdigest()


def test_skips_files_already_downloaded_with_the_right_md5(tmp_path):
    files = fetch_balaton.file_list(_api([("00001.wav", b"abc"), ("00002.wav", b"def"), ("00003.wav", b"ghi")]))
    (tmp_path / "00001.wav").write_bytes(b"abc")   # good
    (tmp_path / "00002.wav").write_bytes(b"xxx")   # corrupt -> fetch again
    todo = fetch_balaton.still_needed(files, tmp_path)
    assert [f["filename"] for f in todo] == ["00002.wav", "00003.wav"]


def test_refuses_a_non_json_reply():
    with pytest.raises(RuntimeError, match="not JSON"):
        fetch_balaton.parse_api(b"<!DOCTYPE html><title>CONCORDA in maintenance</title>")
