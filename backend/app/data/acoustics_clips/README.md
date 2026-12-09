# Curated QiandaoEar22 clips

These 45 WAV files are 3-second excerpts of recordings from **QiandaoEar22**
(Feng Hong and Xiaoyang Du, "QiandaoEar22", IEEE DataPort, 2024,
doi:10.2206/QDE22), an underwater acoustic dataset recorded at Qiandao Lake,
China, published on IEEE DataPort under the
[Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

**Changes made:** each file is one 3-second window cut from the original
recording (ship clips are already 3 s; background windows are cut from
5-minute files at the listed offset). The samples, sample rate (52,734 Hz),
sample width and channel count are unchanged. `manifest.json` lists the
source file, offset and SHA-256 of every excerpt.

They are the test-split windows listed in `../acoustics_clips.json`
(made by `training/acoustics/curate_web_clips.py`), copied here by
`training/acoustics/bundle_web_clips.py` so the deployed web app can show real
recordings without the 21 GB dataset. None was used for training or model
selection.
