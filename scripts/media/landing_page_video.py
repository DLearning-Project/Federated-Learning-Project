#!/usr/bin/env python3
"""
Federated learning explainer, v2.

Renders 11 scenes as separate encoded files and joins them with the concat
demuxer in copy mode. Every scene is drawn in a headless Chromium page at
1920x1080 and captured frame by frame, so the motion is real animation rather
than a slide show of stills.

House rules honoured here:
  * each scene is written to a temporary name and renamed only when ffmpeg
    exits with code 0, so a stopped render never leaves a playable stub
  * fades live inside each scene file, never between finished files
  * the join step re-encodes nothing
  * no hyphens appear in any on screen text or in the narration

Usage (from the repository root):
    python3 scripts/media/landing_page_video.py              render everything
    python3 scripts/media/landing_page_video.py --preview    write the three densest frames only
    python3 scripts/media/landing_page_video.py --force      re-encode every scene, ignoring what is on disk
    python3 scripts/media/landing_page_video.py --silent     skip the voice track
    python3 scripts/media/landing_page_video.py --speeds     also write 1.5x and 2x copies

Everything is written to scripts/media/out/ (next to this file, ignored by Git), wherever the
command is run from. The site serves its own copy of the finished video:
    cp scripts/media/out/federated_learning_intro.mp4 frontend/public/media/shared/

A voice track is built and muxed in by default. Lines are spoken by festival
with the slt voice, which runs entirely offline, so the voice is synthetic. To use real recordings
instead, drop one wav per scene into scripts/media/out/voice_in, named after the scene id
(hook.wav, central.wav and so on) and run again: any file found there is used
as is and nothing is synthesized for that scene.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent          # scripts/media/
OUT = ROOT / "out"                               # scripts/media/out/, ignored by Git
SCENE_DIR = OUT / "scenes"
PREVIEW_DIR = OUT / "preview"
FINAL = OUT / "federated_learning_intro.mp4"

WIDTH, HEIGHT, FPS = 1920, 1080, 30
FADE = 0.3          # content fades out 0.3 s and the next fades in 0.3 s: 0.6 s per boundary
ZOOM = 0.035        # slow push on every scene

CHROME = "/opt/pw-browsers/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell"

PALETTE = {
    "bg": "#0B1B33",        # deep navy, every slide
    "panel": "#15294A",     # card fill
    "line": "#2A4269",      # hairline
    "accent": "#3FC9F4",    # the one bright colour
    "warm": "#FFB638",      # the one warm highlight
    "ink": "#F3F7FC",
    "muted": "#9DB2CF",
}

# id, eyebrow, duration in seconds, narration line
SCENES = [
    ("hook",    "",                      7.5, "Learn together. Share nothing. That is the whole idea behind federated learning."),
    ("central", "The old way",          11, "Training a model usually means collecting everyone's data in one place. That breaks down when the data is private, regulated, or too large to move."),
    ("flip",    "The flip",              8, "Federated learning turns it around. The model travels to the data, and the raw records never leave."),
    ("round",   "The loop",             13, "Four steps. The server sends the model out. Each client trains on its own data. Only the updated weights come back. The server averages them, and the round begins again."),
    ("applied", "In the world",         12, "Keyboards that improve without uploading your text. Hospitals training on scans that cannot be shared. Sensors in the ocean. Machines on a factory floor."),
    ("gains",   "What you get",         11.5, "Privacy by design. No raw data leaving home. Many partners learning from each other. Training spread across every device that holds data."),
    ("limits",  "The honest part",       10.5, "It is not free. Clients hold very different data. Every round costs bandwidth. And devices vary enormously in speed and power."),
    ("who",     "Who it is for",         8.5, "Built for researchers, developers, organizations, students, and anyone working in a regulated field."),
    ("parts",   "The platform",         15.5, "Three areas. Language models, trained together and tuned with parameter efficient methods. Underwater acoustics, where signals are gathered far apart. And hardware aware training, which fits the work to the device that runs it."),
    ("creed",   "In one line",           9, "Remember one line. Bring the model to the data, not the data to the model. That is federated learning."),
]

DENSE = ["round", "parts", "gains"]     # the three frames checked before any full render

VOICE_IN = None          # set in main(): out/voice_in, for real recordings
SR = 32000               # the voice track runs at the synthesizer's own rate
LEAD = 0.5               # a line starts this long after its scene does
TAIL = 1.0               # breathing room demanded at the end of every line
FEST_VOICE = "cmu_us_slt_arctic_hts"
STRETCH_MIN = 0.80       # never speak faster than this, it starts to sound rushed


def _wav_seconds(path):
    import wave
    with wave.open(str(path), "rb") as r:
        return r.getnframes() / r.getframerate()


def _festival(text, stretch, out):
    src = OUT / "_line.txt"
    src.write_text(text, encoding="utf-8")
    subprocess.run(
        ["text2wave", "-eval",
         "(begin (voice_%s) (Parameter.set 'Duration_Stretch %.3f))" % (FEST_VOICE, stretch),
         str(src), "-o", str(out)],
        check=True, capture_output=True)


def _espeak(text, wpm, out):
    """Fallback when festival is not installed. Clear, but noticeably synthetic."""
    subprocess.run(["espeak-ng", "-v", "mb-us1", "-s", str(int(wpm)), "-w", str(out), text],
                   check=True, capture_output=True)


def speak(text, budget, out):
    """Render one line, slowed or quickened only as far as it takes to fit the budget."""
    festival = shutil.which("text2wave") is not None
    if festival:
        _festival(text, 1.0, out)
        length = _wav_seconds(out)
        if length > budget:
            stretch = max(STRETCH_MIN, budget / length * 0.97)
            _festival(text, stretch, out)
            length = _wav_seconds(out)
    else:
        wpm = 150
        _espeak(text, wpm, out)
        length = _wav_seconds(out)
        if length > budget:
            wpm = min(205, wpm * (length / budget) * 1.03)
            _espeak(text, wpm, out)
            length = _wav_seconds(out)
    # one common format for everything that goes into the track
    norm = out.with_suffix(".norm.wav")
    subprocess.run(["sox", str(out), "-r", str(SR), "-c", "1", "-b", "16", str(norm),
                    "gain", "-n", "-3", "treble", "+3", "3000", "highpass", "70"],
                   check=True, capture_output=True)
    os.replace(norm, out)
    return _wav_seconds(out)


def build_voice(total):
    """One wav for the whole film, each line sitting under its own scene."""
    import wave

    lines_dir = OUT / "voice_lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    track = bytearray(int(round(total * SR)) * 2)
    at = 0.0
    tight = []
    for sid, _eye, dur, line in SCENES:
        budget = dur - LEAD - TAIL
        given = VOICE_IN / ("%s.wav" % sid)
        cut = lines_dir / ("%s.wav" % sid)
        if given.exists():
            subprocess.run(["sox", str(given), "-r", str(SR), "-c", "1", "-b", "16", str(cut)],
                           check=True, capture_output=True)
            length = _wav_seconds(cut)
        else:
            length = speak(line, budget, cut)
        with wave.open(str(cut), "rb") as r:
            pcm = r.readframes(r.getnframes())
        if length > budget:
            tight.append((sid, round(length, 2), round(budget, 2)))
        start = int(round((at + LEAD) * SR)) * 2
        end = min(start + len(pcm), len(track))
        track[start:end] = pcm[:end - start]
        at += dur

    raw = OUT / "voice_raw.wav"
    with wave.open(str(raw), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(bytes(track))

    path = OUT / "voice.wav"
    subprocess.run(["sox", str(raw), str(path),
                    "compand", "0.02,0.25", "-32,-16,-12,-9", "-2", "gain", "-n", "-2"],
                   check=True, capture_output=True)
    raw.unlink(missing_ok=True)
    for sid, got, budget in tight:
        print("  note: %s runs %.2f s against a %.2f s budget" % (sid, got, budget))
    return path


# --------------------------------------------------------------------------- page

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:0;background:__BG__;overflow:hidden}
#stage{position:relative;width:1920px;height:1080px;overflow:hidden;background:__BG__;
  font-family:"Inter","Helvetica Neue",sans-serif;color:__INK__;
  -webkit-font-smoothing:antialiased}
#zoom{position:absolute;inset:0;transform-origin:50% 50%}
#content{position:absolute;inset:0}
#bar{position:absolute;left:0;right:0;bottom:0;height:6px;background:rgba(255,255,255,.08);z-index:9}
#fill{height:100%;width:0;background:__ACCENT__}
.eyebrow{position:absolute;left:140px;top:84px;font-size:24px;font-weight:600;letter-spacing:.20em;
  text-transform:uppercase;color:__ACCENT__}
.h1{position:absolute;left:140px;top:150px;width:1640px;font-family:"Inter Display","Inter",sans-serif;
  font-size:78px;line-height:1.08;font-weight:700;letter-spacing:-.015em}
.lede{position:absolute;left:140px;width:1340px;font-size:34px;line-height:1.45;color:__MUTED__}
.foot{position:absolute;left:140px;width:1640px;font-size:32px;line-height:1.45;color:__MUTED__}
.card{position:absolute;box-sizing:border-box;background:__PANEL__;border:1px solid __LINE__;
  border-radius:24px;padding:34px}
.ct{font-size:36px;font-weight:650;line-height:1.2;letter-spacing:-.01em}
.cb{font-size:26px;line-height:1.42;color:__MUTED__;margin-top:14px}
.term{font-size:36px;font-weight:650;color:__ACCENT__;letter-spacing:-.01em}
.badge{position:absolute;right:28px;top:26px;width:46px;height:46px;border-radius:23px;
  background:__WARM__;color:__BG__;font-size:25px;font-weight:700;line-height:46px;text-align:center}
svg.ov{position:absolute;inset:0;width:1920px;height:1080px;overflow:visible}
</style></head>
<body><div id="stage">
<div id="zoom"><div id="content"></div></div>
<div id="bar"><div id="fill"></div></div>
</div>
<script>
const P = __PAL__;
const clamp01 = (x) => x < 0 ? 0 : x > 1 ? 1 : x;
const seg = (t,a,b) => clamp01((t-a)/(b-a));
const lerp = (a,b,p) => a + (b-a)*p;
const eo  = (x) => 1 - Math.pow(1-x, 3);
const eio = (x) => x < .5 ? 4*x*x*x : 1 - Math.pow(-2*x+2,3)/2;
const eob = (x,o) => { const c1 = o==null?1.3:o, c3 = c1+1;
  return 1 + c3*Math.pow(x-1,3) + c1*Math.pow(x-1,2); };

/* simple flat icons on a 24 grid, one stroke weight everywhere */
const ICONS = {
  phone:  '<rect x="6.5" y="2" width="11" height="20" rx="2.6"/><path d="M10.5 18.6h3"/>',
  cross:  '<rect x="2.5" y="4.5" width="19" height="15" rx="2.6"/><path d="M12 8.6v6.8M8.6 12h6.8"/>',
  wave:   '<path d="M2 8c1.6 0 1.6 2.4 3.3 2.4S6.9 8 8.5 8s1.7 2.4 3.3 2.4S13.5 8 15.2 8s1.6 2.4 3.3 2.4S20.1 8 22 8"/><path d="M2 14c1.6 0 1.6 2.4 3.3 2.4S6.9 14 8.5 14s1.7 2.4 3.3 2.4S13.5 14 15.2 14s1.6 2.4 3.3 2.4S20.1 14 22 14"/>',
  gear:   '<circle cx="12" cy="12" r="6.4"/><circle cx="12" cy="12" r="2.5"/>' +
          [0,45,90,135,180,225,270,315].map(a => '<rect x="10.7" y="2.4" width="2.6" height="3.4" rx="0.7" transform="rotate(' + a + ' 12 12)"/>').join(''),
  server: '<rect x="3" y="3.5" width="18" height="7" rx="2"/><rect x="3" y="13.5" width="18" height="7" rx="2"/><path d="M6.8 7h.01M6.8 17h.01"/>',
  shield: '<path d="M12 2.6 20 5.6v6c0 5-3.6 8.2-8 9.8-4.4-1.6-8-4.8-8-9.8v-6Z"/><path d="M8.8 12.1 11.2 14.5 15.6 10"/>',
  lock:   '<rect x="4" y="10.5" width="16" height="10" rx="2.4"/><path d="M7.8 10.5V7.6a4.2 4.2 0 0 1 8.4 0v2.9"/>',
  share:  '<circle cx="18" cy="5.5" r="2.6"/><circle cx="6" cy="12" r="2.6"/><circle cx="18" cy="18.5" r="2.6"/><path d="m8.3 13.3 7.4 4M15.7 6.7l-7.4 4"/>',
  grid:   '<rect x="3" y="3" width="7.4" height="7.4" rx="1.8"/><rect x="13.6" y="3" width="7.4" height="7.4" rx="1.8"/><rect x="3" y="13.6" width="7.4" height="7.4" rx="1.8"/><rect x="13.6" y="13.6" width="7.4" height="7.4" rx="1.8"/>',
  bars:   '<path d="M4 20V13M10 20V5M16 20V16M22 20V9"/>',
  signal: '<path d="M12 20v-6"/><path d="M7.8 10.4a5.6 5.6 0 0 1 8.4 0"/><path d="M4.2 6.6a10.6 10.6 0 0 1 15.6 0"/><circle cx="12" cy="12.6" r="1.4"/>',
  chip:   '<rect x="6" y="6" width="12" height="12" rx="2.4"/><rect x="10" y="10" width="4" height="4" rx="1"/><path d="M9.4 2.6v3.4M14.6 2.6v3.4M9.4 18v3.4M14.6 18v3.4M2.6 9.4h3.4M2.6 14.6h3.4M18 9.4h3.4M18 14.6h3.4"/>',
  speech: '<path d="M21 14.6a3 3 0 0 1-3 3H8.4L3 21.4V5a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3Z"/><path d="M8 8.4h8M8 12.4h5"/>',
  flask:  '<path d="M9.4 2.6v6L4.1 18.2A2.2 2.2 0 0 0 6 21.4h12a2.2 2.2 0 0 0 1.9-3.2L14.6 8.6v-6"/><path d="M8.2 2.6h7.6M7.2 14.6h9.6"/>',
  code:   '<rect x="2.6" y="4" width="18.8" height="13" rx="2.2"/><path d="M9.6 8.6 7.2 10.9l2.4 2.3M14.4 8.6l2.4 2.3-2.4 2.3M2.6 20.6h18.8"/>',
  bank:   '<path d="M3 9.6 12 4.4l9 5.2"/><path d="M5.6 9.6v8.2M10 9.6v8.2M14 9.6v8.2M18.4 9.6v8.2"/><path d="M3 20.6h18"/>',
  cap:    '<path d="M12 4 22 8.6 12 13.2 2 8.6Z"/><path d="M6.4 10.6v4.6c0 1.8 2.5 3.2 5.6 3.2s5.6-1.4 5.6-3.2v-4.6"/>',
  book:   '<path d="M4 3.6h6.2A2.8 2.8 0 0 1 13 6.4v14a2.2 2.2 0 0 0-2.2-2.2H4Z"/><path d="M20 3.6h-6.2A2.8 2.8 0 0 0 11 6.4v14a2.2 2.2 0 0 1 2.2-2.2H20Z"/>',
  slider: '<path d="M4 7.4h16M4 16.6h16"/><circle cx="9.4" cy="7.4" r="2.6"/><circle cx="15" cy="16.6" r="2.6"/>',
  eye:    '<path d="M2 12s3.6-6.4 10-6.4S22 12 22 12s-3.6 6.4-10 6.4S2 12 2 12Z"/><circle cx="12" cy="12" r="2.8"/>',
};
const ico = (n, s, c) =>
  '<svg viewBox="0 0 24 24" width="' + s + '" height="' + s + '" fill="none" stroke="' + (c || P.accent) +
  '" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">' + (ICONS[n] || ICONS.server) + '</svg>';

const card = (cls, x, y, w, h, html) =>
  '<div class="card ' + cls + '" style="left:' + x + 'px;top:' + y + 'px;width:' + w + 'px;height:' + h + 'px">' + (html || '') + '</div>';

/* an arrow that draws from its start to its end, head appearing last */
function arrow(cls, d, color, head) {
  return '<g class="' + cls + '">' +
    '<path class="' + cls + '-l" d="' + d + '" pathLength="1" fill="none" stroke="' + color +
      '" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" ' +
      'style="stroke-dasharray:1;stroke-dashoffset:1"/>' +
    '<path class="' + cls + '-h" d="M0 0 L-19 -10 L-14 0 L-19 10 Z" transform="translate(' + head[0] + ' ' + head[1] +
      ') rotate(' + head[2] + ')" fill="' + color + '" style="opacity:0"/></g>';
}

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

/* fade and lift a list of elements one by one */
function stagger(els, t, start, step, rise) {
  els.forEach((el, i) => {
    const a = start + i * step;
    el.style.opacity = eo(seg(t, a, a + 0.55));
    el.style.transform = 'translateY(' + lerp(rise == null ? 28 : rise, 0, eob(seg(t, a, a + 0.85))).toFixed(1) + 'px)';
  });
}
function drawArrow(cls, t, a, b) {
  const p = eio(seg(t, a, b));
  $('.' + cls + '-l').style.strokeDashoffset = 1 - p;
  $('.' + cls + '-h').style.opacity = eo(seg(t, b - 0.18, b + 0.1));
}

const S = {};

/* 1 ---------------------------------------------------------------- the hook */
S.hook = () => {
  $('#content').innerHTML =
    '<div id="k1" style="position:absolute;left:0;right:0;top:360px;text-align:center;' +
      'font-family:\'Inter Display\',Inter,sans-serif;font-size:132px;font-weight:700;letter-spacing:-.025em;line-height:1.04">Learn together.</div>' +
    '<div id="k2" style="position:absolute;left:0;right:0;top:500px;text-align:center;color:' + P.accent + ';' +
      'font-family:\'Inter Display\',Inter,sans-serif;font-size:132px;font-weight:700;letter-spacing:-.025em;line-height:1.04">Share nothing.</div>' +
    '<div id="k3" style="position:absolute;left:0;right:0;top:700px;text-align:center;font-size:36px;color:' + P.muted + '">An introduction to federated learning</div>' +
    '<div id="k4" style="position:absolute;left:50%;top:664px;width:0;height:3px;margin-left:0;background:' + P.warm + '"></div>';
  return { render(t) {
    const a = $('#k1'), b = $('#k2'), c = $('#k3'), r = $('#k4');
    a.style.opacity = eo(seg(t, .15, .95));
    a.style.transform = 'translateY(' + lerp(34, 0, eob(seg(t, .15, 1.15))).toFixed(1) + 'px)';
    b.style.opacity = eo(seg(t, .95, 1.75));
    b.style.transform = 'translateY(' + lerp(34, 0, eob(seg(t, .95, 1.95))).toFixed(1) + 'px)';
    const w = eio(seg(t, 1.9, 2.7)) * 220;
    r.style.width = w + 'px'; r.style.marginLeft = (-w / 2) + 'px';
    c.style.opacity = eo(seg(t, 2.3, 3.2));
  } };
};

/* 2 ------------------------------------------------- everything moves to one place */
S.central = () => {
  const SRC = [['phone', 'Phones'], ['cross', 'Hospitals'], ['gear', 'Factories']];
  const SY = [430, 580, 730];
  $('#content').innerHTML =
    '<div class="eyebrow">The old way</div>' +
    '<h1 class="h1">Everything moves to one place</h1>' +
    '<p class="lede" id="cd-l" style="top:300px">That works, until the data is private, regulated, or simply too large to move.</p>' +
    '<svg class="ov"><g id="cd-ar">' +
      SRC.map((s, i) => arrow('cd-a' + i,
        'M576 ' + (SY[i] + 62) + ' C800 ' + (SY[i] + 62) + ' 1020 660 1232 660', P.warm, [1240, 660, SY[i] === 580 ? 0 : (SY[i] < 580 ? 22 : -22)])).join('') +
    '</g></svg>' +
    SRC.map((s, i) => card('cd-c', 240, SY[i], 336, 124,
      '<div style="display:flex;align-items:center;gap:22px">' + ico(s[0], 46, P.warm) +
      '<div class="ct" style="font-size:32px">' + s[1] + '</div></div>')).join('') +
    card('cd-s', 1264, 520, 420, 280,
      '<div style="text-align:center;padding-top:14px">' + ico('server', 78, P.accent) +
      '<div class="ct" style="margin-top:22px">One server</div>' +
      '<div class="cb">Holding everybody\'s raw data</div></div>');
  return { render(t) {
    stagger($$('.cd-c'), t, .5, .28);
    const s = $('.cd-s');
    s.style.opacity = eo(seg(t, 1.4, 2.1));
    s.style.transform = 'translateY(' + lerp(28, 0, eob(seg(t, 1.4, 2.3))).toFixed(1) + 'px)';
    for (let i = 0; i < 3; i++) drawArrow('cd-a' + i, t, 2.2 + i * .3, 3.4 + i * .3);
    $('#cd-l').style.opacity = eo(seg(t, 4.4, 5.4));
  } };
};

/* 3 ------------------------------------------------------- the model goes to the data */
S.flip = () => {
  const KID = [['phone', 'Phone'], ['cross', 'Hospital'], ['flask', 'Lab']];
  const KX = [1020, 1300, 1580], KY = [470, 600, 730];
  $('#content').innerHTML =
    '<div class="eyebrow">The flip</div>' +
    '<h1 class="h1">The model travels to the data</h1>' +
    '<p class="foot" id="fl-f" style="top:880px">The raw records never leave the place that holds them.</p>' +
    '<svg class="ov">' +
      KX.map((x, i) => arrow('fl-a' + i,
        'M652 600 C790 600 860 ' + KY[i] + ' ' + (x - 30) + ' ' + KY[i], P.accent,
        [x - 22, KY[i], 0])).join('') +
    '</svg>' +
    card('fl-s', 240, 470, 400, 260,
      '<div style="text-align:center;padding-top:10px">' + ico('server', 76, P.accent) +
      '<div class="ct" style="margin-top:20px">Global model</div></div>') +
    KID.map((k, i) => card('fl-k', KX[i], KY[i] - 62, 250, 124,
      '<div style="display:flex;align-items:center;gap:18px">' + ico(k[0], 42, P.warm) +
      '<div class="ct" style="font-size:30px">' + k[1] + '</div></div>')).join('');
  return { render(t) {
    const s = $('.fl-s');
    s.style.opacity = eo(seg(t, .3, 1.0));
    s.style.transform = 'translateY(' + lerp(26, 0, eob(seg(t, .3, 1.2))).toFixed(1) + 'px)';
    stagger($$('.fl-k'), t, 1.1, .26);
    for (let i = 0; i < 3; i++) drawArrow('fl-a' + i, t, 2.0 + i * .28, 3.0 + i * .28);
    $('#fl-f').style.opacity = eo(seg(t, 4.2, 5.2));
  } };
};

/* 4 ----------------------------------------------------------- one training round */
S.round = () => {
  const ST = [
    ['server', 'Send',    'The server sends the current model out.'],
    ['chip',   'Train',   'Each client trains it on its own data.'],
    ['share',  'Return',  'Only the updated weights travel back.'],
    ['grid',   'Average', 'The server blends them into one model.'],
  ];
  const X = [160, 580, 1000, 1420], CW = 340, CY = 400, CH = 316;
  $('#content').innerHTML =
    '<div class="eyebrow">The loop</div>' +
    '<h1 class="h1">One training round</h1>' +
    '<svg class="ov">' +
      [0, 1, 2].map((i) => arrow('rd-a' + i,
        'M' + (X[i] + CW + 14) + ' 558 H' + (X[i + 1] - 24), P.accent, [X[i + 1] - 16, 558, 0])).join('') +
      arrow('rd-lp',
        'M1590 ' + (CY + CH + 14) + ' V800 Q1590 846 1544 846 H376 Q330 846 330 800 V' + (CY + CH + 18),
        P.warm, [330, CY + CH + 10, -90]) +
    '</svg>' +
    ST.map((s, i) => card('rd-c', X[i], CY, CW, CH,
      '<div class="badge">' + (i + 1) + '</div>' + ico(s[0], 58, P.accent) +
      '<div class="ct" style="margin-top:20px">' + s[1] + '</div>' +
      '<div class="cb">' + s[2] + '</div>')).join('') +
    '<div id="rd-r" style="position:absolute;left:0;right:0;top:886px;text-align:center;font-size:32px;' +
      'font-weight:600;color:' + P.warm + '">and again, for many rounds</div>';
  return { render(t) {
    stagger($$('.rd-c'), t, .4, .62);
    for (let i = 0; i < 3; i++) drawArrow('rd-a' + i, t, 1.15 + i * .62, 1.75 + i * .62);
    drawArrow('rd-lp', t, 3.9, 6.4);
    $('#rd-r').style.opacity = eo(seg(t, 6.0, 6.9));
  } };
};

/* 5 ------------------------------------------------------------- where it runs */
S.applied = () => {
  const C = [
    ['phone', 'Phone keyboards', 'Better suggestions, and your text is never uploaded.'],
    ['cross', 'Hospital scans',  'Many sites learn together, records stay put.'],
    ['wave',  'Ocean sensors',   'Acoustic signals gathered far apart.'],
    ['gear',  'Factory floors',  'Models tuned on the machines themselves.'],
  ];
  const X = [160, 580, 1000, 1420];
  $('#content').innerHTML =
    '<div class="eyebrow">In the world</div>' +
    '<h1 class="h1">Where it already runs</h1>' +
    C.map((c, i) => card('ap-c', X[i], 420, 340, 352,
      ico(c[0], 64, i % 2 ? P.warm : P.accent) +
      '<div class="ct" style="margin-top:24px;font-size:34px">' + c[1] + '</div>' +
      '<div class="cb">' + c[2] + '</div>')).join('');
  return { render(t) { stagger($$('.ap-c'), t, .45, .52); } };
};

/* 6 ------------------------------------------------------------ what you get */
S.gains = () => {
  const C = [
    ['shield', 'Privacy by design',  'The design protects data, not a policy document.'],
    ['lock',   'No raw data leaves', 'Only what the model learned travels.'],
    ['share',  'Many partners',      'Rivals and peers can improve one model together.'],
    ['grid',   'Training spread out','Every device that holds data can help train.'],
  ];
  const X = [160, 580, 1000, 1420];
  $('#content').innerHTML =
    '<div class="eyebrow">What you get</div>' +
    '<h1 class="h1">Four things it buys you</h1>' +
    C.map((c, i) => card('gn-c', X[i], 420, 340, 352,
      ico(c[0], 64, i % 2 ? P.warm : P.accent) +
      '<div class="ct" style="margin-top:24px;font-size:34px">' + c[1] + '</div>' +
      '<div class="cb">' + c[2] + '</div>')).join('');
  return { render(t) { stagger($$('.gn-c'), t, .45, .52); } };
};

/* 7 ------------------------------------------------------------- the hard parts */
S.limits = () => {
  const C = [
    ['bars',   'Data heterogeneity', 'Every client holds a different slice of the world.'],
    ['signal', 'Communication cost', 'Every round spends bandwidth and time.'],
    ['chip',   'Device variability', 'Speed, memory and power differ enormously.'],
  ];
  const X = [160, 710, 1260];
  $('#content').innerHTML =
    '<div class="eyebrow">The honest part</div>' +
    '<h1 class="h1">What makes it hard</h1>' +
    C.map((c, i) => card('lm-c', X[i], 460, 500, 212,
      '<div style="display:flex;align-items:center;gap:20px">' + ico(c[0], 50, P.warm) +
      '<div class="ct" style="font-size:34px">' + c[1] + '</div></div>' +
      '<div class="cb" style="margin-top:20px">' + c[2] + '</div>')).join('');
  return { render(t) { stagger($$('.lm-c'), t, .5, .6); } };
};

/* 8 ---------------------------------------------------------------- who it is for */
S.who = () => {
  const C = [['flask', 'Researchers'], ['code', 'Developers'], ['bank', 'Organizations'],
             ['cap', 'Students'], ['shield', 'Regulated']];
  $('#content').innerHTML =
    '<div class="eyebrow">Who it is for</div>' +
    '<h1 class="h1">Five benches, one problem</h1>' +
    C.map((c, i) => card('wh-c', 140 + i * 328, 450, 300, 262,
      '<div style="text-align:center;padding-top:8px">' + ico(c[0], 58, i % 2 ? P.warm : P.accent) +
      '<div class="ct" style="margin-top:22px;font-size:31px">' + c[1] + '</div></div>')).join('') +
    '<p class="foot" id="wh-f" style="top:800px">Anyone whose data is sensitive, spread out, or simply too large to move.</p>';
  return { render(t) {
    stagger($$('.wh-c'), t, .4, .36);
    $('#wh-f').style.opacity = eo(seg(t, 2.6, 3.5));
  } };
};

/* 9 ------------------------------------------------------- the three parts */
S.parts = () => {
  const C = [
    ['speech', 'Language models',     'Trained together across clients, then tuned with parameter efficient methods.'],
    ['wave',   'Underwater acoustics','Distributed acoustic data and signal processing across sensors far apart.'],
    ['chip',   'Hardware aware',      'Training shaped by compute limits and by the device that runs it.'],
  ];
  const X = [160, 710, 1260];
  $('#content').innerHTML =
    '<div class="eyebrow">The platform</div>' +
    '<h1 class="h1">Three places to start</h1>' +
    C.map((c, i) => card('pt-c', X[i], 420, 500, 342,
      '<div class="badge">' + (i + 1) + '</div>' + ico(c[0], 62, i === 1 ? P.warm : P.accent) +
      '<div class="ct" style="margin-top:26px;font-size:38px">' + c[1] + '</div>' +
      '<div class="cb" style="margin-top:18px">' + c[2] + '</div>')).join('');
  return { render(t) { stagger($$('.pt-c'), t, .5, .75); } };
};

/* 10 ------------------------------------------------------------ in one line */
S.creed = () => {
  $('#content').innerHTML =
    '<div class="eyebrow">In one line</div>' +
    '<div id="cr-k" style="position:absolute;left:0;right:0;top:322px;text-align:center;font-size:36px;' +
      'letter-spacing:.02em;color:' + P.muted + '">Federated learning</div>' +
    '<div id="cr-1" style="position:absolute;left:0;right:0;top:392px;text-align:center;' +
      'font-family:\'Inter Display\',Inter,sans-serif;font-size:94px;font-weight:700;letter-spacing:-.022em;line-height:1.12">Bring the model to the data,</div>' +
    '<div id="cr-2" style="position:absolute;left:0;right:0;top:512px;text-align:center;color:' + P.accent + ';' +
      'font-family:\'Inter Display\',Inter,sans-serif;font-size:94px;font-weight:700;letter-spacing:-.022em;line-height:1.12">not the data to the model.</div>' +
    '<div id="cr-r" style="position:absolute;left:50%;top:700px;width:0;height:3px;background:' + P.warm + '"></div>';
  return { render(t) {
    const k = $('#cr-k'), a = $('#cr-1'), b = $('#cr-2'), r = $('#cr-r');
    k.style.opacity = eo(seg(t, .2, .95));
    a.style.opacity = eo(seg(t, .6, 1.45));
    a.style.transform = 'translateY(' + lerp(30, 0, eob(seg(t, .6, 1.65))).toFixed(1) + 'px)';
    b.style.opacity = eo(seg(t, 1.35, 2.2));
    b.style.transform = 'translateY(' + lerp(30, 0, eob(seg(t, 1.35, 2.4))).toFixed(1) + 'px)';
    const w = eio(seg(t, 2.3, 3.2)) * 260;
    r.style.width = w + 'px'; r.style.marginLeft = (-w / 2) + 'px';
  } };
};

/* kept, but not in SCENES: the film now ends on the one line statement */
S.start = () => {
  const C = [['eye', 'See the concept'], ['slider', 'Change a parameter'], ['code', 'Read the code']];
  const X = [200, 720, 1240], CW = 480;
  $('#content').innerHTML =
    '<div class="eyebrow">Your turn</div>' +
    '<h1 class="h1">Start here</h1>' +
    '<svg class="ov">' +
      [0, 1].map((i) => arrow('st-a' + i,
        'M' + (X[i] + CW + 10) + ' 560 H' + (X[i + 1] - 24), P.warm, [X[i + 1] - 16, 560, 0])).join('') +
    '</svg>' +
    C.map((c, i) => card('st-c', X[i], 440, CW, 240,
      '<div style="display:flex;align-items:center;gap:22px">' + ico(c[0], 50, P.accent) +
      '<div class="ct" style="font-size:34px">' + c[1] + '</div></div>')).join('') +
    '<p class="foot" id="st-f" style="top:790px;font-size:36px;color:' + P.ink + '">Open the first interactive module.</p>';
  return { render(t) {
    stagger($$('.st-c'), t, .35, .5);
    for (let i = 0; i < 2; i++) drawArrow('st-a' + i, t, 1.0 + i * .5, 1.6 + i * .5);
    $('#st-f').style.opacity = eo(seg(t, 2.6, 3.5));
  } };
};

let CUR = null;
window.__build = (id) => { CUR = S[id](); return true; };
window.__render = (t, dur, gStart, gTotal) => {
  const c = document.getElementById('content');
  c.style.opacity = Math.min(clamp01(t / __FADE__), clamp01((dur - t) / __FADE__));
  document.getElementById('zoom').style.transform = 'scale(' + (1 + __ZOOM__ * (t / dur)) + ')';
  document.getElementById('fill').style.width = (100 * (gStart + t) / gTotal) + '%';
  CUR.render(t);
};
</script></body></html>
"""


def page_html():
    html = PAGE
    for key, val in PALETTE.items():
        html = html.replace("__" + key.upper() + "__", val)
    return (html.replace("__PAL__", json.dumps(PALETTE))
                .replace("__FADE__", str(FADE))
                .replace("__ZOOM__", str(ZOOM)))


def run(page, scene_id, t, dur, g_start, g_total):
    page.evaluate("a => window.__render(a[0], a[1], a[2], a[3])", [t, dur, g_start, g_total])


def main():
    preview_only = "--preview" in sys.argv
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is not on PATH")

    global VOICE_IN
    VOICE_IN = OUT / "voice_in"
    OUT.mkdir(parents=True, exist_ok=True)
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    VOICE_IN.mkdir(parents=True, exist_ok=True)

    html_path = OUT / "stage.html"
    html_path.write_text(page_html(), encoding="utf-8")

    total = sum(s[2] for s in SCENES)
    print("total runtime: %.1f s across %d scenes" % (total, len(SCENES)))

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, chromium_sandbox=False)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(html_path.as_uri())
        page.evaluate("document.fonts.ready")

        if preview_only:
            for sid, _eye, dur, _n in SCENES:
                if sid not in DENSE:
                    continue
                page.reload()
                page.evaluate("document.fonts.ready")
                page.evaluate("id => window.__build(id)", sid)
                run(page, sid, dur - FADE - 0.1, dur, 0, total)
                page.wait_for_timeout(120)
                report = page.evaluate(OVERFLOW_PROBE)
                print(sid, json.dumps(report))
                page.screenshot(path=str(PREVIEW_DIR / ("dense_%s.png" % sid)))
            if errors:
                print("PAGE ERRORS:", errors)
            browser.close()
            return

        g_start = 0.0
        made = []
        force = "--force" in sys.argv
        for sid, _eye, dur, _n in SCENES:
            final = SCENE_DIR / ("%s.mp4" % sid)
            tmp = SCENE_DIR / ("%s.part.mp4" % sid)
            if tmp.exists():
                tmp.unlink()
            if final.exists() and not force:
                made.append(final)
                g_start += dur
                print("  scene %-8s %5.1f s  kept" % (sid, dur))
                continue
            page.reload()
            page.evaluate("document.fonts.ready")
            page.evaluate("id => window.__build(id)", sid)

            ff = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "image2pipe", "-framerate", str(FPS), "-i", "-",
                 "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                 "-pix_fmt", "yuv420p", "-r", str(FPS), str(tmp)],
                stdin=subprocess.PIPE)
            frames = int(round(dur * FPS))
            for f in range(frames):
                run(page, sid, f / FPS, dur, g_start, total)
                ff.stdin.write(page.screenshot(type="jpeg", quality=92))
            ff.stdin.close()
            code = ff.wait()
            if code != 0:
                sys.exit("ffmpeg failed on scene %s with code %d" % (sid, code))
            os.replace(tmp, final)          # renamed only on a clean exit
            made.append(final)
            g_start += dur
            print("  scene %-8s %5.1f s  ok" % (sid, dur))

        if errors:
            print("PAGE ERRORS:", errors)
        browser.close()

    listing = SCENE_DIR / "concat.txt"
    listing.write_text("".join("file '%s'\n" % p.name for p in made), encoding="utf-8")
    mute = OUT / "picture.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(mute)],
                   cwd=str(SCENE_DIR), check=True)

    if "--silent" in sys.argv:
        os.replace(mute, FINAL)
    else:
        voice = build_voice(total)
        tmp = OUT / "final.part.mp4"
        code = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                               "-i", str(mute), "-i", str(voice),
                               "-map", "0:v", "-map", "1:a",
                               "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                               "-shortest", str(tmp)]).returncode
        if code != 0:
            sys.exit("the mux failed with code %d" % code)
        os.replace(tmp, FINAL)          # renamed only on a clean exit
        mute.unlink(missing_ok=True)
    print("wrote", FINAL)

    if "--speeds" in sys.argv:
        for mult in (1.5, 2.0):
            tag = ("%g" % mult).replace(".", "p")
            fast = OUT / ("federated_learning_intro_%sx.mp4" % ("%g" % mult))
            tmp = OUT / ("speed_%s.part.mp4" % tag)
            has_audio = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                 "stream=index", "-of", "csv=p=0", str(FINAL)],
                capture_output=True, text=True).stdout.strip() != ""
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(FINAL),
                   "-filter:v", "setpts=PTS/%s" % mult, "-r", str(FPS),
                   "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
            if has_audio:
                cmd += ["-filter:a", "atempo=%s" % mult, "-c:a", "aac", "-b:a", "160k"]
            else:
                cmd += ["-an"]
            cmd += [str(tmp)]
            if subprocess.run(cmd).returncode != 0:
                sys.exit("the %gx copy failed" % mult)
            os.replace(tmp, fast)          # renamed only on a clean exit
            print("wrote", fast)

    script = OUT / "narration.txt"
    lines = ["Federated learning explainer, narration", ""]
    at = 0.0
    for sid, _eye, dur, nar in SCENES:
        lines.append("%5.1f s  %-8s  %s" % (at, sid, nar))
        at += dur
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", script)


OVERFLOW_PROBE = """() => {
  const st = document.getElementById('stage').getBoundingClientRect();
  const bad = [];
  const inkBox = (el) => {
    // the painted box: the text it actually draws, when it draws text directly
    const r = document.createRange();
    let box = null;
    for (const n of el.childNodes) {
      if (n.nodeType !== 3 || !n.textContent.trim()) continue;
      r.selectNodeContents(n);
      for (const q of r.getClientRects()) {
        box = box ? { left: Math.min(box.left, q.left), top: Math.min(box.top, q.top),
                      right: Math.max(box.right, q.right), bottom: Math.max(box.bottom, q.bottom) }
                  : { left: q.left, top: q.top, right: q.right, bottom: q.bottom };
      }
    }
    return box || el.getBoundingClientRect();
  };
  for (const el of document.querySelectorAll('#content *')) {
    if (el.tagName === 'svg' || el.ownerSVGElement) continue;
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) continue;
    const cs = getComputedStyle(el);
    const hides = cs.overflow !== 'visible';
    const clipped = hides && (el.scrollHeight > el.clientHeight + 2 || el.scrollWidth > el.clientWidth + 2);
    const b = inkBox(el);
    const outside = b.left < st.left - 1 || b.top < st.top - 1 ||
                    b.right > st.right + 1 || b.bottom > st.bottom - 6;
    if (clipped || outside) bad.push({
      tag: el.tagName, cls: String(el.className || ''),
      text: (el.textContent || '').slice(0, 30),
      x: Math.round(b.left - st.left), y: Math.round(b.top - st.top),
      w: Math.round(b.right - b.left), h: Math.round(b.bottom - b.top),
      clipped: clipped, outside: outside });
  }
  return bad;
}"""


if __name__ == "__main__":
    main()
