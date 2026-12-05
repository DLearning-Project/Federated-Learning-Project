"""Phase 3 model: PANN MobileNetV2 (AudioSet-pretrained) with a vessel / no-vessel head.

Input: (batch, 96000) float32 waveform, 3 s at 32 kHz, full scale 1.0.
Output: (batch,) logits; sigmoid(logit) is the vessel score.

The model first scales every window to RMS -25 dBFS (normalize_rms), so
absolute loudness cannot be used: on QiandaoEar22 loudness alone separates the
classes (results/runs/20261112-192741_level_check), and at the lake the AS-1
and its recorder have a different gain.

Checkpoint facts (source, licenses, hashes, verified front end): pretrained.json.

The original head is fc1 (1280 -> 1024, ReLU) then fc_audioset (1024 -> 527,
sigmoid). VesselDetector keeps fc1, removes fc_audioset and adds
head = Linear(1024 -> 1) after dropout(p=0.5).

Shape check on real clips and the GPU:  .venv/Scripts/python.exe model.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.augmentation import SpecAugmentation
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

HERE = Path(__file__).resolve().parent
_INFO = json.loads((HERE / "pretrained.json").read_text(encoding="utf-8"))
PRETRAINED = HERE / _INFO["checkpoint"]["file"]
PRETRAINED_SHA256 = _INFO["checkpoint"]["sha256"]
FRONT_END = {k: _INFO["front_end"][k] for k in ("sample_rate", "window_size", "hop_size", "mel_bins", "fmin", "fmax")}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pretrained_state(path: Path = PRETRAINED, expected_sha256: str = PRETRAINED_SHA256) -> dict:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 of {path} is {actual}, expected {expected_sha256}")
    return torch.load(path, map_location="cpu", weights_only=True)["model"]


# -----------------------------------------------------------------------------
# Copied from https://github.com/qiuqiangkong/audioset_tagging_cnn, pytorch/models.py
# (init_layer, init_bn, InvertedResidual, MobileNetV2), under this license:
#
#   The MIT License
#   Copyright (c) 2018-2020 Qiuqiang Kong
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
#
# Changes from the original: mixup removed from forward (not used here); the
# forward is split so embed() returns the fc1 output; a spec_augment switch;
# the STFT / log-Mel front end runs in float32 even under autocast; formatting.
# -----------------------------------------------------------------------------

def init_layer(layer):
    """Initialize a Linear or Convolutional layer."""
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, "bias"):
        if layer.bias is not None:
            layer.bias.data.fill_(0.)


def init_bn(bn):
    """Initialize a Batchnorm layer."""
    bn.bias.data.fill_(0.)
    bn.weight.data.fill_(1.)


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = round(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        if expand_ratio == 1:
            _layers = [
                nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=False),
                nn.AvgPool2d(stride),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            ]
            _layers = nn.Sequential(*_layers)
            init_layer(_layers[0])
            init_bn(_layers[2])
            init_layer(_layers[4])
            init_bn(_layers[5])
            self.conv = _layers
        else:
            _layers = [
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=False),
                nn.AvgPool2d(stride),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            ]
            _layers = nn.Sequential(*_layers)
            init_layer(_layers[0])
            init_bn(_layers[1])
            init_layer(_layers[3])
            init_bn(_layers[5])
            init_layer(_layers[7])
            init_bn(_layers[8])
            self.conv = _layers

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(self, sample_rate, window_size, hop_size, mel_bins, fmin, fmax, classes_num):
        super().__init__()

        window = "hann"
        center = True
        pad_mode = "reflect"
        ref = 1.0
        amin = 1e-10
        top_db = None

        # Spectrogram extractor
        self.spectrogram_extractor = Spectrogram(n_fft=window_size, hop_length=hop_size,
            win_length=window_size, window=window, center=center, pad_mode=pad_mode,
            freeze_parameters=True)

        # Logmel feature extractor
        self.logmel_extractor = LogmelFilterBank(sr=sample_rate, n_fft=window_size,
            n_mels=mel_bins, fmin=fmin, fmax=fmax, ref=ref, amin=amin, top_db=top_db,
            freeze_parameters=True)

        # Spec augmenter
        self.spec_augmenter = SpecAugmentation(time_drop_width=64, time_stripes_num=2,
            freq_drop_width=8, freq_stripes_num=2)
        self.spec_augment = True

        self.bn0 = nn.BatchNorm2d(64)

        width_mult = 1.
        block = InvertedResidual
        input_channel = 32
        last_channel = 1280
        interverted_residual_setting = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 2],
            [6, 160, 3, 1],
            [6, 320, 1, 1],
        ]

        def conv_bn(inp, oup, stride):
            _layers = [
                nn.Conv2d(inp, oup, 3, 1, 1, bias=False),
                nn.AvgPool2d(stride),
                nn.BatchNorm2d(oup),
                nn.ReLU6(inplace=True),
            ]
            _layers = nn.Sequential(*_layers)
            init_layer(_layers[0])
            init_bn(_layers[2])
            return _layers

        def conv_1x1_bn(inp, oup):
            _layers = nn.Sequential(
                nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU6(inplace=True),
            )
            init_layer(_layers[0])
            init_bn(_layers[1])
            return _layers

        # building first layer
        input_channel = int(input_channel * width_mult)
        self.last_channel = int(last_channel * width_mult) if width_mult > 1.0 else last_channel
        self.features = [conv_bn(1, input_channel, 2)]
        # building inverted residual blocks
        for t, c, n, s in interverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                if i == 0:
                    self.features.append(block(input_channel, output_channel, s, expand_ratio=t))
                else:
                    self.features.append(block(input_channel, output_channel, 1, expand_ratio=t))
                input_channel = output_channel
        # building last several layers
        self.features.append(conv_1x1_bn(input_channel, self.last_channel))
        # make it nn.Sequential
        self.features = nn.Sequential(*self.features)

        self.fc1 = nn.Linear(1280, 1024, bias=True)
        self.fc_audioset = nn.Linear(1024, classes_num, bias=True)

        self.init_weight()

    def init_weight(self):
        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_audioset)

    def embed(self, input):
        """Input: (batch_size, data_length). Output: (batch_size, 1024), after fc1 + ReLU."""
        # Front end always in float32: squared amplitudes of quiet audio underflow in float16.
        with torch.autocast(device_type=input.device.type, enabled=False):
            x = self.spectrogram_extractor(input.float())   # (batch_size, 1, time_steps, freq_bins)
            x = self.logmel_extractor(x)                    # (batch_size, 1, time_steps, mel_bins)

        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        if self.training and self.spec_augment:
            x = self.spec_augmenter(x)

        x = self.features(x)
        x = torch.mean(x, dim=3)

        (x1, _) = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        return F.relu_(self.fc1(x))

    def forward(self, input):
        x = self.embed(input)
        embedding = F.dropout(x, p=0.5, training=self.training)
        clipwise_output = torch.sigmoid(self.fc_audioset(x))
        return {"clipwise_output": clipwise_output, "embedding": embedding}

# ----------------------------- end of copied code -----------------------------


TRAINABLE_MODES = ("head", "all")

# Every 3 s window is scaled to this RMS level before the front end, so the model
# cannot use absolute loudness (which depends on hydrophone, recorder and gain).
TARGET_DBFS = -25.0
SILENCE_FLOOR_DBFS = -120.0


def normalize_rms(x: torch.Tensor, target_dbfs: float = TARGET_DBFS) -> torch.Tensor:
    """Scale each row of (batch, samples) to the target RMS level in dBFS (float32)."""
    x = x.float()
    power = x.pow(2).mean(dim=-1, keepdim=True).clamp_min(10 ** (SILENCE_FLOOR_DBFS / 10))
    return x * torch.sqrt(10 ** (target_dbfs / 10) / power)


class VesselDetector(nn.Module):
    """MobileNetV2 backbone (fc_audioset removed) + dropout(0.5) + Linear(1024 -> outputs).

    outputs=1 (stage 1): one logit per clip, shape (batch,). outputs>1 (stage 2):
    one independent yes/no logit per output, shape (batch, outputs)."""

    def __init__(self, spec_augment: bool = True, dropout: float = 0.5, normalize: bool = True,
                 outputs: int = 1):
        super().__init__()
        self.outputs = outputs
        self.normalize = normalize
        self.backbone = MobileNetV2(**FRONT_END, classes_num=527)
        del self.backbone.fc_audioset
        self.backbone.spec_augment = spec_augment
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(1024, outputs)
        init_layer(self.head)
        self.trainable = "all"

    @classmethod
    def from_pretrained(cls, path: Path = PRETRAINED, **kwargs) -> "VesselDetector":
        det = cls(**kwargs)
        state = {k: v for k, v in load_pretrained_state(path).items() if not k.startswith("fc_audioset.")}
        det.backbone.load_state_dict(state, strict=True)
        return det

    def set_trainable(self, mode: str) -> None:
        """'head': train only the new head, backbone frozen with fixed BatchNorm statistics.
        'all': train everything except the fixed STFT / log-Mel front end."""
        if mode not in TRAINABLE_MODES:
            raise ValueError(f"mode must be one of {TRAINABLE_MODES}, got {mode!r}")
        self.trainable = mode
        fixed = ("spectrogram_extractor.", "logmel_extractor.")
        for name, p in self.backbone.named_parameters():
            p.requires_grad = mode == "all" and not name.startswith(fixed)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.trainable == "head":
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = normalize_rms(x)
        logits = self.head(self.dropout(self.backbone.embed(x)))
        return logits.squeeze(-1) if self.outputs == 1 else logits


def describe(outputs: int = 1) -> dict:
    """Model fields for run records."""
    return {
        "implementation": "PANN MobileNetV2 copied from qiuqiangkong/audioset_tagging_cnn pytorch/models.py (MIT)",
        "checkpoint_url": _INFO["checkpoint"]["url"],
        "checkpoint_license": _INFO["checkpoint"]["license"],
        "checkpoint_sha256": PRETRAINED_SHA256,
        "front_end": FRONT_END,
        "input_normalization": f"each window scaled to RMS {TARGET_DBFS} dBFS inside the model "
                               f"(power floor {SILENCE_FLOOR_DBFS} dBFS), so absolute loudness is removed",
        "head": f"fc1 (pretrained, 1280->1024, ReLU) -> dropout 0.5 -> Linear(1024->{outputs}), "
                + ("logit" if outputs == 1 else "one independent logit per output"),
        "removed": "fc_audioset (1024->527)",
        "fixed_layers": "STFT and log-Mel front end (never trained)",
    }


def main() -> int:
    """Shape check on 4 real validation clips (2 per class)."""
    import numpy as np

    import dataset

    cache = dataset.build_cache(dataset.MANIFEST, dataset.DATA_ROOT, dataset.CACHE_DIR, "val")
    labels = np.load(cache["labels"])
    idx = np.concatenate([np.flatnonzero(labels == 0)[:2], np.flatnonzero(labels == 1)[:2]])
    ds = dataset.WaveformDataset(cache)
    x = torch.stack([ds[int(i)][0] for i in idx])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    det = VesselDetector.from_pretrained().to(device).eval()
    with torch.no_grad():
        spec = det.backbone.logmel_extractor(det.backbone.spectrogram_extractor(x.to(device)))
        emb = det.backbone.embed(x.to(device))
        logits = det(x.to(device))
    print(f"device {device}; input {tuple(x.shape)}; log-Mel {tuple(spec.shape)}; "
          f"embedding {tuple(emb.shape)}; logits {tuple(logits.shape)}; labels {labels[idx].tolist()}")
    print(f"trainable parameters: {sum(p.numel() for p in det.parameters() if p.requires_grad):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
