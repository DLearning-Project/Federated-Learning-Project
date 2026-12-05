"""Tests for model.py: pretrained loading, new head, output shape, freezing."""
import pytest
import torch

import model

needs_ckpt = pytest.mark.skipif(not model.PRETRAINED.exists(), reason="pretrained checkpoint not downloaded")

N = 96_000


@pytest.fixture(scope="module")
def pretrained_state():
    return model.load_pretrained_state()


@needs_ckpt
def test_pretrained_file_matches_recorded_sha256():
    assert model.sha256_file(model.PRETRAINED) == model.PRETRAINED_SHA256


@needs_ckpt
def test_backbone_loads_checkpoint_with_no_missing_or_extra_keys(pretrained_state):
    net = model.MobileNetV2(**model.FRONT_END, classes_num=527)
    result = net.load_state_dict(pretrained_state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys


@needs_ckpt
def test_detector_keeps_pretrained_weights_and_replaces_last_layer(pretrained_state):
    det = model.VesselDetector.from_pretrained()
    torch.testing.assert_close(det.backbone.fc1.weight, pretrained_state["fc1.weight"])
    torch.testing.assert_close(det.backbone.features[3].conv[0].weight,
                               pretrained_state["features.3.conv.0.weight"])
    assert det.head.out_features == 1 and det.head.in_features == 1024
    assert not hasattr(det.backbone, "fc_audioset")


def test_detector_outputs_one_logit_per_clip():
    det = model.VesselDetector().eval()
    with torch.no_grad():
        y = det(torch.randn(3, N) * 0.01)
    assert y.shape == (3,) and y.dtype == torch.float32


def test_eval_mode_is_deterministic():
    det = model.VesselDetector().eval()
    x = torch.randn(2, N) * 0.01
    with torch.no_grad():
        torch.testing.assert_close(det(x), det(x))


def test_head_only_trains_only_the_head_and_freezes_batchnorm():
    det = model.VesselDetector()
    det.set_trainable("head")
    det.train()
    trainable = {n for n, p in det.named_parameters() if p.requires_grad}
    assert trainable == {"head.weight", "head.bias"}
    assert not det.backbone.training  # BN running stats stay pretrained
    assert det.training


def test_all_mode_trains_everything_except_fixed_front_end():
    det = model.VesselDetector()
    det.set_trainable("all")
    det.train()
    frozen = {n for n, p in det.named_parameters() if not p.requires_grad}
    assert frozen and all(n.startswith(("backbone.spectrogram_extractor", "backbone.logmel_extractor"))
                          for n in frozen)
    assert det.backbone.training


@needs_ckpt
def test_output_does_not_depend_on_input_loudness():
    # Pretrained weights: a randomly initialized net saturates and is constant anyway.
    det = model.VesselDetector.from_pretrained().eval()
    torch.nn.init.normal_(det.head.weight)
    x = torch.randn(2, N) * 0.01
    with torch.no_grad():
        ref = det(x)
        assert not torch.allclose(det.backbone.embed(x * 0.01), det.backbone.embed(x), atol=1e-3)
        for gain in (0.01, 10.0):
            torch.testing.assert_close(det(x * gain), ref, rtol=1e-4, atol=1e-4)


def test_normalize_sets_each_window_to_target_level():
    x = torch.stack([torch.randn(N) * 1e-4, torch.randn(N) * 0.3])
    y = model.normalize_rms(x, model.TARGET_DBFS)
    level = 10 * torch.log10(y.pow(2).mean(dim=1))
    torch.testing.assert_close(level, torch.full((2,), float(model.TARGET_DBFS)), atol=1e-3, rtol=0)


def test_normalize_leaves_silence_finite():
    assert torch.isfinite(model.normalize_rms(torch.zeros(1, N), model.TARGET_DBFS)).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_front_end_stays_float32_under_autocast(dtype):
    """Quiet underwater audio: squared amplitudes of 1e-5 underflow in float16."""
    det = model.VesselDetector().eval()
    x = torch.randn(2, N) * 1e-5
    captured = {}
    det.backbone.bn0.register_forward_pre_hook(lambda m, inp: captured.setdefault("logmel", inp[0]))
    with torch.no_grad(), torch.autocast("cpu", dtype=dtype):
        det(x)
    logmel = captured["logmel"]
    assert logmel.dtype == torch.float32
    assert torch.isfinite(logmel).all()
    # amin = 1e-10 puts the floor at -100 dB; quiet audio must stay above it
    assert (logmel <= -99.9).float().mean() < 0.01


def test_set_trainable_rejects_unknown_mode():
    with pytest.raises(ValueError):
        model.VesselDetector().set_trainable("half")


def test_detector_with_two_outputs_gives_two_logits_per_clip():
    det = model.VesselDetector(outputs=2).eval()
    with torch.no_grad():
        y = det(torch.randn(3, N) * 0.01)
    assert y.shape == (3, 2) and det.head.out_features == 2
    assert "Linear(1024->2)" in model.describe(outputs=2)["head"]
