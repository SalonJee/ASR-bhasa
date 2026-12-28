"""Unit tests for the configurable spectral front-end."""

import torch

from src.frontend import FrontendConfig, SpectralFrontend, benchmark_frontend


def test_log_mel_output_shape():
    cfg = FrontendConfig(
        sample_rate=16000,
        win_length_ms=25.0,
        hop_length_ms=10.0,
        n_mels=80,
        feature_type="log_mel",
    )
    fe = SpectralFrontend(cfg)
    wave = torch.randn(2, 16000)  # 1 second, batch=2
    out = fe(wave)
    assert out.shape[0] == 2
    assert out.shape[1] == 80
    assert out.shape[2] == 101  # 16000 / 160 + 1


def test_mfcc_output_shape():
    cfg = FrontendConfig(
        sample_rate=16000,
        win_length_ms=25.0,
        hop_length_ms=10.0,
        n_mels=80,
        n_mfcc=40,
        feature_type="mfcc",
    )
    fe = SpectralFrontend(cfg)
    wave = torch.randn(1, 16000)
    out = fe(wave)
    assert out.shape[0] == 1
    assert out.shape[1] == 40


def test_exact_n_fft_no_zero_padding():
    cfg = FrontendConfig(sample_rate=16000, win_length_ms=25.0, n_fft="exact")
    assert cfg.win_length_samples == 400
    assert cfg.resolved_n_fft == 400


def test_rectangular_window_and_freq_resolution():
    cfg = FrontendConfig(win_length_ms=50.0, window_type="rectangular")
    assert cfg.freq_resolution_hz == 20.0
    fe = SpectralFrontend(cfg)
    out = fe(torch.randn(1, 16000))
    assert out.ndim == 3


def test_benchmark_frontend_runs():
    cfg = FrontendConfig()
    sec_per_hr = benchmark_frontend(cfg, audio_seconds=1.0)
    assert sec_per_hr > 0.0


def test_log_mel_vq_output_shape():
    cfg = FrontendConfig(n_mels=80, feature_type="log_mel_vq")
    fe = SpectralFrontend(cfg)
    out = fe(torch.randn(2, 16000))
    assert out.shape[0] == 2
    assert out.shape[1] == 82
    assert torch.isfinite(out).all()


def test_dual_log_mel_output_shape():
    cfg = FrontendConfig(n_mels=80, feature_type="dual_log_mel", dual_short_ms=15.0, dual_long_ms=50.0)
    fe = SpectralFrontend(cfg)
    out = fe(torch.randn(2, 16000))
    assert out.shape[0] == 2
    assert out.shape[1] == 160
    assert torch.isfinite(out).all()


def test_models_with_custom_strides():
    from src.model import CNNBiLSTMCTC, SmallConformerCTC

    feats = torch.randn(2, 160, 200)
    lengths = torch.tensor([200, 150])

    cnn = CNNBiLSTMCTC(in_feats=160, vocab_size=82, time_strides=(2, 4))
    lp, out_l = cnn(feats, lengths)
    assert lp.shape[1] == 2 and lp.shape[2] == 82
    assert (out_l <= lp.shape[0]).all()

    conf = SmallConformerCTC(in_feats=160, vocab_size=82, time_strides=(2, 2))
    lp2, out_l2 = conf(feats, lengths)
    assert lp2.shape[1] == 2 and lp2.shape[2] == 82
    assert (out_l2 <= lp2.shape[0]).all()


def test_four_way_stop_confusion():
    from src.stop_contrast import four_way_stop_confusion

    res = four_way_stop_confusion(["छघरभ"], ["चगरब"])
    assert res["key_pairs"]["छ->च"] == 1
    assert res["key_pairs"]["घ->ग"] == 1
    assert res["key_pairs"]["भ->ब"] == 1
    assert res["totals"]["breathy_vd"] == 2
    assert res["totals"]["asp_vl"] == 1
