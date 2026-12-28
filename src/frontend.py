"""Configurable STFT / log-mel / MFCC front-end for ASR experiments."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import torch
import torchaudio


def _next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


@dataclass
class FrontendConfig:
    sample_rate: int = 16000
    win_length_ms: float = 25.0
    hop_length_ms: float = 10.0
    n_fft: int | Literal["exact"] | None = None
    window_type: Literal["hann", "rectangular"] = "hann"
    feature_type: Literal["log_mel", "mfcc", "log_mel_vq", "dual_log_mel"] = "log_mel"
    n_mels: int = 80
    n_mfcc: int = 40
    f_min: float = 0.0
    f_max: float | None = None
    normalize: bool = False
    dual_short_ms: float = 15.0
    dual_long_ms: float = 50.0

    @property
    def win_length_samples(self) -> int:
        return int(round(self.sample_rate * self.win_length_ms / 1000.0))

    @property
    def hop_length_samples(self) -> int:
        return int(round(self.sample_rate * self.hop_length_ms / 1000.0))

    @property
    def resolved_n_fft(self) -> int:
        if self.n_fft == "exact":
            return self.win_length_samples
        if isinstance(self.n_fft, int):
            return self.n_fft
        return _next_power_of_two(self.win_length_samples)

    @property
    def freq_resolution_hz(self) -> float:
        """Theoretical frequency resolution Δω = 1 / p (in Hz)."""
        return 1000.0 / self.win_length_ms


    @property
    def n_features(self) -> int:
        if self.feature_type == "log_mel":
            return self.n_mels
        if self.feature_type == "log_mel_vq":
            return self.n_mels + 2
        if self.feature_type == "dual_log_mel":
            return self.n_mels * 2
        return self.n_mfcc


class SpectralFrontend(torch.nn.Module):
    """Extracts log-mel, dual-resolution log-mel, log-mel+VQ, or MFCC features."""

    def __init__(self, cfg: FrontendConfig) -> None:
        super().__init__()
        self.cfg = cfg
        win_len = cfg.win_length_samples
        hop_len = cfg.hop_length_samples
        n_fft = cfg.resolved_n_fft
        f_max = cfg.f_max if cfg.f_max is not None else cfg.sample_rate / 2.0

        window_fn = (
            torch.hann_window if cfg.window_type == "hann" else torch.ones
        )

        self.spectrogram = None
        self.mel_spec = None
        self.mel_spec_short = None
        self.mel_spec_long = None
        self.mfcc = None

        if cfg.feature_type in ("log_mel", "log_mel_vq"):
            self.mel_spec = torchaudio.transforms.MelSpectrogram(
                sample_rate=cfg.sample_rate,
                n_fft=n_fft,
                win_length=win_len,
                hop_length=hop_len,
                f_min=cfg.f_min,
                f_max=f_max,
                n_mels=cfg.n_mels,
                window_fn=window_fn,
                power=2.0,
            )
            if cfg.feature_type == "log_mel_vq":
                self.spectrogram = torchaudio.transforms.Spectrogram(
                    n_fft=n_fft,
                    win_length=win_len,
                    hop_length=hop_len,
                    window_fn=window_fn,
                    power=2.0,
                )
                freqs = torch.linspace(0.0, cfg.sample_rate / 2.0, n_fft // 2 + 1)
                self.register_buffer("h1_mask", (freqs >= 80.0) & (freqs <= 250.0))
                self.register_buffer("h2_mask", (freqs >= 250.0) & (freqs <= 500.0))
        elif cfg.feature_type == "dual_log_mel":
            short_win = int(round(cfg.sample_rate * cfg.dual_short_ms / 1000.0))
            long_win = int(round(cfg.sample_rate * cfg.dual_long_ms / 1000.0))
            short_fft = _next_power_of_two(short_win)
            long_fft = _next_power_of_two(long_win)
            self.mel_spec_short = torchaudio.transforms.MelSpectrogram(
                sample_rate=cfg.sample_rate,
                n_fft=short_fft,
                win_length=short_win,
                hop_length=hop_len,
                f_min=cfg.f_min,
                f_max=f_max,
                n_mels=cfg.n_mels,
                window_fn=window_fn,
                power=2.0,
            )
            self.mel_spec_long = torchaudio.transforms.MelSpectrogram(
                sample_rate=cfg.sample_rate,
                n_fft=long_fft,
                win_length=long_win,
                hop_length=hop_len,
                f_min=cfg.f_min,
                f_max=f_max,
                n_mels=cfg.n_mels,
                window_fn=window_fn,
                power=2.0,
            )
        elif cfg.feature_type == "mfcc":
            self.mfcc = torchaudio.transforms.MFCC(
                sample_rate=cfg.sample_rate,
                n_mfcc=cfg.n_mfcc,
                melkwargs={
                    "n_fft": n_fft,
                    "win_length": win_len,
                    "hop_length": hop_len,
                    "f_min": cfg.f_min,
                    "f_max": f_max,
                    "n_mels": cfg.n_mels,
                    "window_fn": window_fn,
                    "power": 2.0,
                },
            )
        else:
            raise ValueError(f"Unsupported feature_type: {cfg.feature_type}")

    def _voice_quality_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Computes 2 FFT-derived voice-quality proxies per frame:
        1) Spectral tilt proxy (H1-H2 band log-energy ratio: 80-250 Hz vs 250-500 Hz)
        2) Log spectral flatness (inverse proxy for harmonics-to-noise ratio / HNR)
        """
        assert self.spectrogram is not None
        power = torch.clamp(self.spectrogram(waveform), min=1e-10)
        h1_energy = power[..., self.h1_mask, :].mean(dim=-2, keepdim=True)
        h2_energy = power[..., self.h2_mask, :].mean(dim=-2, keepdim=True)
        h1_h2 = torch.log(h1_energy) - torch.log(h2_energy)

        # Spectral flatness = geometric_mean / arithmetic_mean -> log domain
        log_flatness = torch.log(power).mean(dim=-2, keepdim=True) - torch.log(
            power.mean(dim=-2, keepdim=True)
        )
        return torch.cat([h1_h2, log_flatness], dim=-2)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: Tensor of shape (..., num_samples)
        Returns:
            features: Tensor of shape (..., n_feats, num_frames)
        """
        if self.mel_spec_short is not None and self.mel_spec_long is not None:
            m_short = torch.log(torch.clamp(self.mel_spec_short(waveform), min=1e-10))
            m_long = torch.log(torch.clamp(self.mel_spec_long(waveform), min=1e-10))
            t_min = min(m_short.shape[-1], m_long.shape[-1])
            feats = torch.cat([m_short[..., :t_min], m_long[..., :t_min]], dim=-2)
        elif self.mel_spec is not None:
            mel = self.mel_spec(waveform)
            feats = torch.log(torch.clamp(mel, min=1e-10))
            if self.cfg.feature_type == "log_mel_vq":
                vq = self._voice_quality_features(waveform)
                feats = torch.cat([feats, vq], dim=-2)
        else:
            assert self.mfcc is not None
            feats = self.mfcc(waveform)

        if self.cfg.normalize:
            mean = feats.mean(dim=-1, keepdim=True)
            std = feats.std(dim=-1, keepdim=True).clamp(min=1e-5)
            feats = (feats - mean) / std
        return feats


def benchmark_frontend(cfg: FrontendConfig, audio_seconds: float = 10.0) -> float:
    """Returns estimated feature-extraction time (seconds) per hour of audio."""
    frontend = SpectralFrontend(cfg)
    num_samples = int(cfg.sample_rate * audio_seconds)
    dummy_wave = torch.randn(1, num_samples)
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = frontend(dummy_wave)
    elapsed = time.perf_counter() - t0
    return elapsed * (3600.0 / audio_seconds)
