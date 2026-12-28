"""Acoustic models for front-end time-frequency ASR experiments.

Includes:
- CNNBiLSTMCTC: 2D-CNN subsampling (configurable time strides for 2x2 confound control) + BiLSTM + CTC
- SmallConformerCTC: 2D-CNN subsampling + torchaudio Conformer encoder + CTC
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio


def _conv_out_len(length: torch.Tensor | int, stride: int) -> torch.Tensor | int:
    # With kernel_size=3, padding=1: floor((L + 2 - 3) / s) + 1 = floor((L - 1) / s) + 1
    return (length - 1) // stride + 1


class CNNBiLSTMCTC(nn.Module):
    """2D-CNN subsampling + BiLSTM + linear CTC head."""

    def __init__(
        self,
        in_feats: int,
        vocab_size: int,
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.2,
        time_strides: tuple[int, int] = (2, 2),
    ) -> None:
        super().__init__()
        self.t_stride1, self.t_stride2 = time_strides
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=(2, self.t_stride1), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=(2, self.t_stride2), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        # Frequency dim is always strided by (2, 2)
        f1 = _conv_out_len(in_feats, 2)
        f2 = _conv_out_len(f1, 2)
        conv_out_feats = 64 * int(f2)
        self.rnn = nn.LSTM(
            input_size=conv_out_feats,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, feats: torch.Tensor, feat_lengths: torch.Tensor):
        """
        Args:
            feats: (B, n_feats, T)
            feat_lengths: (B,)
        Returns:
            log_probs: (T', B, vocab_size) for nn.CTCLoss
            out_lengths: (B,)
        """
        x = feats.unsqueeze(1)  # (B, 1, F, T)
        x = self.conv(x)        # (B, 64, F', T')
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        x, _ = self.rnn(x)
        logits = self.classifier(x)
        log_probs = torch.log_softmax(logits, dim=-1).permute(1, 0, 2)

        out_lengths = _conv_out_len(_conv_out_len(feat_lengths, self.t_stride1), self.t_stride2)
        out_lengths = torch.clamp(out_lengths, min=1, max=t)
        return log_probs, out_lengths


class SmallConformerCTC(nn.Module):
    """2D-CNN subsampling + Conformer encoder + linear CTC head."""

    def __init__(
        self,
        in_feats: int,
        vocab_size: int,
        input_dim: int = 256,
        num_heads: int = 4,
        ffn_dim: int = 512,
        num_layers: int = 6,
        depthwise_conv_kernel_size: int = 15,
        dropout: float = 0.1,
        time_strides: tuple[int, int] = (2, 2),
    ) -> None:
        super().__init__()
        self.t_stride1, self.t_stride2 = time_strides
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=(2, self.t_stride1), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=(2, self.t_stride2), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        f1 = _conv_out_len(in_feats, 2)
        f2 = _conv_out_len(f1, 2)
        self.proj = nn.Linear(64 * int(f2), input_dim)
        self.conformer = torchaudio.models.Conformer(
            input_dim=input_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=depthwise_conv_kernel_size,
            dropout=dropout,
        )
        self.classifier = nn.Linear(input_dim, vocab_size)

    def forward(self, feats: torch.Tensor, feat_lengths: torch.Tensor):
        x = feats.unsqueeze(1)
        x = self.conv(x)
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        x = self.proj(x)
        out_lengths = _conv_out_len(_conv_out_len(feat_lengths, self.t_stride1), self.t_stride2)
        out_lengths = torch.clamp(out_lengths, min=1, max=t)
        x, out_lengths = self.conformer(x, out_lengths)
        logits = self.classifier(x)
        log_probs = torch.log_softmax(logits, dim=-1).permute(1, 0, 2)
        return log_probs, out_lengths
