"""Dataset loader and speaker-disjoint split builder for OpenSLR 54 Nepali."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset


class CharVocab:
    """Character-level vocabulary with CTC blank at index 0."""

    def __init__(self, chars: List[str]) -> None:
        self.blank_id = 0
        self.idx_to_char = ["<blank>"] + sorted(set(chars))
        self.char_to_idx = {c: i for i, c in enumerate(self.idx_to_char)}

    def encode(self, text: str) -> List[int]:
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def decode(self, ids: List[int]) -> str:
        """Greedy CTC collapse: merge repeats and drop blank (0)."""
        out: List[str] = []
        prev = None
        for i in ids:
            if i != self.blank_id and i != prev:
                out.append(self.idx_to_char[i])
            prev = i
        return "".join(out)

    def __len__(self) -> int:
        return len(self.idx_to_char)


def load_oslr54_manifest(
    root: str | Path,
) -> List[Tuple[Path, str, str]]:
    """Returns list of (audio_path, speaker_id, text) for all present audio files."""
    root = Path(root)
    tsv_path = root / "utt_spk_text.tsv"
    data_dir = root / "data"
    entries: List[Tuple[Path, str, str]] = []

    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            utt_id, spk_id, text = parts[0], parts[1], parts[2].strip()
            audio_path = data_dir / utt_id[:2] / f"{utt_id}.flac"
            if audio_path.exists() and text:
                entries.append((audio_path, spk_id, text))
    return entries


def speaker_disjoint_split(
    entries: List[Tuple[Path, str, str]],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, str, str]], List[Tuple[Path, str, str]], List[Tuple[Path, str, str]]]:
    """Splits entries into train/val/test with no speaker overlap."""
    speakers = sorted({spk for _, spk, _ in entries})
    rng = random.Random(seed)
    rng.shuffle(speakers)

    n_test = max(1, int(len(speakers) * test_ratio))
    n_val = max(1, int(len(speakers) * val_ratio))

    test_spks = set(speakers[:n_test])
    val_spks = set(speakers[n_test : n_test + n_val])

    train, val, test = [], [], []
    for item in entries:
        _, spk, _ = item
        if spk in test_spks:
            test.append(item)
        elif spk in val_spks:
            val.append(item)
        else:
            train.append(item)
    return train, val, test


class NepaliASRDataset(Dataset):
    """Loads waveforms (resampled to target_sr) and encoded character targets."""

    def __init__(
        self,
        entries: List[Tuple[Path, str, str]],
        vocab: CharVocab,
        target_sr: int = 16000,
    ) -> None:
        self.entries = entries
        self.vocab = vocab
        self.target_sr = target_sr

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        audio_path, _, text = self.entries[idx]
        data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T)  # (channels, samples)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)
        target = torch.tensor(self.vocab.encode(text), dtype=torch.long)
        return waveform.squeeze(0), target, text


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, str]]):
    """Pads waveforms and targets for a batch."""
    waves, targets, texts = zip(*batch)
    wave_lengths = torch.tensor([w.shape[0] for w in waves], dtype=torch.long)
    target_lengths = torch.tensor([t.shape[0] for t in targets], dtype=torch.long)

    padded_waves = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True)
    padded_targets = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True)
    return padded_waves, wave_lengths, padded_targets, target_lengths, list(texts)
