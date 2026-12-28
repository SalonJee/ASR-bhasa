"""Dataset loader for the Nwacha Muna Newari ASR parquet corpus."""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Tuple

import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

from src.dataset import CharVocab


def load_newari_split_to_wavs(
    parquet_dir: str | Path = "data/nwacha_muna/data",
    cache_dir: str | Path = "data/nwacha_muna/wavs",
) -> Tuple[List[Tuple[Path, str, str]], List[Tuple[Path, str, str]], List[Tuple[Path, str, str]]]:
    """Unpacks parquet audio bytes to local FLAC/WAV files once, returns (train, val, test) manifests."""
    parquet_dir = Path(parquet_dir)
    cache_dir = Path(cache_dir)

    splits: dict[str, List[Tuple[Path, str, str]]] = {"train": [], "validation": [], "test": []}
    for split_name in splits:
        split_cache = cache_dir / split_name
        split_cache.mkdir(parents=True, exist_ok=True)
        files = sorted(parquet_dir.glob(f"{split_name}-*.parquet"))
        for pf in files:
            table = pq.read_table(pf, columns=["utterance_id", "audio", "sentence"])
            utt_ids = table["utterance_id"].to_pylist()
            audios = table["audio"].to_pylist()
            sentences = table["sentence"].to_pylist()
            for uid, aud, sent in zip(utt_ids, audios, sentences):
                text = (sent or "").strip()
                if not text or aud is None or aud.get("bytes") is None:
                    continue
                out_path = split_cache / f"{uid}.flac"
                if not out_path.exists():
                    data, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                    sf.write(out_path, data, sr, format="FLAC")
                splits[split_name].append((out_path, str(uid), text))

    return splits["train"], splits["validation"], splits["test"]
