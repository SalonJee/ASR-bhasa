# Tech Stack & Decision Log

This is a living document tracking the technologies used in this project. Whenever a major change is made (e.g., switching libraries, frameworks, or languages), update this file with **what changed** and **why**.

---

## Current Stack
- **Language:** Python 3.x
- **Deep Learning:** PyTorch
- **Audio & Spectral Processing:** `torchaudio`, NumPy
- **Evaluation:** `jiwer` (CER / WER)
- **Experiment Tracking / Configs:** YAML / JSON configs + fixed random seeds

---

## Decision Log

### [Initial] Python + PyTorch + `torchaudio`
- **Choice:** Use Python with PyTorch and `torchaudio` for both front-end feature extraction and CTC acoustic model training.
- **Why:** Fast prototyping, native GPU acceleration, direct control over STFT parameters (`n_fft`, `win_length`, `hop_length`, `window_fn`), and seamless integration between feature extraction and training.

### [Phase 1–2] `soundfile` for FLAC Loading
- **Choice:** Replaced `torchaudio.load` with `soundfile.read`.
- **Why:** `torchaudio` 2.11 requires `torchcodec` by default for audio decoding; `soundfile` reads OpenSLR 54 FLAC files directly with zero codec setup and lower overhead.

### [Phase 2] `LengthBucketBatchSampler` + `num_workers=4` + `normalize=False`
- **Choice:** Added duration-proxy bucketing (by FLAC file size) and kept raw log-mel features (`normalize=False`, letting `BatchNorm2d` handle scaling).
- **Why:** Eliminated wasted zero-padding in batches (cutting epoch time from ~35s → ~19.7s on RTX 2050). Per-utterance normalization across padded batches was removed because silence padding (`-23.0`) corrupted shorter utterances' mean/std.

### [Phase 3] `huggingface_hub` + `pyarrow` + `matplotlib` + `pandas`
- **Choice:** Downloaded *Nwāchā Munā* (`ilprl-docse/Nwacha_Muna_A_Newari_ASR_Dataset`) via `huggingface_hub`, unpacked parquet audio bytes with `pyarrow` + `soundfile`, and generated plots/tables with `matplotlib` and `pandas`.
- **Why:** Lightweight, fast parquet reading without installing the full `datasets` stack, and reproducible PNG/CSV reporting.
