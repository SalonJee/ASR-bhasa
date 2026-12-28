# Project Workplan: Time–Frequency Resolution in Nepali & Newari ASR Front-Ends

Based on `docs/ASR_frontend_time_freq.pdf`.

---

## Phase 1: Setup, Literature Check & Baseline (Month 1 / Weeks 1–4)
- [x] **1.1 Environment & Repo Setup**
  - Set up Python environment (PyTorch, `torchaudio`, NumPy, `jiwer`, config/logging).
  - Create modular repo structure (`src/`, `configs/`, `scripts/`, `tests/`).
- [x] **1.2 Literature & Gap Re-check**
  - Verify no systematic front-end STFT sweep exists for Nepali or Newari ASR.
  - Check license terms and access for OpenSLR Nepali (`OSLR54`) and *Nwāchā Munā* Newari corpus.
- [x] **1.3 Dataset Preparation**
  - Download and inspect OpenSLR Nepali subset.
  - Create speaker-disjoint train / validation / test splits.
  - Normalize Devanagari text transcripts and build character/subword vocabulary.
- [x] **1.4 Configurable Front-End Module**
  - Implement STFT → log-mel spectrogram & MFCC pipeline parameterized by:
    - `sample_rate` (16 kHz, 8 kHz)
    - `win_length_ms` (10, 15, 25, 35, 50 ms)
    - `hop_length_ms` (5, 10, 15 ms)
    - `n_fft` (with and without zero-padding)
    - `window_type` (Hann vs. rectangular)
  - Add feature-extraction timing benchmark (seconds per hour of audio).
- [x] **1.5 Baseline Acoustic Model**
  - Implement a small CTC-based acoustic model (CNN–BiLSTM or small Conformer).
  - Train and evaluate at default settings (16 kHz, 25 ms window, 10 ms hop, Hann).
  - Verify CER/WER pipeline and reproducibility (saved configs, fixed seeds).

---

## Phase 2: Nepali Front-End Sweep & Stop-Contrast Analysis (Month 2 / Weeks 5–8)
- [x] **2.1 One-Factor-at-a-Time Sweeps (Nepali)**
  - Sweep window length: 10, 15, 25, 35, 50 ms.
  - Sweep hop size: 5, 10, 15 ms.
  - Sweep window shape: Hann vs. rectangular.
  - Sweep FFT size: with vs. without zero-padding.
  - Sweep sampling rate: 16 kHz vs. 8 kHz.
  - Compare log-mel spectrograms vs. MFCCs.
- [x] **2.2 Evaluation & Cost Reporting**
  - Logged JSON metrics & feature-extraction time per hour of audio for all 12 configs (`seed=42`; multi-seed follow-up noted in report).
- [x] **2.3 Stop-Contrast Word-Level Breakdown**
  - Partition test words into: (a) words containing aspirated or breathy-voiced stops, vs. (b) all other words.
  - Measure whether optimal window length differs between these two groups.

---

## Phase 3: Newari Experiments, Optional Features & Write-Up (Month 3 / Weeks 9–12)
- [x] **3.1 Newari (*Nwāchā Munā*) Experiments**
  - Train from scratch on Newari at default and Nepali-optimal (`hop_5ms`) front-end settings.
  - Fine-tune from the Nepali model trained at the matching front-end setting.
  - Compare whether front-end optima transfer in the ultra-low-resource (~5.39 hr) regime.
- [x] **3.2 (Optional) Voice-Quality Features**
  - Test adding FFT-derived voice-quality features (spectral tilt $H_1 - H_2$, log spectral flatness/HNR proxy) to see if they reduce errors on breathy-stop words.
- [x] **3.3 Consolidation & Reporting**
  - Generate final tables (`results/summary.csv`, `results/all_runs.csv`), plots (`results/plots/`), and final report (`results/report.md`).
