# Basics & Prerequisites

Concepts you should know for this project, with the **target proficiency level** you need so you know what to study outside.

**Scale:**
- **1 — Awareness:** Know what it is and why it's used.
- **2 — Working Knowledge:** Can read/write code using it and interpret outputs.
- **3 — Solid:** Understand the math/mechanics well enough to debug, explain, and defend it in a report.

---

## 1. Signal Processing & Fourier Analysis
- **Time–Frequency Trade-off ($\Delta\omega = 1/p$):** Level **3 (Solid)**  
  Why longer windows give finer frequency resolution but smear fast events in time, and vice versa.
- **STFT, Windowing (Hann vs. Rectangular), Hop Size & Zero-Padding:** Level **3 (Solid)**  
  How framing, spectral leakage, frame overlap, and FFT bin interpolation work.
- **Log-Mel Spectrograms & MFCCs:** Level **2–3 (Working → Solid)**  
  Mel filterbank, log compression, and DCT (for MFCCs).
- **Sampling Rate & Nyquist / Aliasing (16 kHz vs. 8 kHz):** Level **2 (Working)**  
  What frequencies are lost at 8 kHz (4 kHz Nyquist) and why that matters for fricatives/bursts.

## 2. Acoustic Phonetics (Nepali & Newari)
- **Four-Way Stop Contrast (voiceless, aspirated, voiced, breathy-voiced):** Level **2 (Working)**  
  Basic understanding of **Voice Onset Time (VOT)**, **plosive bursts**, **$F_0$**, and **breathy voice ($H_1 - H_2$)**.

## 3. Deep Learning & ASR
- **CTC Loss (Connectionist Temporal Classification):** Level **2 (Working)**  
  How CTC aligns variable-length audio frames to shorter character sequences without forced frame-level labels.
- **CNN–BiLSTM / Conformer Acoustic Models:** Level **2 (Working)**  
  High-level role of CNNs (local time-frequency patterns), BiLSTMs/Conformers (sequence context), and greedy/beam decoding.
- **CER & WER Metrics:** Level **2 (Working)**  
  Edit distance at character vs. word level.

## 4. Engineering & Reproducibility
- **PyTorch & `torchaudio`:** Level **2 (Working)**  
  `DataLoader`, `torchaudio.transforms.MelSpectrogram` / `MFCC`, training loops, and GPU usage.
- **Experimental Hygiene:** Level **2 (Working)**  
  Fixed random seeds, speaker-disjoint splits, and holding all variables constant except the one being tested.
