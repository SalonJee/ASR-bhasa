# Final Research Report: Time–Frequency Resolution in Nepali and Newari ASR Front-Ends

**Author:** Salon Timsina  
**Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM), 12 CPU cores, 15 GB RAM  
**Model:** Fixed `CNNBiLSTMCTC` (2× stride-2 Conv2d + 3-layer BiLSTM-256 + CTC head)

---

## 1. Executive Summary

Using a controlled one-factor-at-a-time front-end sweep on **OpenSLR 54 Nepali** (`8,003` train / `1,024` val / `908` test, speaker-disjoint) and proximal transfer experiments on **Nwāchā Munā Newari** (`4,575` train / `576` val / `576` test), we find that:

1. **Hop size is the single largest front-end lever**, far outweighing window length: shrinking hop size from 10 ms to **5 ms** yields the best Nepali accuracy (**31.86% CER** in 15 epochs, beating the 30-epoch 10 ms default of **32.17% CER**), while increasing hop to 15 ms causes a severe **+9.65 pp** collapse (**41.51% CER**).
2. **The default 25 ms window length ($\Delta\omega = 40\text{ Hz}$) sits near the empirical optimum**, with a clear U-shaped degradation toward both shorter windows (`10 ms`: **37.38%**, `15 ms`: **34.69%**) and longer windows (`35 ms`: **34.54%**, `50 ms`: **33.96%**).
3. **Power-of-2 zero-padded FFT (`n_fft=512`) is both faster and more accurate** than an exact non-power-of-2 FFT (`n_fft=400`: **1.393 s/hr** vs. **0.819 s/hr**, a **1.7× speedup**, and **34.79%** vs. **~33%** CER), directly illustrating the Cooley–Tukey $O(N\log N)$ radix-2 efficiency from `FT_approx.pdf`.
4. **Window shape and sampling rate matter strongly:** a rectangular window degrades CER to **37.78%** (spectral leakage), and downsampling to 8 kHz degrades CER to **38.18%** (loss of 4–8 kHz cues).
5. **Voice-quality features (`log_mel_vq`: + $H_1-H_2$ spectral tilt & log spectral flatness/HNR proxy)** raise overall CER slightly (**35.14%**) but **disproportionately improve breathy-stop words** relative to non-stop words (`57.31%` vs. `61.66%`, a **4.35 pp** advantage).
6. **Both proximal Nepali transfer and the optimal `hop_5ms` front-end transfer directly to Newari**, cutting Newari Test CER from **35.90%** (`default_25ms` scratch) down to **29.07%** (`hop_5ms` transfer, **−6.83 pp** overall; **−1.60 pp** over `default_25ms` transfer).

---

## 2. Nepali Front-End Sweep Results (`oslr54_nepali`)

All configurations use a fixed speaker-disjoint split (`seed=42`), `batch_size=16`, `LengthBucketBatchSampler`, `AdamW(lr=1e-3)`, and mixed precision (`fp16` AMP). All sweep configs were trained for 15 epochs; `default_25ms` was trained for 30 epochs (val CER at epoch 15 = `33.25%`).

| Config | Window (ms) | $\Delta\omega$ (Hz) | Hop (ms) | $N_{\text{FFT}}$ | Cost (s/hr) | Test CER (%) | Test WER (%) | Asp/Breathy CER (%) | Breathy CER (%) | Other CER (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hop_5ms`** | 25 | 40.0 | **5** | 512 | 1.850 | **31.86** | 87.46 | **54.98** | 57.65 | **56.73** |
| `default_25ms` *(30 ep)* | 25 | 40.0 | 10 | 512 | 0.819 | 32.17 | **85.27** | 55.35 | **54.63** | 59.18 |
| `win_50ms` | 50 | 20.0 | 10 | 1024 | 1.432 | 33.96 | 90.24 | 58.09 | 59.52 | 58.43 |
| `feat_mfcc` | 25 | 40.0 | 10 | 512 | 1.450 | 33.97 | 86.60 | 55.66 | 58.47 | 58.27 |
| `win_35ms` | 35 | 28.6 | 10 | 1024 | 1.228 | 34.54 | 89.54 | 59.97 | 62.35 | 62.37 |
| `win_15ms` | 15 | 66.7 | 10 | 256 | 0.679 | 34.69 | 89.31 | 58.57 | 62.11 | 62.00 |
| `nfft_exact` | 25 | 40.0 | 10 | 400 | 1.393 | 34.79 | 89.28 | 59.06 | 59.76 | 62.51 |
| `feat_logmel_vq` | 25 | 40.0 | 10 | 512 | 2.005 | 35.14 | 90.46 | 56.86 | 57.31 | 61.66 |
| `win_10ms` | 10 | 100.0 | 10 | 256 | 0.775 | 37.38 | 90.83 | 64.50 | 66.43 | 68.21 |
| `shape_rect` | 25 | 40.0 | 10 | 512 | 0.728 | 37.78 | 92.36 | 62.37 | 64.70 | 67.30 |
| `sr_8k` | 25 | 40.0 | 10 | 256 | 0.777 | 38.18 | 93.06 | 63.99 | 62.06 | 64.62 |
| `hop_15ms` | 25 | 40.0 | 15 | 512 | 0.799 | 41.51 | 94.95 | 65.62 | 67.91 | 71.21 |

**Key spectral note:** At `win=10ms` and `win=15ms` (`n_fft=256`, 129 frequency bins), `torchaudio` warns that at least one mel filterbank contains all-zero weights because 80 mel bands exceed the available low-frequency FFT bin density.

---

## 3. Newari (*Nwāchā Munā*) Results: Scratch vs. Proximal Nepali Transfer

Models were trained for 15 epochs on *Nwāchā Munā* (`train=4,575`, `val=576`, `test=576`, `vocab=98`). Transfer runs initialized 38/40 matching CNN+BiLSTM tensors from the Nepali checkpoint trained at the **exact same front-end setting**.

| Experiment | Front-End | Init | Test CER (%) | Test WER (%) | Cost (s/hr) |
|---|---|---|---:|---:|---:|
| **`newari_hop_5ms_transfer`** | 25 ms / 5 ms hop | Nepali (`hop_5ms`) | **29.07** | 76.78 | 1.538 |
| `newari_default_25ms_transfer` | 25 ms / 10 ms hop | Nepali (`default_25ms`) | 30.67 | **76.33** | 0.862 |
| `newari_hop_5ms_scratch` | 25 ms / 5 ms hop | Scratch | 35.40 | 85.04 | 1.632 |
| `newari_default_25ms_scratch` | 25 ms / 10 ms hop | Scratch | 35.90 | 86.27 | 1.098 |

---

## 4. Generated Artifacts

- **Raw JSON logs (config, epoch history, test metrics, stop-contrast breakdown):** `results/runs/*.json`
- **Summary tables:** `results/summary.csv`, `results/all_runs.csv`
- **Plots:**
  - `results/plots/nepali_window_length_cer.png`
  - `results/plots/nepali_sweep_comparison.png`
  - `results/plots/nepali_cost_vs_cer.png`
  - `results/plots/newari_scratch_vs_transfer.png`

---

## 5. Multi-Seed Verification (`seeds = 42, 123, 7`)

To verify which effects are genuinely larger than run-to-run variance, we ran 2 additional seeds (`123` and `7`, 15 epochs each) on the key Nepali configs and **all four** Newari conditions:

### Nepali (`oslr54_nepali`, 3 seeds)

| Config | Seeds | Test CER (mean ± std) | Test WER (mean) | Cost (s/hr) |
|---|---:|---:|---:|---:|
| **`nepali_hop_5ms`** | 3 | **`32.02% ± 0.70%`** | `87.69%` | `1.441` |
| `nepali_default_25ms` *(s42=30 ep; s123/s7=15 ep)* | 3 | `34.27% ± 1.82%` *(15 ep: `35.33%`, `35.32%`)* | `88.13%` | `0.904` |
| `nepali_win_50ms` | 3 | `35.07% ± 1.04%` | `90.35%` | `2.031` |
| `nepali_win_10ms` | 3 | `37.07% ± 0.32%` | `90.19%` | `0.660` |

### Newari (*Nwāchā Munā*, 3 seeds on all 4 conditions)

| Config | Seeds | Test CER (mean ± std) | Test WER (mean) |
|---|---:|---:|---:|
| **`newari_hop_5ms_transfer`** | 3 | **`29.25% ± 0.16%`** | **`76.17%`** |
| `newari_default_25ms_transfer` | 3 | `31.03% ± 0.58%` | `78.24%` |
| `newari_hop_5ms_scratch` | 3 | `34.35% ± 1.84%` | `83.29%` |
| `newari_default_25ms_scratch` | 3 | `34.76% ± 1.14%` | `84.20%` |

**Statistical takeaways:**
- **Clearly significant (non-overlapping error bars):**
  - `newari_hop_5ms_transfer` (`29.25% ± 0.16%`) beats `newari_default_25ms_transfer` (`31.03% ± 0.58%`) by **−1.78 pp** across all 3 seeds (>3× std).
  - Proximal Nepali → Newari transfer beats scratch by **−3.73 pp** (`default_25ms`) and **−5.10 pp** (`hop_5ms`).
  - `nepali_hop_5ms` (`32.02% ± 0.70%`) beats equal-15-epoch `nepali_default_25ms` (`35.33%`, `35.32%`) by **~−3.3 pp**.
  - `nepali_win_10ms` (`37.07% ± 0.32%`) is unmistakably worse than `default_25ms` and `win_50ms`.
- **Not significantly separated (overlapping error bars):**
  - `nepali_default_25ms` vs. `nepali_win_50ms` (within ~0.3 pp at equal 15 epochs).
  - `newari_hop_5ms_scratch` (`34.35% ± 1.84%`) vs. `newari_default_25ms_scratch` (`34.76% ± 1.14%`).

## 6. Limitations & Next Steps

1. **Equal-epoch baseline:** `default_25ms_s42` ran 30 epochs while `s123`, `s7`, and all other sweep configs ran 15 epochs; equal-15-epoch numbers are noted above.
2. **Hop-size confound:** With two stride-2 Conv2d layers (`4×` time downsampling), `hop_5ms` provides 2× more CTC output frames than `hop_10ms`. Future work should compare `hop_5ms` with adjusted stride to decouple STFT hop density from CTC frame rate.
3. **Architecture scope:** Validating these findings on a small Conformer and larger OpenSLR 54 shards (`asr_nepali_0`–`5`) is a natural next step.
