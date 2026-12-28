"""Automated Phase 2 Nepali front-end sweep runner (+ Phase 3.2 VQ features)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from src.dataset import CharVocab, load_oslr54_manifest, speaker_disjoint_split
from src.frontend import FrontendConfig
from src.train import run_experiment


def build_nepali_configs() -> list[tuple[str, FrontendConfig]]:
    base = FrontendConfig(
        sample_rate=16000,
        win_length_ms=25.0,
        hop_length_ms=10.0,
        n_fft=None,
        window_type="hann",
        feature_type="log_mel",
        n_mels=80,
        n_mfcc=40,
        normalize=False,
    )
    return [
        # Baseline (also anchors win=25, hop=10, hann, pow2, 16k, log_mel)
        ("default_25ms", base),
        # Window length sweep
        ("win_10ms", replace(base, win_length_ms=10.0)),
        ("win_15ms", replace(base, win_length_ms=15.0)),
        ("win_35ms", replace(base, win_length_ms=35.0)),
        ("win_50ms", replace(base, win_length_ms=50.0)),
        # Hop size sweep
        ("hop_5ms", replace(base, hop_length_ms=5.0)),
        ("hop_15ms", replace(base, hop_length_ms=15.0)),
        # Window shape sweep
        ("shape_rect", replace(base, window_type="rectangular")),
        # FFT size (no zero-padding)
        ("nfft_exact", replace(base, n_fft="exact")),
        # Sampling rate sweep
        ("sr_8k", replace(base, sample_rate=8000)),
        # Feature type sweep (MFCC vs log-mel)
        ("feat_mfcc", replace(base, feature_type="mfcc")),
        # Phase 3.2 optional voice-quality features (H1-H2 + spectral flatness/HNR proxy)
        ("feat_logmel_vq", replace(base, feature_type="log_mel_vq")),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/oslr54/asr_nepali")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--only", type=str, nargs="*", default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--save_ckpt_for", type=str, nargs="*", default=["default_25ms"])
    args = parser.parse_args()

    entries = load_oslr54_manifest(args.data_dir)
    # Fixed speaker-disjoint split across ALL configs and seeds
    train_e, val_e, test_e = speaker_disjoint_split(entries, seed=42)
    chars = [c for _, _, text in train_e for c in text]
    vocab = CharVocab(chars)
    print(f"Nepali fixed split: train={len(train_e)}, val={len(val_e)}, test={len(test_e)}, vocab={len(vocab)}")

    configs = build_nepali_configs()
    if args.only:
        configs = [(n, c) for n, c in configs if n in set(args.only)]

    output_dir = Path("results/runs")
    ckpt_dir = Path("results/checkpoints")
    for cfg_name, fe_cfg in configs:
        for seed in args.seeds:
            run_name = f"nepali_{cfg_name}_s{seed}"
            if args.skip_existing and (output_dir / f"{run_name}.json").exists():
                print(f"Skipping existing {run_name}")
                continue
            save_ckpt = None
            if seed == args.seeds[0] and cfg_name in set(args.save_ckpt_for):
                save_ckpt = ckpt_dir / f"{run_name}.pt"
            run_experiment(
                run_name=run_name,
                fe_cfg=fe_cfg,
                train_e=train_e,
                val_e=val_e,
                test_e=test_e,
                vocab=vocab,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=1e-3,
                seed=seed,
                output_dir=output_dir,
                save_ckpt=save_ckpt,
                dataset_name="oslr54_nepali",
            )


if __name__ == "__main__":
    main()
