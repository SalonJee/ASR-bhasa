"""Phase 4 / V2 Publication-Grade Experiment Runner (for Kaggle GPU or local).

Suites:
  - confound:  2x2 hop size vs CTC frame-rate test + hop=2.5ms (matching Dhakal et al., 2022)
  - dualres:   Dual-resolution STFT (15 ms + 50 ms parallel log-mel channels)
  - conformer: Small Conformer-CTC replication across default, hop=5ms, and dual-resolution
  - all:       Run all three suites sequentially

All runs use a fixed speaker-disjoint split, equal epochs, and save JSON logs
with full stop-contrast breakdowns and 4-way laryngeal confusion matrices.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from src.dataset import CharVocab, load_oslr54_manifest, speaker_disjoint_split
from src.frontend import FrontendConfig
from src.train import run_experiment


def build_v2_suite(suite: str) -> list[tuple[str, FrontendConfig, str, tuple[int, int]]]:
    """Returns list of (config_name, fe_cfg, model_type, time_strides)."""
    base = FrontendConfig(
        sample_rate=16000,
        win_length_ms=25.0,
        hop_length_ms=10.0,
        n_fft=None,
        window_type="hann",
        feature_type="log_mel",
        n_mels=80,
        normalize=False,
    )
    dual = replace(base, feature_type="dual_log_mel", dual_short_ms=15.0, dual_long_ms=50.0)

    confound = [
        # 2x2: hop (10ms vs 5ms) x time_downsampling (4x vs 8x/2x)
        ("v2_hop10_d4_ctc40ms", base, "cnn_bilstm", (2, 2)),
        ("v2_hop5_d4_ctc20ms", replace(base, hop_length_ms=5.0), "cnn_bilstm", (2, 2)),
        ("v2_hop5_d8_ctc40ms", replace(base, hop_length_ms=5.0), "cnn_bilstm", (2, 4)),
        ("v2_hop10_d2_ctc20ms", base, "cnn_bilstm", (2, 1)),
        # Match Dhakal et al. (2022) hidden hop=2.5ms, equalized to 20ms CTC frames
        ("v2_hop2p5_d8_ctc20ms", replace(base, hop_length_ms=2.5), "cnn_bilstm", (2, 4)),
    ]

    dualres = [
        ("v2_dual_15_50_hop10", dual, "cnn_bilstm", (2, 2)),
        ("v2_dual_15_50_hop5", replace(dual, hop_length_ms=5.0), "cnn_bilstm", (2, 2)),
    ]

    conformer = [
        ("v2_conf_default_25ms", base, "conformer", (2, 2)),
        ("v2_conf_hop5ms", replace(base, hop_length_ms=5.0), "conformer", (2, 2)),
        ("v2_conf_dual_15_50_hop10", dual, "conformer", (2, 2)),
    ]

    if suite == "confound":
        return confound
    if suite == "dualres":
        return dualres
    if suite == "conformer":
        return conformer
    if suite == "all":
        return confound + dualres + conformer
    raise ValueError(f"Unknown suite: {suite}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["confound", "dualres", "conformer", "all"],
    )
    parser.add_argument("--data_dir", type=str, default="data/oslr54/asr_nepali")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="results/v2_runs")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--save_ckpts", action="store_true")
    args = parser.parse_args()

    entries = load_oslr54_manifest(args.data_dir)
    train_e, val_e, test_e = speaker_disjoint_split(entries, seed=42)
    chars = [c for _, _, text in train_e for c in text]
    vocab = CharVocab(chars)
    print(
        f"Loaded {len(entries)} Nepali utterances "
        f"(train={len(train_e)}, val={len(val_e)}, test={len(test_e)}, vocab={len(vocab)})"
    )

    output_dir = Path(args.output_dir)
    ckpt_dir = Path("results/v2_checkpoints")
    configs = build_v2_suite(args.suite)

    for cfg_name, fe_cfg, model_type, time_strides in configs:
        for seed in args.seeds:
            run_name = f"{cfg_name}_s{seed}"
            if args.skip_existing and (output_dir / f"{run_name}.json").exists():
                print(f"Skipping existing {run_name}")
                continue
            save_ckpt = None
            if args.save_ckpts and seed == args.seeds[0]:
                save_ckpt = ckpt_dir / f"{run_name}.pt"
            lr = 5e-4 if model_type == "conformer" else args.lr
            run_experiment(
                run_name=run_name,
                fe_cfg=fe_cfg,
                train_e=train_e,
                val_e=val_e,
                test_e=test_e,
                vocab=vocab,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=lr,
                seed=seed,
                num_workers=args.num_workers,
                output_dir=output_dir,
                save_ckpt=save_ckpt,
                dataset_name="oslr54_nepali_v2",
                model_type=model_type,
                time_strides=time_strides,
            )


if __name__ == "__main__":
    main()
