"""Phase 3.1: Newari (Nwacha Muna) scratch vs. proximal Nepali transfer experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.dataset import CharVocab
from src.frontend import FrontendConfig
from src.newari_dataset import load_newari_split_to_wavs
from src.train import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--best_nepali_ckpt", type=str, default=None)
    parser.add_argument("--default_nepali_ckpt", type=str, default="results/checkpoints/nepali_default_25ms_s42.pt")
    parser.add_argument("--best_cfg_name", type=str, default=None)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    print("Preparing Nwacha Muna Newari dataset (unpacking parquet audio once)...")
    train_e, val_e, test_e = load_newari_split_to_wavs()
    chars = [c for _, _, text in train_e for c in text]
    vocab = CharVocab(chars)
    print(f"Newari splits: train={len(train_e)}, val={len(val_e)}, test={len(test_e)}, vocab={len(vocab)}")

    output_dir = Path("results/runs")
    experiments: list[tuple[str, FrontendConfig, str | None]] = []

    # Always test default front-end: scratch + Nepali transfer
    default_cfg = FrontendConfig(
        sample_rate=16000,
        win_length_ms=25.0,
        hop_length_ms=10.0,
        n_fft=None,
        window_type="hann",
        feature_type="log_mel",
        n_mels=80,
        normalize=False,
    )
    experiments.append(("newari_default_25ms_scratch", default_cfg, None))
    if Path(args.default_nepali_ckpt).exists():
        experiments.append(("newari_default_25ms_transfer", default_cfg, args.default_nepali_ckpt))

    # Also test best Nepali front-end if provided and distinct from default
    if args.best_nepali_ckpt and Path(args.best_nepali_ckpt).exists() and args.best_cfg_name != "default_25ms":
        import torch

        ckpt = torch.load(args.best_nepali_ckpt, map_location="cpu", weights_only=False)
        best_cfg = FrontendConfig(**ckpt["frontend_cfg"])
        experiments.append((f"newari_{args.best_cfg_name}_scratch", best_cfg, None))
        experiments.append((f"newari_{args.best_cfg_name}_transfer", best_cfg, args.best_nepali_ckpt))

    for exp_name, fe_cfg, init_ckpt in experiments:
        for seed in args.seeds:
            run_name = f"{exp_name}_s{seed}"
            if args.skip_existing and (output_dir / f"{run_name}.json").exists():
                print(f"Skipping existing {run_name}")
                continue
            lr = 5e-4 if init_ckpt else 1e-3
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
                output_dir=output_dir,
                init_ckpt=init_ckpt,
                dataset_name="nwacha_muna_newari",
            )


if __name__ == "__main__":
    main()
