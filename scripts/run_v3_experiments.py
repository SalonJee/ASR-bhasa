"""Version 3 (LoResLM / CHiPSAL) Experiment Runner: Scaled Nepali + Warmup Conformer + Newari Transfer.

Designed for Kaggle GPU T4 inside a single <12h session using SHARDS=[0..5] (~60 hr Nepali):
  1. Nepali CNN-BiLSTM (2 seeds): hop10_d4_ctc40ms (default) vs hop10_d2_ctc20ms (V2 winner)
  2. Nepali SmallConformerCTC w/ warmup+cosine (2 seeds): hop10_d4_ctc40ms vs hop10_d2_ctc20ms
  3. Newari (Nwacha Muna) transfer (3 seeds): hop10_d4_ctc40ms vs hop10_d2_ctc20ms (from scaled Nepali ckpts)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.dataset import CharVocab, load_oslr54_manifest, speaker_disjoint_split
from src.frontend import FrontendConfig
from src.newari_dataset import load_newari_split_to_wavs
from src.train import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/oslr54/asr_nepali")
    parser.add_argument("--nepali_epochs", type=int, default=15)
    parser.add_argument("--newari_epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--nepali_seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--newari_seeds", type=int, nargs="+", default=[42, 123, 7])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="results/v3_runs")
    parser.add_argument("--ckpt_dir", type=str, default="results/v3_checkpoints")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--skip_newari", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    ckpt_dir = Path(args.ckpt_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    fe_cfg = FrontendConfig(
        sample_rate=16000,
        win_length_ms=25.0,
        hop_length_ms=10.0,
        n_fft=None,
        window_type="hann",
        feature_type="log_mel",
        n_mels=80,
        normalize=False,
    )

    # ---- 1. Nepali scaled runs ----
    entries = load_oslr54_manifest(args.data_dir)
    train_e, val_e, test_e = speaker_disjoint_split(entries, seed=42)
    chars = [c for _, _, text in train_e for c in text]
    vocab = CharVocab(chars)
    print(
        f"[V3 Nepali] Loaded {len(entries)} utterances "
        f"(train={len(train_e)}, val={len(val_e)}, test={len(test_e)}, vocab={len(vocab)})"
    )

    nepali_plan = [
        ("v3_nep_bilstm_hop10_d4_ctc40ms", "cnn_bilstm", (2, 2), 1e-3, False),
        ("v3_nep_bilstm_hop10_d2_ctc20ms", "cnn_bilstm", (2, 1), 1e-3, False),
        ("v3_nep_conf_hop10_d4_ctc40ms", "conformer", (2, 2), 1e-3, True),
        ("v3_nep_conf_hop10_d2_ctc20ms", "conformer", (2, 1), 1e-3, True),
    ]

    for cfg_name, model_type, strides, lr, use_warmup in nepali_plan:
        for seed in args.nepali_seeds:
            run_name = f"{cfg_name}_s{seed}"
            ckpt_path = ckpt_dir / f"{run_name}.pt" if seed == args.nepali_seeds[0] else None
            if args.skip_existing and (output_dir / f"{run_name}.json").exists():
                print(f"Skipping existing {run_name}")
                continue
            run_experiment(
                run_name=run_name,
                fe_cfg=fe_cfg,
                train_e=train_e,
                val_e=val_e,
                test_e=test_e,
                vocab=vocab,
                epochs=args.nepali_epochs,
                batch_size=args.batch_size,
                learning_rate=lr,
                seed=seed,
                num_workers=args.num_workers,
                output_dir=output_dir,
                save_ckpt=ckpt_path,
                dataset_name="oslr54_nepali_v3",
                model_type=model_type,
                time_strides=strides,
                use_warmup_cosine=use_warmup,
            )

    # ---- 2. Newari transfer using scaled Nepali checkpoints ----
    if args.skip_newari:
        return

    print("\n[V3 Newari] Preparing Nwacha Muna dataset...")
    n_train, n_val, n_test = load_newari_split_to_wavs()
    n_chars = [c for _, _, text in n_train for c in text]
    n_vocab = CharVocab(n_chars)
    print(f"[V3 Newari] train={len(n_train)}, val={len(n_val)}, test={len(n_test)}, vocab={len(n_vocab)}")

    newari_plan = [
        ("v3_new_bilstm_hop10_d4_transfer", "cnn_bilstm", (2, 2), 5e-4, False, ckpt_dir / f"v3_nep_bilstm_hop10_d4_ctc40ms_s{args.nepali_seeds[0]}.pt"),
        ("v3_new_bilstm_hop10_d2_transfer", "cnn_bilstm", (2, 1), 5e-4, False, ckpt_dir / f"v3_nep_bilstm_hop10_d2_ctc20ms_s{args.nepali_seeds[0]}.pt"),
        ("v3_new_conf_hop10_d2_transfer", "conformer", (2, 1), 5e-4, True, ckpt_dir / f"v3_nep_conf_hop10_d2_ctc20ms_s{args.nepali_seeds[0]}.pt"),
    ]

    for cfg_name, model_type, strides, lr, use_warmup, init_ckpt in newari_plan:
        if not init_ckpt.exists():
            print(f"Skipping {cfg_name}: missing {init_ckpt}")
            continue
        for seed in args.newari_seeds:
            run_name = f"{cfg_name}_s{seed}"
            if args.skip_existing and (output_dir / f"{run_name}.json").exists():
                print(f"Skipping existing {run_name}")
                continue
            run_experiment(
                run_name=run_name,
                fe_cfg=fe_cfg,
                train_e=n_train,
                val_e=n_val,
                test_e=n_test,
                vocab=n_vocab,
                epochs=args.newari_epochs,
                batch_size=16,
                learning_rate=lr,
                seed=seed,
                num_workers=args.num_workers,
                output_dir=output_dir,
                init_ckpt=init_ckpt,
                dataset_name="nwacha_muna_newari_v3",
                model_type=model_type,
                time_strides=strides,
                use_warmup_cosine=use_warmup,
            )


if __name__ == "__main__":
    main()
