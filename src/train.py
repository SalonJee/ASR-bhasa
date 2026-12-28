"""Training & evaluation script for front-end time-frequency ASR experiments."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import jiwer
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Sampler

from src.dataset import (
    CharVocab,
    NepaliASRDataset,
    collate_fn,
    load_oslr54_manifest,
    speaker_disjoint_split,
)
from src.frontend import FrontendConfig, SpectralFrontend, benchmark_frontend
from src.model import CNNBiLSTMCTC, SmallConformerCTC
from src.stop_contrast import four_way_stop_confusion, word_level_cer_breakdown


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LengthBucketBatchSampler(Sampler):
    """Groups utterances of similar file size into batches to minimize zero-padding."""

    def __init__(self, entries: list, batch_size: int, seed: int = 42, shuffle: bool = True) -> None:
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0
        # File size of FLAC is a fast, accurate proxy for audio duration
        self.lengths = [Path(e[0]).stat().st_size for e in entries]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        indices = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])
        batches = [indices[i : i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def evaluate(
    model: nn.Module,
    frontend: SpectralFrontend,
    loader: DataLoader,
    vocab: CharVocab,
    device: torch.device,
    cfg: FrontendConfig,
    return_preds: bool = False,
):
    model.eval()
    preds, refs = [], []
    hop = cfg.hop_length_samples
    with torch.no_grad():
        for waves, wave_lengths, _, _, texts in loader:
            waves = waves.to(device, non_blocking=True)
            feats = frontend(waves)
            max_frames = feats.shape[-1]
            feat_lengths = torch.clamp(wave_lengths // hop + 1, max=max_frames).to(device)
            log_probs, out_lengths = model(feats, feat_lengths)
            best_ids = log_probs.argmax(dim=-1).permute(1, 0).cpu()
            for i in range(best_ids.shape[0]):
                seq = best_ids[i, : out_lengths[i]].tolist()
                preds.append(vocab.decode(seq))
            refs.extend(texts)
    cer = float(jiwer.cer(refs, preds))
    wer = float(jiwer.wer(refs, preds))
    if return_preds:
        return cer, wer, refs, preds
    return cer, wer


def run_experiment(
    run_name: str,
    fe_cfg: FrontendConfig,
    train_e: list,
    val_e: list,
    test_e: list,
    vocab: CharVocab,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 42,
    num_workers: int = 4,
    output_dir: str | Path = "results/runs",
    save_ckpt: str | Path | None = None,
    init_ckpt: str | Path | None = None,
    dataset_name: str = "oslr54_nepali",
    model_type: str = "cnn_bilstm",
    time_strides: tuple[int, int] = (2, 2),
    use_warmup_cosine: bool = False,
    warmup_ratio: float = 0.1,
) -> dict:
    """Runs one full train/val/test experiment and saves JSON results."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{run_name}.json"

    sec_per_hr = benchmark_frontend(fe_cfg)
    print(
        f"\n=== [{run_name}] dataset={dataset_name} | seed={seed} "
        f"| sr={fe_cfg.sample_rate} | win={fe_cfg.win_length_ms}ms (df={fe_cfg.freq_resolution_hz:.1f}Hz) "
        f"| hop={fe_cfg.hop_length_ms}ms | n_fft={fe_cfg.resolved_n_fft} "
        f"| {fe_cfg.window_type} | {fe_cfg.feature_type} | cost={sec_per_hr:.3f}s/hr ==="
    )

    train_ds = NepaliASRDataset(train_e, vocab, target_sr=fe_cfg.sample_rate)
    val_ds = NepaliASRDataset(val_e, vocab, target_sr=fe_cfg.sample_rate)
    test_ds = NepaliASRDataset(test_e, vocab, target_sr=fe_cfg.sample_rate)

    pin = device.type == "cuda"
    train_sampler = LengthBucketBatchSampler(train_e, batch_size=batch_size, seed=seed, shuffle=True)
    val_sampler = LengthBucketBatchSampler(val_e, batch_size=batch_size, seed=seed, shuffle=False)
    test_sampler = LengthBucketBatchSampler(test_e, batch_size=batch_size, seed=seed, shuffle=False)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_sampler=test_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin,
    )

    frontend = SpectralFrontend(fe_cfg).to(device)
    if model_type == "cnn_bilstm":
        model = CNNBiLSTMCTC(
            in_feats=fe_cfg.n_features,
            vocab_size=len(vocab),
            time_strides=time_strides,
        ).to(device)
    elif model_type == "conformer":
        model = SmallConformerCTC(
            in_feats=fe_cfg.n_features,
            vocab_size=len(vocab),
            time_strides=time_strides,
        ).to(device)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    if init_ckpt is not None:
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=False)
        state = ckpt["model_state"]
        # Transfer conv + rnn weights cleanly; adapt classifier if vocab size differs
        model_state = model.state_dict()
        loaded = 0
        for k, v in state.items():
            if k in model_state and model_state[k].shape == v.shape:
                model_state[k] = v
                loaded += 1
        model.load_state_dict(model_state)
        print(f"Loaded {loaded}/{len(model_state)} matching tensors from {init_ckpt}")

    criterion = nn.CTCLoss(blank=vocab.blank_id, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = None
    if use_warmup_cosine:
        total_steps = max(1, epochs * len(train_loader))
        warmup_steps = max(1, int(total_steps * warmup_ratio))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            import math
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    hop = fe_cfg.hop_length_samples
    history = []
    best_val_cer = float("inf")
    best_state = None
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        t0 = time.perf_counter()
        for waves, wave_lengths, targets, target_lengths, _ in train_loader:
            waves = waves.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                feats = frontend(waves)
                max_frames = feats.shape[-1]
                feat_lengths = torch.clamp(wave_lengths // hop + 1, max=max_frames).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                log_probs, out_lengths = model(feats, feat_lengths)
                loss = criterion(log_probs, targets, out_lengths, target_lengths.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None and old_scale <= scaler.get_scale():
                scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        val_cer, val_wer = evaluate(model, frontend, val_loader, vocab, device, fe_cfg)
        dt = time.perf_counter() - t0
        history.append({"epoch": epoch, "loss": avg_loss, "val_cer": val_cer, "val_wer": val_wer, "sec": dt})
        if val_cer < best_val_cer:
            best_val_cer = val_cer
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} "
                f"| val_CER={val_cer:.4f} | val_WER={val_wer:.4f} | {dt:.1f}s"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    if save_ckpt is not None:
        ckpt_path = Path(save_ckpt)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "vocab": vocab.idx_to_char,
                "frontend_cfg": asdict(fe_cfg),
            },
            ckpt_path,
        )

    test_cer, test_wer, refs, preds = evaluate(
        model, frontend, test_loader, vocab, device, fe_cfg, return_preds=True
    )
    breakdown = word_level_cer_breakdown(refs, preds)
    stop_conf = four_way_stop_confusion(refs, preds)
    total_time = time.perf_counter() - t_start

    print(
        f"  -> [{run_name}] Test CER={test_cer:.4f} | Test WER={test_wer:.4f} "
        f"| best_val_CER={best_val_cer:.4f} | total={total_time:.1f}s"
    )
    print(
        f"     Stop-contrast CER: asp_or_breathy={breakdown['asp_or_breathy']['cer']} "
        f"| breathy={breakdown['breathy']['cer']} | other={breakdown['other']['cer']}"
    )

    result = {
        "run_name": run_name,
        "dataset": dataset_name,
        "model_type": model_type,
        "time_strides": list(time_strides),
        "ctc_frame_ms": fe_cfg.hop_length_ms * time_strides[0] * time_strides[1],
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "init_ckpt": str(init_ckpt) if init_ckpt else None,
        "frontend": {
            **asdict(fe_cfg),
            "win_length_samples": fe_cfg.win_length_samples,
            "hop_length_samples": fe_cfg.hop_length_samples,
            "resolved_n_fft": fe_cfg.resolved_n_fft,
            "freq_resolution_hz": fe_cfg.freq_resolution_hz,
            "sec_per_hr": sec_per_hr,
        },
        "n_train": len(train_e),
        "n_val": len(val_e),
        "n_test": len(test_e),
        "vocab_size": len(vocab),
        "best_val_cer": best_val_cer,
        "test_cer": test_cer,
        "test_wer": test_wer,
        "total_time_sec": total_time,
        "stop_contrast": breakdown,
        "stop_confusion": stop_conf,
        "history": history,
    }
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data_dir", type=str, default="data/oslr54/asr_nepali")
    parser.add_argument("--run_name", type=str, default="baseline")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max_utts", type=int, default=None)
    parser.add_argument("--save_ckpt", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    fe_cfg = FrontendConfig(**raw_cfg["frontend"])
    tr_cfg = raw_cfg["training"]
    epochs = args.epochs if args.epochs is not None else tr_cfg["epochs"]
    seed = args.seed if args.seed is not None else tr_cfg["seed"]

    entries = load_oslr54_manifest(args.data_dir)
    if args.max_utts is not None:
        entries = entries[: args.max_utts]

    train_e, val_e, test_e = speaker_disjoint_split(entries, seed=42)
    chars = [c for _, _, text in train_e for c in text]
    vocab = CharVocab(chars)

    run_experiment(
        run_name=args.run_name,
        fe_cfg=fe_cfg,
        train_e=train_e,
        val_e=val_e,
        test_e=test_e,
        vocab=vocab,
        epochs=epochs,
        batch_size=tr_cfg["batch_size"],
        learning_rate=float(tr_cfg["learning_rate"]),
        seed=seed,
        save_ckpt=args.save_ckpt,
    )


if __name__ == "__main__":
    main()
