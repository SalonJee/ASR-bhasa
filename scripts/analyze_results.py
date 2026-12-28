"""Aggregates results/runs/*.json into CSV summaries and matplotlib plots."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_runs(runs_dir: str | Path = "results/runs") -> pd.DataFrame:
    rows = []
    for path in sorted(Path(runs_dir).glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            d = json.load(f)
        base_name = re.sub(r"_s\d+$", "", d["run_name"])
        sc = d.get("stop_contrast", {})
        fe = d["frontend"]
        rows.append(
            {
                "run_name": d["run_name"],
                "config": base_name,
                "dataset": d["dataset"],
                "seed": d["seed"],
                "sample_rate": fe["sample_rate"],
                "win_ms": fe["win_length_ms"],
                "hop_ms": fe["hop_length_ms"],
                "n_fft": fe["resolved_n_fft"],
                "n_fft_setting": str(fe["n_fft"]),
                "window_type": fe["window_type"],
                "feature_type": fe["feature_type"],
                "freq_res_hz": fe["freq_resolution_hz"],
                "sec_per_hr": fe["sec_per_hr"],
                "best_val_cer": d["best_val_cer"],
                "test_cer": d["test_cer"],
                "test_wer": d["test_wer"],
                "asp_breathy_cer": (sc.get("asp_or_breathy") or {}).get("cer"),
                "breathy_cer": (sc.get("breathy") or {}).get("cer"),
                "aspirated_cer": (sc.get("aspirated") or {}).get("cer"),
                "other_cer": (sc.get("other") or {}).get("cer"),
                "train_sec": d["total_time_sec"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df = load_runs()
    if df.empty:
        print("No run JSONs found in results/runs/")
        return

    out_dir = Path("results")
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "all_runs.csv", index=False)

    summary = (
        df.groupby(["dataset", "config"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            win_ms=("win_ms", "first"),
            hop_ms=("hop_ms", "first"),
            n_fft=("n_fft", "first"),
            freq_res_hz=("freq_res_hz", "first"),
            sec_per_hr=("sec_per_hr", "mean"),
            test_cer_mean=("test_cer", "mean"),
            test_cer_std=("test_cer", "std"),
            test_wer_mean=("test_wer", "mean"),
            asp_breathy_cer_mean=("asp_breathy_cer", "mean"),
            breathy_cer_mean=("breathy_cer", "mean"),
            other_cer_mean=("other_cer", "mean"),
        )
        .sort_values(["dataset", "test_cer_mean"])
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.to_string(index=False))

    # Plot 1: Nepali CER vs Window Length (with stop-contrast breakdown)
    nep = summary[summary["dataset"] == "oslr54_nepali"].copy()
    win_cfgs = ["nepali_win_10ms", "nepali_win_15ms", "nepali_default_25ms", "nepali_win_35ms", "nepali_win_50ms"]
    win_df = nep[nep["config"].isin(win_cfgs)].sort_values("win_ms")
    if not win_df.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        y = win_df["test_cer_mean"] * 100
        yerr = win_df["test_cer_std"].fillna(0) * 100
        ax.errorbar(win_df["win_ms"], y, yerr=yerr, marker="o", linewidth=2, capsize=4, label="Overall Test CER")
        ax.plot(win_df["win_ms"], win_df["asp_breathy_cer_mean"] * 100, marker="s", linestyle="--", label="Aspirated/Breathy Stop Words")
        ax.plot(win_df["win_ms"], win_df["other_cer_mean"] * 100, marker="^", linestyle=":", label="Other Words")
        ax.set_xlabel("STFT Window Length (ms)")
        ax.set_ylabel("Character Error Rate (%)")
        ax.set_title("Nepali ASR: Window Length vs. CER & Stop Contrast")
        ax.set_xticks(win_df["win_ms"])
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / "nepali_window_length_cer.png", dpi=150)
        plt.close(fig)

    # Plot 2: All Nepali Front-End Configs (bar chart)
    if not nep.empty:
        nep_sorted = nep.sort_values("test_cer_mean")
        fig, ax = plt.subplots(figsize=(9, 5))
        labels = nep_sorted["config"].str.replace("nepali_", "", regex=False)
        ax.barh(labels, nep_sorted["test_cer_mean"] * 100, xerr=nep_sorted["test_cer_std"].fillna(0) * 100, capsize=3)
        ax.set_xlabel("Test CER (%) — lower is better")
        ax.set_title("Nepali Front-End Sweep Comparison (mean ± std over seeds)")
        ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / "nepali_sweep_comparison.png", dpi=150)
        plt.close(fig)

    # Plot 3: Front-end Compute Cost (s/hr) vs Test CER
    if not nep.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(nep["sec_per_hr"], nep["test_cer_mean"] * 100, s=70)
        for _, row in nep.iterrows():
            ax.annotate(
                row["config"].replace("nepali_", ""),
                (row["sec_per_hr"], row["test_cer_mean"] * 100),
                fontsize=7,
                xytext=(4, 2),
                textcoords="offset points",
            )
        ax.set_xlabel("Feature-Extraction Cost (seconds per hour of audio)")
        ax.set_ylabel("Test CER (%)")
        ax.set_title("Nepali ASR: Accuracy vs. Front-End Compute Cost")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / "nepali_cost_vs_cer.png", dpi=150)
        plt.close(fig)

    # Plot 4: Newari Scratch vs Transfer
    new = summary[summary["dataset"] == "nwacha_muna_newari"].copy()
    if not new.empty:
        new_sorted = new.sort_values("test_cer_mean")
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = new_sorted["config"].str.replace("newari_", "", regex=False)
        ax.barh(labels, new_sorted["test_cer_mean"] * 100, xerr=new_sorted["test_cer_std"].fillna(0) * 100, capsize=3)
        ax.set_xlabel("Test CER (%) — lower is better")
        ax.set_title("Newari (Nwāchā Munā): Scratch vs. Nepali Transfer")
        ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / "newari_scratch_vs_transfer.png", dpi=150)
        plt.close(fig)

    print(f"Saved tables to {out_dir}/ and plots to {plot_dir}/")


if __name__ == "__main__":
    main()
