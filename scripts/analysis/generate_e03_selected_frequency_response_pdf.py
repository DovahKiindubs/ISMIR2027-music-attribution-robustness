#!/usr/bin/env python3
"""Reproducible Matplotlib figure of nine successful CLAP FIR attacks.

Run with NumPy, SciPy, and Matplotlib installed:
    python scripts/analysis/generate_e03_selected_frequency_response_pdf.py

Selection uses final-success reports, not optimizer-success flags. Per scorer,
choose the observations nearest to the linearly interpolated SNR quartiles;
break ties lexicographically by segment ID. Do not select by curve appearance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from scipy.signal import freqz


ROOT = Path(__file__).resolve().parents[2]
INPUT_ROOT = ROOT / "outputs/robustness_v2/attacks/E03_budgeted_scorer_local"
SCORERS = (("proto", "Proto"), ("gmm_diag", "GMM (diag)"), ("gmm_full", "GMM (full)"))
QUANTILES = (0.25, 0.50, 0.75)
QUANTILE_LABELS = ("Q25", "Q50", "Q75")
COLORS = ("#0072B2", "#D55E00", "#009E73")
LINESTYLES = ("-", (0, (5, 2.2)), (0, (1.3, 1.6)))


def read_successes(directory: Path, scorer: str) -> tuple[list[dict], dict]:
    run = json.loads((directory / "run.json").read_text())
    args = run["args"]
    assert args["target_sr"] == 48000
    assert args["kernel_size"] == 17
    assert args["budget_db"] == 12
    assert args["scorer"] == scorer and args["target_class"] == "near"
    rows = []
    reports = sorted(directory.glob("*/report.json"))
    assert len(reports) == run["num_completed"] == 1043
    for report_path in reports:
        row = json.loads(report_path.read_text())
        assert row["status"] == "ok", report_path
        assert row["scorer"] == scorer and row["budget_db"] == 12
        assert row["manifest_rank_match"] is True
        assert row["attack_success"] == (row["after_target_rank"] == 1)
        assert row["manifest_sha256"] == run["manifest_sha256"]
        if not row["attack_success"]:
            continue
        if not np.isfinite(row["snr_db"]):
            raise ValueError(f"Non-finite successful-attack SNR: {report_path}")
        assert 2 <= row["before_target_rank"] <= 10
        row["report_path"] = report_path
        row["kernel_path"] = report_path.with_name("kernel.npy")
        rows.append(row)
    assert len(rows) == run["num_success"]
    assert len({row["segment_id"] for row in rows}) == len(rows)
    return rows, run


def select_examples(rows: list[dict]) -> list[tuple[float, dict]]:
    snrs = np.array([row["snr_db"] for row in rows], dtype=np.float64)
    target_values = np.quantile(snrs, QUANTILES, method="linear")
    selected = [
        (float(target), min(rows, key=lambda row: (abs(row["snr_db"] - target), row["segment_id"])))
        for target in target_values
    ]
    assert len({row["segment_id"] for _, row in selected}) == 3
    return selected


def magnitude_db(kernel: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    _, response = freqz(kernel, worN=frequencies, fs=48000)
    return 20 * np.log10(np.maximum(np.abs(response), np.finfo(float).tiny))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/robustness_v2/analysis/figures")
    parser.add_argument("--attack-root", type=Path, default=INPUT_ROOT)
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "e03_selected_fir_responses"

    # Include exact band endpoints. The dense linear grid checks for peaks that
    # the original 4096-point budget metric may have undersampled.
    frequencies = np.geomspace(20.0, 20000.0, 4096)
    audit_frequencies = np.linspace(20.0, 20000.0, 65537)
    impulse = np.zeros(17)
    impulse[8] = 1
    np.testing.assert_allclose(magnitude_db(impulse, frequencies), 0, atol=1e-12)
    audit = {"encoder": "CLAP", "budget_db": 12, "sample_rate": 48000,
             "kernel_size": 17, "selection": "Nearest to linearly interpolated successful-attack SNR quartiles; ties by segment_id",
             "dense_check_points": len(audit_frequencies), "scorers": {}}
    plot_data = []

    for scorer, title in SCORERS:
        directory = args.attack_root / scorer / "near_budget_12db"
        rows, run = read_successes(directory, scorer)
        selected = []
        curves = []
        for label, (target, row) in zip(QUANTILE_LABELS, select_examples(rows)):
            kernel = np.load(row["kernel_path"], allow_pickle=False)
            assert kernel.shape == (17,) and np.isfinite(kernel).all()
            kernel = kernel.astype(np.float64)
            np.testing.assert_allclose(np.sum((kernel - impulse) ** 2), row["kernel_l2_sq"], rtol=2e-5, atol=1e-7)
            curve = magnitude_db(kernel, frequencies)
            dense_curve = magnitude_db(kernel, audit_frequencies)
            dense_peak = float(np.max(np.abs(dense_curve)))
            # Independently check the stored metric on its original FFT grid.
            fft_frequencies = np.fft.rfftfreq(4096, 1 / 48000)
            mask = (fft_frequencies >= 20) & (fft_frequencies <= 20000)
            fft_db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(kernel, 4096)), 1e-8))
            fft_peak = float(np.max(np.abs(fft_db[mask])))
            np.testing.assert_allclose(fft_peak, row["budget_peak_db"], atol=2e-5, rtol=0)
            # Never silently replace a selected example or alter its coefficients.
            if dense_peak > 12.01:
                raise ValueError(f"Selected kernel exceeds budget by >0.01 dB on dense grid: {scorer}/{row['segment_id']}: {dense_peak:.6f}")
            record = {
                "quantile": label, "quantile_snr_db": target,
                "snr_db": row["snr_db"], "segment_id": row["segment_id"],
                "target_artist": row["target_artist"], "label": row["label"],
                "before_target_rank": row["before_target_rank"], "after_target_rank": row["after_target_rank"],
                "clipping_fraction": row["clipping_fraction"],
                "recorded_budget_peak_db": row["budget_peak_db"], "dense_budget_peak_db": dense_peak,
                "dense_budget_overshoot_db": max(0.0, dense_peak - 12),
                "kernel_path": os.path.relpath(row["kernel_path"].resolve(), ROOT),
                "kernel_sha256": hashlib.sha256(row["kernel_path"].read_bytes()).hexdigest(),
                "report_path": os.path.relpath(row["report_path"].resolve(), ROOT),
                "report_sha256": hashlib.sha256(row["report_path"].read_bytes()).hexdigest(),
            }
            selected.append(record)
            curves.append(curve)
            print(f"{scorer:8} {label}: SNR {row['snr_db']:7.3f} dB, rank {row['before_target_rank']} -> 1, dense peak {dense_peak:.6f} dB")
        audit["scorers"][scorer] = {"n": len(rows), "n_all": run["num_completed"],
                                      "manifest_sha256": run["manifest_sha256"], "selected": selected}
        plot_data.append((title, selected, curves))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2, "axes.linewidth": 0.65,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.95), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.978, bottom=0.36, top=0.89, wspace=0.17)
    for index, (ax, (title, selected, curves)) in enumerate(zip(axes, plot_data)):
        ax.set_title(f"({chr(97 + index)}) {title}", pad=8)
        ax.set_xscale("log")
        ax.set_xlim(20, 20000)
        ax.set_ylim(-13, 13)
        ax.xaxis.set_major_locator(FixedLocator([20, 100, 1000, 20000]))
        ax.xaxis.set_major_formatter(FixedFormatter(["20", "100", "1k", "20k"]))
        ax.xaxis.set_minor_locator(NullLocator())
        # Keep endpoint labels inside each panel, including the PDF right edge.
        ax.get_xticklabels()[0].set_horizontalalignment("left")
        ax.get_xticklabels()[-1].set_horizontalalignment("right")
        ax.set_yticks([-12, -6, 0, 6, 12])
        ax.tick_params(length=3, width=0.65)
        ax.grid(axis="x", color="0.90", linewidth=0.45)
        ax.axhline(0, color="0.68", linewidth=0.65, zorder=1)
        for limit in (-12, 12):
            ax.axhline(limit, color="0.50", linestyle=(0, (4, 3)), linewidth=0.75, zorder=1)
        for color, style, record, curve in zip(COLORS, LINESTYLES, selected, curves):
            label = f"{record['quantile']}: {record['snr_db']:.2f} dB; {record['before_target_rank']}" + r"$\to$" + "1"
            ax.plot(frequencies, curve, color=color, linestyle=style, linewidth=1.25, label=label, zorder=3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), frameon=False,
                  handlelength=2.8, handletextpad=0.7, labelspacing=0.5, borderaxespad=0)
    axes[0].set_ylabel("Magnitude response (dB)", labelpad=5)
    fig.text(0.543, 0.255, "Frequency (Hz)", ha="center", va="center", fontsize=8.5)
    fig.savefig(stem.with_suffix(".pdf"), metadata={
        "Title": "Selected successful CLAP FIR magnitude responses",
        "Subject": "Three scorers; final 17-tap FIR kernels; 12-dB budget; successful-attack SNR quartiles",
        "Creator": "Matplotlib; scripts/analysis/generate_e03_selected_frequency_response_pdf.py",
    })
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    plt.close(fig)
    stem.with_suffix(".json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
