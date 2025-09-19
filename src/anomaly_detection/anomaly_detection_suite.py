#!/usr/bin/env python3
"""
Run multiple anomaly detectors on the same daily log netflow series used by the 30-day plot,
and save one PNG per algorithm to results/anomaly_detection/.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shared.paths import get_repo_root, src_dir

REPO_ROOT = get_repo_root()
SRC_DIR = src_dir()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Import analyzer (for consistent data prep) and detectors
from utils.analyzer import WindowedTemporalAnalyzer
from detect_anomalies import (
    rolling_zscore,
    page_hinkley,
    ruptures_pelt,
    prophet_residual_test,
    Prophet,  # may be None
)

OUT_DIR = REPO_ROOT / "results" / "anomaly_detection"


def ensure_analyzer_daily_agg(window_days: int = 30) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Build the daily log series and its 30-day log rolling mean/std to match the 30-day figure context.
    Returns:
      s: pd.Series of log_signed_total indexed by date
      roll_mean: pd.Series (log rolling mean)
      roll_std: pd.Series (log rolling std)
    """
    analyzer = WindowedTemporalAnalyzer(rolling_window=window_days)
    analyzer.load_and_prepare_data().create_daily_aggregations()

    df = analyzer.daily_agg.copy()
    df = df.sort_values("eff_gas_day")
    s = df.set_index("eff_gas_day")["log_signed_total"].astype(float)

    roll_mean = df.set_index("eff_gas_day")[f"log_rolling_{window_days}_mean"].astype(float)
    roll_std = df.set_index("eff_gas_day")[f"log_rolling_{window_days}_std"].astype(float)
    return s, roll_mean, roll_std


def plot_base(ax, dates: pd.Index, series_vals: pd.Series, roll_mean: pd.Series, roll_std: pd.Series, title: str, series_label: str, ylabel: str):
    ax.plot(dates, series_vals.values, alpha=0.7, linewidth=1.0, color="blue", label=series_label)
    ax.plot(dates, roll_mean.values, color="green", linewidth=2.5, label=f"30-Day Rolling Mean")

    upper_2sigma = roll_mean + 2.0 * roll_std
    lower_2sigma = roll_mean - 2.0 * roll_std
    ax.fill_between(dates, lower_2sigma.values, upper_2sigma.values, alpha=0.20, color="green", label="±2σ Band")

    upper_3sigma = roll_mean + 3.0 * roll_std
    lower_3sigma = roll_mean - 3.0 * roll_std
    ax.plot(dates, upper_3sigma.values, "r--", alpha=0.7, label="3σ Threshold")
    ax.plot(dates, lower_3sigma.values, "r--", alpha=0.7)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)


def save_fig(fig, filename: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def run_rolling_zscore(s: pd.Series, roll_mean: pd.Series, roll_std: pd.Series, window_days: int = 30):
    flags = rolling_zscore(s, window=window_days, z=3.0, consec=1).fillna(False)
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_base(ax, s.index, s, roll_mean, roll_std, f"Rolling z-score anomalies (window={window_days}, z=3)", "Log Daily Net Flow", "Log Daily Net Flow")
    if flags.any():
        ax.scatter(s.index[flags], s[flags], color="red", s=80, zorder=5, alpha=0.9, label=f"Anomalies (n={int(flags.sum())})", edgecolor="darkred", linewidth=1)
    ax.legend()
    save_fig(fig, "rolling_zscore.png")


def run_page_hinkley(s: pd.Series, roll_mean: pd.Series, roll_std: pd.Series):
    flags = page_hinkley(s, delta=0.005, lam=50.0, alpha=0.9999).fillna(False)
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_base(ax, s.index, s, roll_mean, roll_std, "Page-Hinkley mean-shift detections", "Log Daily Net Flow", "Log Daily Net Flow")
    if flags.any():
        ax.scatter(s.index[flags], s[flags], color="red", s=90, zorder=5, marker="v", alpha=0.95, label=f"Page-Hinkley (n={int(flags.sum())})", edgecolor="darkred", linewidth=1)
    ax.legend()
    save_fig(fig, "page_hinkley.png")


def run_ruptures_pelt(s: pd.Series, roll_mean: pd.Series, roll_std: pd.Series):
    cp_idx = ruptures_pelt(s, model="rbf", pen=5e5) or []
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_base(ax, s.index, s, roll_mean, roll_std, "ruptures PELT change points", "Log Daily Net Flow", "Log Daily Net Flow")
    if cp_idx:
        ax.vlines(s.index[cp_idx], ymin=float(s.min()), ymax=float(s.max()), color="red", linestyles="dashed", label=f"Change points (n={len(cp_idx)})", alpha=0.6)
    ax.legend()
    save_fig(fig, "ruptures_pelt.png")


def run_prophet_residual(s: pd.Series, roll_mean: pd.Series, roll_std: pd.Series):
    if Prophet is None:
        # Prophet not available; skip producing a file.
        return
    df = pd.DataFrame({"date": s.index, "value": s.values})
    flags = prophet_residual_test(df, date_col="date", value_col="value", interval_width=0.95, min_run=3)
    if flags is None:
        return
    flags = flags.reindex(s.index).fillna(False)
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_base(ax, s.index, s, roll_mean, roll_std, "Prophet sustained residual anomalies", "Log Daily Net Flow", "Log Daily Net Flow")
    if flags.any():
        ax.scatter(s.index[flags], s[flags], color="red", s=90, zorder=5, marker="x", alpha=0.95, label=f"Prophet residual (n={int(flags.sum())})", edgecolor="darkred", linewidth=1)
    ax.legend()
    save_fig(fig, "prophet_residual.png")


def build_analyzer_and_series(window_days: int = 30):
    analyzer = WindowedTemporalAnalyzer(rolling_window=window_days)
    analyzer.load_and_prepare_data().create_daily_aggregations()

    df = analyzer.daily_agg.copy().sort_values("eff_gas_day")
    # Log series (existing context)
    s_log = df.set_index("eff_gas_day")["log_signed_total"].astype(float)
    roll_mean_log = df.set_index("eff_gas_day")[f"log_rolling_{window_days}_mean"].astype(float)
    roll_std_log = df.set_index("eff_gas_day")[f"log_rolling_{window_days}_std"].astype(float)

    return analyzer, df, s_log, roll_mean_log, roll_std_log


def series_with_roll(series: pd.Series, window_days: int = 30):
    s = series.astype(float)
    roll_mean = s.rolling(window=window_days, center=True).mean()
    roll_std = s.rolling(window=window_days, center=True).std()
    return s, roll_mean, roll_std


def run_all_algorithms_for_series(series_name: str, s: pd.Series, roll_mean: pd.Series, roll_std: pd.Series, series_label: str, ylabel: str):
    # Rolling z-score
    flags = rolling_zscore(s, window=30, z=3.0, consec=1).fillna(False)
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_base(ax, s.index, s, roll_mean, roll_std, f"Rolling z-score anomalies (window=30, z=3)", series_label, ylabel)
    if flags.any():
        ax.scatter(s.index[flags], s[flags], color="red", s=80, zorder=5, alpha=0.9, label=f"Anomalies (n={int(flags.sum())})", edgecolor="darkred", linewidth=1)
    ax.legend()
    save_fig(fig, f"rolling_zscore_{series_name}.png")

    # Page-Hinkley
    ph = page_hinkley(s, delta=0.005, lam=50.0, alpha=0.9999).fillna(False)
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_base(ax, s.index, s, roll_mean, roll_std, "Page-Hinkley mean-shift detections", series_label, ylabel)
    if ph.any():
        ax.scatter(s.index[ph], s[ph], color="red", s=90, zorder=5, marker="v", alpha=0.95, label=f"Page-Hinkley (n={int(ph.sum())})", edgecolor="darkred", linewidth=1)
    ax.legend()
    save_fig(fig, f"page_hinkley_{series_name}.png")

    # ruptures PELT
    cp_idx = ruptures_pelt(s, model="rbf", pen=5e5) or []
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_base(ax, s.index, s, roll_mean, roll_std, "ruptures PELT change points", series_label, ylabel)
    if cp_idx:
        ax.vlines(s.index[cp_idx], ymin=float(s.min()), ymax=float(s.max()), color="red", linestyles="dashed", label=f"Change points (n={len(cp_idx)})", alpha=0.6)
    ax.legend()
    save_fig(fig, f"ruptures_pelt_{series_name}.png")

    # Prophet residuals (optional)
    if Prophet is not None:
        df_tmp = pd.DataFrame({"date": s.index, "value": s.values})
        pf = prophet_residual_test(df_tmp, date_col="date", value_col="value", interval_width=0.95, min_run=3)
        if pf is not None:
            pf = pf.reindex(s.index).fillna(False)
            fig, ax = plt.subplots(figsize=(20, 10))
            plot_base(ax, s.index, s, roll_mean, roll_std, "Prophet sustained residual anomalies", series_label, ylabel)
            if pf.any():
                ax.scatter(s.index[pf], s[pf], color="red", s=90, zorder=5, marker="x", alpha=0.95, label=f"Prophet residual (n={int(pf.sum())})", edgecolor="darkred", linewidth=1)
            ax.legend()
            save_fig(fig, f"prophet_residual_{series_name}.png")


def main():
    # Build analyzer and log series matching 30day context
    analyzer, df, s_log, roll_mean_log, roll_std_log = build_analyzer_and_series(window_days=30)

    # Keep existing outputs for log series without suffix
    run_rolling_zscore(s_log, roll_mean_log, roll_std_log, window_days=30)
    run_page_hinkley(s_log, roll_mean_log, roll_std_log)
    run_ruptures_pelt(s_log, roll_mean_log, roll_std_log)
    run_prophet_residual(s_log, roll_mean_log, roll_std_log)

    # Additional series
    idx = df["eff_gas_day"]

    # 1) Daily netflow (raw, not log): signed_total
    s_net_raw, mu_net_raw, sd_net_raw = series_with_roll(df.set_index("eff_gas_day")["signed_total"], window_days=30)
    run_all_algorithms_for_series(
        series_name="netflow_raw",
        s=s_net_raw,
        roll_mean=mu_net_raw,
        roll_std=sd_net_raw,
        series_label="Daily Net Flow (Raw)",
        ylabel="Daily Net Flow",
    )

    # 2) Signed quantity sum (rec_del_sign * scheduled_quantity) — equals signed_total in daily_agg
    s_signed_sum, mu_signed_sum, sd_signed_sum = series_with_roll(df.set_index("eff_gas_day")["signed_total"], window_days=30)
    run_all_algorithms_for_series(
        series_name="signed_quantity_sum",
        s=s_signed_sum,
        roll_mean=mu_signed_sum,
        roll_std=sd_signed_sum,
        series_label="Signed Quantity Sum (rec_del_sign * scheduled_quantity)",
        ylabel="Signed Quantity Sum",
    )

    # 3) Scheduled quantity sum (unsigned total)
    s_sched_sum, mu_sched_sum, sd_sched_sum = series_with_roll(df.set_index("eff_gas_day")["unsigned_total"], window_days=30)
    run_all_algorithms_for_series(
        series_name="scheduled_quantity_sum",
        s=s_sched_sum,
        roll_mean=mu_sched_sum,
        roll_std=sd_sched_sum,
        series_label="Scheduled Quantity Sum",
        ylabel="Scheduled Quantity",
    )

    print(f"Saved algorithm PNGs to: {OUT_DIR}")


if __name__ == "__main__":
    main()


