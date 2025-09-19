from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def windowed_anomaly_plot(daily_agg: pd.DataFrame, window: int, out_dir: Path) -> pd.DataFrame:
    anomalies = daily_agg[np.abs(daily_agg[f'z_score_{window}']) > 3].copy()
    fig, ax = plt.subplots(figsize=(20, 10))
    ax.plot(daily_agg['eff_gas_day'], daily_agg['log_signed_total'], alpha=0.7, linewidth=1, label='Log Daily Net Flow', color='blue')
    ax.plot(daily_agg['eff_gas_day'], daily_agg[f'log_rolling_{window}_mean'], color='green', linewidth=3, label=f'{window}-Day Log Rolling Mean')
    upper_2sigma = daily_agg[f'log_rolling_{window}_mean'] + 2 * daily_agg[f'log_rolling_{window}_std']
    lower_2sigma = daily_agg[f'log_rolling_{window}_mean'] - 2 * daily_agg[f'log_rolling_{window}_std']
    ax.fill_between(daily_agg['eff_gas_day'], lower_2sigma, upper_2sigma, alpha=0.2, color='green', label='±2σ Band')
    upper_3sigma = daily_agg[f'log_rolling_{window}_mean'] + 3 * daily_agg[f'log_rolling_{window}_std']
    lower_3sigma = daily_agg[f'log_rolling_{window}_mean'] - 3 * daily_agg[f'log_rolling_{window}_std']
    ax.plot(daily_agg['eff_gas_day'], upper_3sigma, 'r--', alpha=0.7, label='3σ Threshold')
    ax.plot(daily_agg['eff_gas_day'], lower_3sigma, 'r--', alpha=0.7)
    if not anomalies.empty:
        ax.scatter(anomalies['eff_gas_day'], anomalies['log_signed_total'], color='red', s=100, zorder=5, alpha=0.9, label=f'{window}-Day Anomalies (n={len(anomalies)})')
    ax.set_title(f'{window}-Day Rolling Window Anomaly Detection')
    ax.set_xlabel('Date')
    ax.set_ylabel('Log Daily Net Flow')
    ax.legend()
    ax.grid(True, alpha=0.3)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_dir / f'{window}day_anomaly_detection.png', bbox_inches='tight')
    plt.close()
    return anomalies


def diagnostic_june_2023(daily_agg: pd.DataFrame, window: int, out_dir: Path) -> None:
    june_data = daily_agg[(daily_agg['eff_gas_day'] >= '2023-06-01') & (daily_agg['eff_gas_day'] <= '2023-06-30')]
    fig, axes = plt.subplots(3, 1, figsize=(20, 15))
    axes[0].plot(june_data['eff_gas_day'], june_data['log_signed_total'], linewidth=2, color='blue', label='Log Daily Net Flow')
    axes[0].axvline(pd.to_datetime('2023-06-12'), color='red', linestyle='--', linewidth=2)
    axes[0].axvline(pd.to_datetime('2023-06-16'), color='red', linestyle='--', linewidth=2)
    axes[0].set_title('June 2023: Log Daily Net Flow')
    axes[0].set_ylabel('Log Net Flow')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(june_data['eff_gas_day'], june_data['log_signed_total'], linewidth=2, color='blue', label='Log Daily Net Flow')
    axes[1].plot(june_data['eff_gas_day'], june_data[f'log_rolling_{window}_mean'], linewidth=3, color='green', label=f'{window}-Day Log Rolling Mean')
    upper_2sigma = june_data[f'log_rolling_{window}_mean'] + 2 * june_data[f'log_rolling_{window}_std']
    lower_2sigma = june_data[f'log_rolling_{window}_mean'] - 2 * june_data[f'log_rolling_{window}_std']
    axes[1].fill_between(june_data['eff_gas_day'], lower_2sigma, upper_2sigma, alpha=0.3, color='green', label='±2σ Band')
    axes[1].axvline(pd.to_datetime('2023-06-12'), color='red', linestyle='--', linewidth=2)
    axes[1].axvline(pd.to_datetime('2023-06-16'), color='red', linestyle='--', linewidth=2)
    axes[1].set_title(f'{window}-Day Log Rolling Window Analysis')
    axes[1].set_ylabel('Log Net Flow')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[2].plot(june_data['eff_gas_day'], june_data[f'z_score_{window}'], linewidth=2, color='purple', label=f'{window}-Day Z-Score')
    axes[2].axhline(3, color='red'); axes[2].axhline(-3, color='red'); axes[2].axhline(2, color='orange', linestyle='--'); axes[2].axhline(-2, color='orange', linestyle='--')
    axes[2].axvline(pd.to_datetime('2023-06-12'), color='red', linestyle='--', linewidth=2)
    axes[2].axvline(pd.to_datetime('2023-06-16'), color='red', linestyle='--', linewidth=2)
    axes[2].set_title('Z-Score Analysis: June 12-16, 2023 Focus')
    axes[2].set_ylabel('Z-Score'); axes[2].set_xlabel('Date')
    axes[2].legend(); axes[2].grid(True, alpha=0.3)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_dir / 'diagnostic_june_2023.png', bbox_inches='tight')
    plt.close()


def rolling_window_only(daily_agg: pd.DataFrame, window: int, out_dir: Path) -> None:
    anomalies = daily_agg[np.abs(daily_agg[f'z_score_{window}']) > 3].copy()
    fig, ax = plt.subplots(figsize=(20, 10))
    ax.plot(daily_agg['eff_gas_day'], daily_agg['log_signed_total'], alpha=0.7, linewidth=1, label='Log Daily Net Flow', color='blue')
    ax.plot(daily_agg['eff_gas_day'], daily_agg[f'log_rolling_{window}_mean'], color='green', linewidth=3, label=f'{window}-Day Log Rolling Mean')
    upper_2sigma = daily_agg[f'log_rolling_{window}_mean'] + 2 * daily_agg[f'log_rolling_{window}_std']
    lower_2sigma = daily_agg[f'log_rolling_{window}_mean'] - 2 * daily_agg[f'log_rolling_{window}_std']
    ax.fill_between(daily_agg['eff_gas_day'], lower_2sigma, upper_2sigma, alpha=0.2, color='green', label='±2σ Band')
    if not anomalies.empty:
        ax.scatter(anomalies['eff_gas_day'], anomalies['log_signed_total'], color='red', s=80, zorder=5, alpha=0.9, label=f'{window}-Day Anomalies (n={len(anomalies)})', edgecolor='darkred', linewidth=2)
    ax.set_title(f'Rolling Window Only ({window}-day)')
    ax.set_xlabel('Date'); ax.set_ylabel('Log Daily Net Flow')
    ax.legend(); ax.grid(True, alpha=0.3)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_dir / f'rolling_window_only_{window}day.png', bbox_inches='tight')
    plt.close()
