from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.seasonal import seasonal_decompose


def yearly_trends_log(daily_agg: pd.DataFrame, df: pd.DataFrame, out_dir: Path) -> None:
    yearly_stats = df.groupby('year').agg({'signed_quantity': ['sum', 'count'], 'abs_quantity': 'sum'}).reset_index()
    yearly_stats.columns = ['year', 'signed_total', 'transaction_count', 'unsigned_total']
    signed_clipped = np.clip(yearly_stats['signed_total'], -1e10, 1e10)
    unsigned_clipped = np.clip(yearly_stats['unsigned_total'], 0, 1e10)
    yearly_stats['log_signed_total'] = np.sign(signed_clipped) * np.log(1 + np.abs(signed_clipped))
    yearly_stats['log_unsigned_total'] = np.sign(unsigned_clipped) * np.log(1 + unsigned_clipped)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    axes[0].bar(yearly_stats['year'], yearly_stats['log_signed_total'], alpha=0.7, color='blue')
    axes[0].set_title('Annual Net Flow (Log Scale)')
    axes[0].set_ylabel('Log Net Flow')
    axes[0].set_xlabel('Year')
    axes[1].bar(yearly_stats['year'], yearly_stats['log_unsigned_total'], alpha=0.7, color='orange')
    axes[1].set_title('Annual Total Volume (Log Scale)')
    axes[1].set_ylabel('Log Total Volume')
    axes[1].set_xlabel('Year')
    axes[2].bar(yearly_stats['year'], yearly_stats['transaction_count'], alpha=0.7, color='green')
    axes[2].set_title('Annual Transaction Count')
    axes[2].set_ylabel('Number of Transactions')
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / 'yearly_trends_log.png', bbox_inches='tight')
    plt.close()


def seasonal_patterns_log(df: pd.DataFrame, out_dir: Path) -> None:
    seasonal_stats = df.groupby(['season', 'year']).agg({'signed_quantity': 'sum', 'abs_quantity': 'sum'}).reset_index()
    signed_clipped = np.clip(seasonal_stats['signed_quantity'], -1e10, 1e10)
    unsigned_clipped = np.clip(seasonal_stats['abs_quantity'], 0, 1e10)
    seasonal_stats['log_signed_quantity'] = np.sign(signed_clipped) * np.log(1 + np.abs(signed_clipped))
    seasonal_stats['log_abs_quantity'] = np.sign(unsigned_clipped) * np.log(1 + unsigned_clipped)
    import seaborn as sns
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    season_order = ['Winter', 'Spring', 'Summer', 'Fall']
    sns.boxplot(data=seasonal_stats, x='season', y='log_signed_quantity', order=season_order, ax=axes[0])
    axes[0].set_title('Log Net Flow by Season')
    axes[0].set_ylabel('Log Net Flow')
    sns.boxplot(data=seasonal_stats, x='season', y='log_abs_quantity', order=season_order, ax=axes[1])
    axes[1].set_title('Log Total Volume by Season')
    axes[1].set_ylabel('Log Total Volume')
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / 'seasonal_patterns_log.png', bbox_inches='tight')
    plt.close()


def monthly_trends_log(df: pd.DataFrame, out_dir: Path) -> None:
    monthly_trends = df.groupby(['year', 'month']).agg({'signed_quantity': 'sum', 'abs_quantity': 'sum'}).reset_index()
    signed_clipped = np.clip(monthly_trends['signed_quantity'], -1e10, 1e10)
    unsigned_clipped = np.clip(monthly_trends['abs_quantity'], 0, 1e10)
    monthly_trends['log_signed_quantity'] = np.sign(signed_clipped) * np.log(1 + np.abs(signed_clipped))
    monthly_trends['log_abs_quantity'] = np.sign(unsigned_clipped) * np.log(1 + unsigned_clipped)
    monthly_trends['date'] = pd.to_datetime(monthly_trends[['year', 'month']].assign(day=1))
    fig, axes = plt.subplots(2, 1, figsize=(20, 12))
    axes[0].plot(monthly_trends['date'], monthly_trends['log_signed_quantity'], marker='o', linewidth=2, markersize=4, color='blue')
    axes[0].set_title('Monthly Log Net Flow Trends')
    axes[0].set_ylabel('Log Net Flow')
    axes[1].plot(monthly_trends['date'], monthly_trends['log_abs_quantity'], marker='o', linewidth=2, markersize=4, color='orange')
    axes[1].set_title('Monthly Log Total Volume Trends')
    axes[1].set_ylabel('Log Total Volume')
    axes[1].set_xlabel('Date')
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / 'monthly_trends_log.png', bbox_inches='tight')
    plt.close()


def daily_overview_log(daily_agg: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    axes[0,0].plot(daily_agg['eff_gas_day'], daily_agg['log_signed_total'], alpha=0.7, linewidth=1, color='blue')
    axes[0,0].set_title('Daily Log Net Flow')
    axes[0,1].plot(daily_agg['eff_gas_day'], daily_agg['log_unsigned_total'], color='orange', alpha=0.7, linewidth=1)
    axes[0,1].set_title('Daily Log Total Volume')
    axes[1,0].plot(daily_agg['eff_gas_day'], daily_agg['transaction_count'], color='green', alpha=0.7, linewidth=1)
    axes[1,0].set_title('Daily Transaction Count')
    axes[1,1].plot(daily_agg['eff_gas_day'], daily_agg['unique_pipelines'], color='red', alpha=0.7, linewidth=1)
    axes[1,1].set_title('Active Pipelines per Day')
    for ax in axes.flat:
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / 'daily_overview_log.png', bbox_inches='tight')
    plt.close()


def time_series_decomposition_log(daily_agg: pd.DataFrame, out_dir: Path) -> None:
    full_date_range = pd.date_range(start=daily_agg['eff_gas_day'].min(), end=daily_agg['eff_gas_day'].max(), freq='D')
    ts_data = pd.DataFrame({'eff_gas_day': full_date_range})
    ts_data = ts_data.merge(daily_agg[['eff_gas_day', 'log_signed_total']], on='eff_gas_day', how='left')
    ts_data['log_signed_total'] = ts_data['log_signed_total'].fillna(method='ffill').fillna(0)
    ts_data = ts_data.set_index('eff_gas_day')
    decomposition = seasonal_decompose(ts_data['log_signed_total'], model='additive', period=365)
    fig, axes = plt.subplots(4, 1, figsize=(20, 16))
    decomposition.observed.plot(ax=axes[0], title='Observed Log Daily Net Flow')
    axes[1].plot(decomposition.trend, label='Trend')
    axes[1].set_title('Long-term Trend Component (Log)')
    axes[2].plot(decomposition.seasonal, label='Seasonal')
    axes[2].set_title('Seasonal Component (Log)')
    axes[3].plot(decomposition.resid, label='Residual')
    axes[3].set_title('Residual Component (Log)')
    axes[3].set_xlabel('Date')
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / 'time_series_decomposition_log.png', bbox_inches='tight')
    plt.close()
