#!/usr/bin/env python3
"""
Phase 3.2: Temporal Pattern Analysis Tool
Analytics Orchestration System - Natural Gas Pipeline Data

Provides comprehensive temporal pattern analysis including:
- Monthly/seasonal volume trends
- Daily pattern analysis within gas day cycles
- Year-over-year growth/decline analysis
- Temporal volume distribution patterns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.utils.paths import get_repo_root, results_dir, get_canonical_data_file
import json
from datetime import datetime, timedelta
import warnings
from scipy import stats
import calendar
warnings.filterwarnings('ignore')

# Configuration (canonical-first)
DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "eda/phase3-2_temporal_patterns"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Plotting configuration
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['figure.max_open_warning'] = 0
plt.ioff()

def analyze_temporal_patterns():
    """Phase 3.2: Complete temporal pattern analysis."""
    
    print("📅 Phase 3.2: Temporal Pattern Analysis Tool")
    print("=" * 60)
    
    # Load data
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    analytical_cols = [col for col in df.columns if col not in excluded_cols]
    df = df[analytical_cols].copy()
    
    # Convert date column
    df['eff_gas_day'] = pd.to_datetime(df['eff_gas_day'])
    df = df.dropna(subset=['eff_gas_day', 'scheduled_quantity'])
    
    print(f"📊 Dataset: {len(df):,} records × {len(df.columns)} analytical columns")
    print(f"📅 Date Range: {df['eff_gas_day'].min()} to {df['eff_gas_day'].max()}")
    
    # Initialize results
    results = {}
    metadata = {
        'phase': '3.2',
        'title': 'Temporal Pattern Analysis',
        'generated_at': datetime.now().isoformat(),
        'total_records': len(df),
        'date_range': {
            'start': df['eff_gas_day'].min().isoformat(),
            'end': df['eff_gas_day'].max().isoformat(),
            'days': (df['eff_gas_day'].max() - df['eff_gas_day'].min()).days
        }
    }
    
    # Add temporal features
    df['year'] = df['eff_gas_day'].dt.year
    df['month'] = df['eff_gas_day'].dt.month
    df['day_of_year'] = df['eff_gas_day'].dt.dayofyear
    df['day_of_week'] = df['eff_gas_day'].dt.dayofweek
    df['week_of_year'] = df['eff_gas_day'].dt.isocalendar().week
    df['quarter'] = df['eff_gas_day'].dt.quarter
    
    # 1. Daily Volume Trends
    print("\n1️⃣ Daily Volume Trends")
    
    daily_volumes = df.groupby('eff_gas_day').agg({
        'scheduled_quantity': ['count', 'sum', 'mean', 'median', 'std']
    }).round(2)
    daily_volumes.columns = ['transaction_count', 'total_volume', 'mean_volume', 'median_volume', 'std_volume']
    daily_volumes = daily_volumes.reset_index()
    
    # Save daily data
    daily_volumes.to_csv(OUTPUT_DIR / "daily_volume_trends.csv", index=False)
    daily_volumes.to_excel(OUTPUT_DIR / "daily_volume_trends.xlsx", index=False)
    
    print(f"   Analyzed {len(daily_volumes)} unique days")
    print(f"   Average daily volume: {daily_volumes['total_volume'].mean():,.0f}")
    print(f"   Peak daily volume: {daily_volumes['total_volume'].max():,.0f}")
    
    # Plot daily trends
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    
    # Total volume over time
    ax1.plot(daily_volumes['eff_gas_day'], daily_volumes['total_volume'], alpha=0.7, linewidth=1)
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Total Daily Volume')
    ax1.set_title('Daily Total Volume Trends')
    ax1.tick_params(axis='x', rotation=45)
    
    # Transaction count over time
    ax2.plot(daily_volumes['eff_gas_day'], daily_volumes['transaction_count'], alpha=0.7, linewidth=1, color='orange')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Daily Transaction Count')
    ax2.set_title('Daily Transaction Count Trends')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "daily_volume_trends.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Monthly Seasonal Patterns
    print("\n2️⃣ Monthly Seasonal Patterns")
    
    monthly_volumes = df.groupby(['year', 'month']).agg({
        'scheduled_quantity': ['count', 'sum', 'mean']
    }).round(2)
    monthly_volumes.columns = ['transaction_count', 'total_volume', 'mean_volume']
    monthly_volumes = monthly_volumes.reset_index()
    
    # Overall monthly patterns (across all years)
    monthly_patterns = df.groupby('month').agg({
        'scheduled_quantity': ['count', 'sum', 'mean', 'std']
    }).round(2)
    monthly_patterns.columns = ['transaction_count', 'total_volume', 'mean_volume', 'std_volume']
    monthly_patterns['month_name'] = [calendar.month_name[i] for i in monthly_patterns.index]
    
    monthly_patterns.to_csv(OUTPUT_DIR / "monthly_seasonal_patterns.csv")
    monthly_patterns.to_excel(OUTPUT_DIR / "monthly_seasonal_patterns.xlsx")
    
    # Calculate seasonal variation
    seasonal_variation = (monthly_patterns['total_volume'].max() - monthly_patterns['total_volume'].min()) / monthly_patterns['total_volume'].mean() * 100
    results['seasonal_variation_percent'] = seasonal_variation
    
    print(f"   Seasonal variation: {seasonal_variation:.1f}%")
    print(f"   Peak month: {monthly_patterns.loc[monthly_patterns['total_volume'].idxmax(), 'month_name']}")
    print(f"   Low month: {monthly_patterns.loc[monthly_patterns['total_volume'].idxmin(), 'month_name']}")
    
    # Plot monthly patterns
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Monthly volume by month
    ax1.bar(monthly_patterns.index, monthly_patterns['total_volume'], alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Month')
    ax1.set_ylabel('Total Volume')
    ax1.set_title('Average Monthly Volume Patterns')
    ax1.set_xticks(monthly_patterns.index)
    ax1.set_xticklabels([calendar.month_abbr[i] for i in monthly_patterns.index])
    
    # Monthly transaction count
    ax2.bar(monthly_patterns.index, monthly_patterns['transaction_count'], alpha=0.7, color='orange', edgecolor='black')
    ax2.set_xlabel('Month')
    ax2.set_ylabel('Transaction Count')
    ax2.set_title('Average Monthly Transaction Count')
    ax2.set_xticks(monthly_patterns.index)
    ax2.set_xticklabels([calendar.month_abbr[i] for i in monthly_patterns.index])
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_seasonal_patterns.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 3.2-extra: Monthly trend by entity (top 6 small multiples)
    try:
        work = df[["entity_id", "eff_gas_day", "scheduled_quantity"]].dropna()
        work["month"] = pd.to_datetime(work["eff_gas_day"]).dt.to_period("M").dt.to_timestamp()
        top_ids = work["entity_id"].value_counts().head(20).index
        trend = (
            work[work["entity_id"].isin(top_ids)]
            .groupby(["entity_id", "month"])['scheduled_quantity']
            .sum()
            .reset_index()
        )
        trend.to_csv(OUTPUT_DIR / "monthly_trend_top_entities.csv", index=False)
        top6 = trend.groupby('entity_id')['scheduled_quantity'].sum().sort_values(ascending=False).head(6).index
        fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True)
        axes = axes.flatten()
        for i, eid in enumerate(top6):
            sub = trend[trend['entity_id'] == eid]
            axes[i].plot(sub['month'], sub['scheduled_quantity'], color='indigo')
            name_series = df[df['entity_id'] == eid]['entity_name_canonical'] if 'entity_name_canonical' in df.columns else pd.Series([str(eid)])
            name = name_series.mode().iloc[0] if not name_series.empty else str(eid)
            axes[i].set_title(f"{name} ({eid})")
            axes[i].set_ylabel('Scheduled quantity')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'monthly_trend_top6.png', dpi=200)
        plt.close()
    except Exception:
        pass
    
    # 3. Year-over-Year Analysis
    print("\n3️⃣ Year-over-Year Analysis")
    
    yearly_volumes = df.groupby('year').agg({
        'scheduled_quantity': ['count', 'sum', 'mean'],
        'eff_gas_day': 'nunique'
    }).round(2)
    yearly_volumes.columns = ['transaction_count', 'total_volume', 'mean_volume', 'unique_days']
    yearly_volumes['avg_daily_volume'] = yearly_volumes['total_volume'] / yearly_volumes['unique_days']
    
    # Calculate year-over-year growth
    yearly_volumes['yoy_volume_growth'] = yearly_volumes['total_volume'].pct_change() * 100
    yearly_volumes['yoy_transaction_growth'] = yearly_volumes['transaction_count'].pct_change() * 100
    
    yearly_volumes.to_csv(OUTPUT_DIR / "year_over_year_analysis.csv")
    yearly_volumes.to_excel(OUTPUT_DIR / "year_over_year_analysis.xlsx")
    
    results['yearly_analysis'] = yearly_volumes.to_dict('index')
    
    print(f"   Years analyzed: {len(yearly_volumes)}")
    for year in yearly_volumes.index:
        if not pd.isna(yearly_volumes.loc[year, 'yoy_volume_growth']):
            print(f"   {year}: {yearly_volumes.loc[year, 'yoy_volume_growth']:+.1f}% volume growth")
    
    # Plot year-over-year trends
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Yearly volume
    ax1.bar(yearly_volumes.index, yearly_volumes['total_volume'], alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Total Volume')
    ax1.set_title('Year-over-Year Total Volume')
    
    # YoY growth rates
    growth_data = yearly_volumes['yoy_volume_growth'].dropna()
    colors = ['green' if x >= 0 else 'red' for x in growth_data]
    ax2.bar(growth_data.index, growth_data.values, alpha=0.7, color=colors, edgecolor='black')
    ax2.set_xlabel('Year')
    ax2.set_ylabel('Volume Growth (%)')
    ax2.set_title('Year-over-Year Volume Growth Rate')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "year_over_year_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Day of Week Patterns
    print("\n4️⃣ Day of Week Patterns")
    
    dow_patterns = df.groupby('day_of_week').agg({
        'scheduled_quantity': ['count', 'sum', 'mean']
    }).round(2)
    dow_patterns.columns = ['transaction_count', 'total_volume', 'mean_volume']
    dow_patterns['day_name'] = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    dow_patterns.to_csv(OUTPUT_DIR / "day_of_week_patterns.csv")
    dow_patterns.to_excel(OUTPUT_DIR / "day_of_week_patterns.xlsx")
    
    # Weekend vs weekday analysis
    weekend_mask = df['day_of_week'].isin([5, 6])  # Saturday, Sunday
    weekend_avg = df[weekend_mask]['scheduled_quantity'].mean()
    weekday_avg = df[~weekend_mask]['scheduled_quantity'].mean()
    weekend_difference = ((weekend_avg - weekday_avg) / weekday_avg) * 100
    
    results['weekend_vs_weekday'] = {
        'weekend_avg_volume': weekend_avg,
        'weekday_avg_volume': weekday_avg,
        'difference_percent': weekend_difference
    }
    
    print(f"   Weekend vs weekday difference: {weekend_difference:+.1f}%")
    
    # Plot day of week patterns
    plt.figure(figsize=(12, 6))
    bars = plt.bar(dow_patterns['day_name'], dow_patterns['total_volume'], alpha=0.7, edgecolor='black')
    plt.xlabel('Day of Week')
    plt.ylabel('Total Volume')
    plt.title('Volume Patterns by Day of Week')
    plt.xticks(rotation=45)
    
    # Highlight weekends
    for i, bar in enumerate(bars):
        if i >= 5:  # Weekend days
            bar.set_color('lightcoral')
        else:
            bar.set_color('lightblue')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "day_of_week_patterns.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 5. Quarterly Analysis
    print("\n5️⃣ Quarterly Analysis")
    
    quarterly_volumes = df.groupby(['year', 'quarter']).agg({
        'scheduled_quantity': ['count', 'sum', 'mean']
    }).round(2)
    quarterly_volumes.columns = ['transaction_count', 'total_volume', 'mean_volume']
    quarterly_volumes = quarterly_volumes.reset_index()
    quarterly_volumes['quarter_label'] = quarterly_volumes['year'].astype(str) + '-Q' + quarterly_volumes['quarter'].astype(str)
    
    quarterly_volumes.to_csv(OUTPUT_DIR / "quarterly_analysis.csv", index=False)
    quarterly_volumes.to_excel(OUTPUT_DIR / "quarterly_analysis.xlsx", index=False)
    
    # Overall quarterly patterns
    overall_quarterly = df.groupby('quarter').agg({
        'scheduled_quantity': ['count', 'sum', 'mean']
    }).round(2)
    overall_quarterly.columns = ['transaction_count', 'total_volume', 'mean_volume']
    
    print(f"   Quarters analyzed: {len(quarterly_volumes)}")
    print(f"   Peak quarter (overall): Q{overall_quarterly['total_volume'].idxmax()}")
    print(f"   Low quarter (overall): Q{overall_quarterly['total_volume'].idxmin()}")
    
    # Plot quarterly trends
    plt.figure(figsize=(15, 6))
    plt.plot(range(len(quarterly_volumes)), quarterly_volumes['total_volume'], marker='o', alpha=0.7)
    plt.xlabel('Quarter')
    plt.ylabel('Total Volume')
    plt.title('Quarterly Volume Trends')
    plt.xticks(range(len(quarterly_volumes)), quarterly_volumes['quarter_label'], rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "quarterly_trends.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 6. Seasonal Decomposition Analysis
    print("\n6️⃣ Seasonal Decomposition Analysis")
    
    # Create weekly aggregation for smoother trends
    df['week_start'] = df['eff_gas_day'] - pd.to_timedelta(df['eff_gas_day'].dt.dayofweek, unit='d')
    weekly_volumes = df.groupby('week_start')['scheduled_quantity'].sum().reset_index()
    weekly_volumes = weekly_volumes.sort_values('week_start')
    
    # Calculate moving averages
    weekly_volumes['ma_4week'] = weekly_volumes['scheduled_quantity'].rolling(window=4, center=True).mean()
    weekly_volumes['ma_12week'] = weekly_volumes['scheduled_quantity'].rolling(window=12, center=True).mean()
    weekly_volumes['ma_52week'] = weekly_volumes['scheduled_quantity'].rolling(window=52, center=True).mean()
    
    weekly_volumes.to_csv(OUTPUT_DIR / "weekly_trends_with_moving_averages.csv", index=False)
    weekly_volumes.to_excel(OUTPUT_DIR / "weekly_trends_with_moving_averages.xlsx", index=False)
    
    # Plot seasonal decomposition
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    # Original data
    axes[0].plot(weekly_volumes['week_start'], weekly_volumes['scheduled_quantity'], alpha=0.7, linewidth=1)
    axes[0].set_ylabel('Weekly Volume')
    axes[0].set_title('Original Weekly Volume Data')
    
    # 12-week moving average (quarterly trend)
    axes[1].plot(weekly_volumes['week_start'], weekly_volumes['ma_12week'], color='orange', linewidth=2)
    axes[1].set_ylabel('12-Week MA')
    axes[1].set_title('Quarterly Trend (12-Week Moving Average)')
    
    # 52-week moving average (annual trend)
    axes[2].plot(weekly_volumes['week_start'], weekly_volumes['ma_52week'], color='red', linewidth=2)
    axes[2].set_ylabel('52-Week MA')
    axes[2].set_title('Annual Trend (52-Week Moving Average)')
    axes[2].set_xlabel('Date')
    
    for ax in axes:
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "seasonal_decomposition.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 7. Volume Volatility Analysis
    print("\n7️⃣ Volume Volatility Analysis")
    
    # Calculate daily volume volatility
    daily_volumes['volume_change'] = daily_volumes['total_volume'].pct_change()
    daily_volumes['volume_volatility'] = daily_volumes['volume_change'].rolling(window=30).std()
    
    volatility_stats = {
        'mean_daily_change': daily_volumes['volume_change'].mean() * 100,
        'std_daily_change': daily_volumes['volume_change'].std() * 100,
        'max_daily_increase': daily_volumes['volume_change'].max() * 100,
        'max_daily_decrease': daily_volumes['volume_change'].min() * 100,
        'mean_volatility': daily_volumes['volume_volatility'].mean() * 100
    }
    
    results['volatility_analysis'] = volatility_stats
    
    print(f"   Mean daily change: {volatility_stats['mean_daily_change']:+.2f}%")
    print(f"   Daily volatility (std): {volatility_stats['std_daily_change']:.2f}%")
    print(f"   Max daily increase: {volatility_stats['max_daily_increase']:+.1f}%")
    print(f"   Max daily decrease: {volatility_stats['max_daily_decrease']:+.1f}%")
    
    # Plot volatility
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    
    # Daily volume changes
    ax1.plot(daily_volumes['eff_gas_day'], daily_volumes['volume_change'] * 100, alpha=0.7, linewidth=1)
    ax1.set_ylabel('Daily Volume Change (%)')
    ax1.set_title('Daily Volume Changes')
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # 30-day rolling volatility
    ax2.plot(daily_volumes['eff_gas_day'], daily_volumes['volume_volatility'] * 100, color='red', linewidth=1)
    ax2.set_xlabel('Date')
    ax2.set_ylabel('30-Day Rolling Volatility (%)')
    ax2.set_title('Volume Volatility (30-Day Rolling Standard Deviation)')
    
    for ax in [ax1, ax2]:
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "volume_volatility_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 8. Save comprehensive results
    print("\n8️⃣ Saving Results")
    
    # Save metadata
    with open(OUTPUT_DIR / "temporal_analysis_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    # Save complete results
    with open(OUTPUT_DIR / "temporal_pattern_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Create summary report
    summary_report = f"""# Phase 3.2: Temporal Pattern Analysis Summary

## Overview
- **Total Records**: {len(df):,}
- **Date Range**: {metadata['date_range']['start'][:10]} to {metadata['date_range']['end'][:10]}
- **Analysis Period**: {metadata['date_range']['days']} days
- **Analysis Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## Key Findings

### Seasonal Patterns
- **Seasonal Variation**: {seasonal_variation:.1f}%
- **Peak Month**: {monthly_patterns.loc[monthly_patterns['total_volume'].idxmax(), 'month_name']}
- **Low Month**: {monthly_patterns.loc[monthly_patterns['total_volume'].idxmin(), 'month_name']}
- **Peak Quarter**: Q{overall_quarterly['total_volume'].idxmax()}
- **Low Quarter**: Q{overall_quarterly['total_volume'].idxmin()}

### Year-over-Year Trends
"""
    
    for year in yearly_volumes.index:
        if not pd.isna(yearly_volumes.loc[year, 'yoy_volume_growth']):
            summary_report += f"- **{year}**: {yearly_volumes.loc[year, 'yoy_volume_growth']:+.1f}% volume growth\n"
    
    summary_report += f"""
### Day of Week Patterns
- **Weekend vs Weekday**: {weekend_difference:+.1f}% difference
- **Weekend Average**: {weekend_avg:,.0f}
- **Weekday Average**: {weekday_avg:,.0f}

### Volume Volatility
- **Mean Daily Change**: {volatility_stats['mean_daily_change']:+.2f}%
- **Daily Volatility**: {volatility_stats['std_daily_change']:.2f}%
- **Max Daily Increase**: {volatility_stats['max_daily_increase']:+.1f}%
- **Max Daily Decrease**: {volatility_stats['max_daily_decrease']:+.1f}%

## Business Implications

### Seasonal Operations
The {seasonal_variation:.1f}% seasonal variation indicates {'strong' if seasonal_variation > 25 else 'moderate' if seasonal_variation > 15 else 'weak'} seasonal patterns in natural gas pipeline operations. Peak activity in {monthly_patterns.loc[monthly_patterns['total_volume'].idxmax(), 'month_name']} likely reflects heating season demand.

### Market Dynamics
- **Growth Trend**: {'Positive' if yearly_volumes['yoy_volume_growth'].iloc[-1] > 0 else 'Negative' if yearly_volumes['yoy_volume_growth'].iloc[-1] < 0 else 'Stable'} recent growth pattern
- **Operational Consistency**: {weekend_difference:+.1f}% weekend difference shows {'significant' if abs(weekend_difference) > 5 else 'minimal'} operational variation by day of week
- **Market Volatility**: {volatility_stats['std_daily_change']:.1f}% daily volatility indicates {'high' if volatility_stats['std_daily_change'] > 20 else 'moderate' if volatility_stats['std_daily_change'] > 10 else 'low'} market stability

### Operational Insights
- **Capacity Planning**: Seasonal patterns support infrastructure capacity planning
- **Market Timing**: Volatility analysis helps identify optimal trading periods
- **Resource Allocation**: Day-of-week patterns inform operational staffing

## Files Generated
- `daily_volume_trends.png` - Daily volume and transaction trends
- `monthly_seasonal_patterns.png` - Monthly seasonal patterns
- `year_over_year_analysis.png` - YoY volume and growth analysis
- `day_of_week_patterns.png` - Day of week volume patterns
- `quarterly_trends.png` - Quarterly volume trends
- `seasonal_decomposition.png` - Seasonal decomposition with moving averages
- `volume_volatility_analysis.png` - Volume volatility and changes
- `daily_volume_trends.csv/xlsx` - Daily volume data
- `monthly_seasonal_patterns.csv/xlsx` - Monthly pattern analysis
- `year_over_year_analysis.csv/xlsx` - YoY analysis data
- `day_of_week_patterns.csv/xlsx` - Day of week patterns
- `quarterly_analysis.csv/xlsx` - Quarterly analysis
- `weekly_trends_with_moving_averages.csv/xlsx` - Weekly trends with MA
- `temporal_analysis_metadata.json` - Analysis metadata
- `temporal_pattern_results.json` - Complete results data

## Next Steps
- Examine correlations between temporal patterns and other variables (Phase 4.1)
- Investigate seasonal anomalies and disruptions (Phase 5.1)
- Develop temporal forecasting models for capacity planning
"""
    
    with open(OUTPUT_DIR / "temporal_pattern_summary.md", 'w') as f:
        f.write(summary_report)
    
    print(f"✅ Phase 3.2 Complete! Results saved to: {OUTPUT_DIR}")
    print(f"📊 Generated {len(list(OUTPUT_DIR.glob('*')))} output files")
    
    return results

if __name__ == "__main__":
    analyze_temporal_patterns()
