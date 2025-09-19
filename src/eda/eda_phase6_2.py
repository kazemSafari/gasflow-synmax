#!/usr/bin/env python3
"""
Phase 6.2: Temporal Visualizations Tool
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from src.utils.paths import get_repo_root, results_dir, get_canonical_data_file
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "eda/phase6-2_temporal_visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('default')
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['savefig.dpi'] = 150
plt.ioff()

def create_temporal_visualizations():
    print("📅 Phase 6.2: Temporal Visualizations Tool")
    print("=" * 60)
    
    df = pd.read_parquet(DATA_FILE)
    excluded_cols = ['latitude', 'longitude', 'country_name']
    df = df[[col for col in df.columns if col not in excluded_cols]].copy()
    df = df.dropna(subset=['scheduled_quantity', 'eff_gas_day'])
    df['eff_gas_day'] = pd.to_datetime(df['eff_gas_day'])
    df['abs_volume'] = df['scheduled_quantity'].abs()
    
    print(f"📊 Dataset: {len(df):,} records")
    
    # Daily aggregation
    daily_data = df.groupby('eff_gas_day').agg({
        'abs_volume': ['sum', 'count'],
        'pipeline_name': 'nunique'
    }).round(2)
    
    daily_data.columns = ['total_volume', 'transaction_count', 'active_pipelines']
    daily_data = daily_data.reset_index()
    
    # Add temporal features
    daily_data['year'] = daily_data['eff_gas_day'].dt.year
    daily_data['month'] = daily_data['eff_gas_day'].dt.month
    daily_data['day_of_week'] = daily_data['eff_gas_day'].dt.dayofweek
    daily_data['quarter'] = daily_data['eff_gas_day'].dt.quarter
    
    # Monthly patterns
    monthly_patterns = daily_data.groupby(['year', 'month']).agg({
        'total_volume': 'mean',
        'transaction_count': 'mean',
        'active_pipelines': 'mean'
    }).reset_index()
    
    monthly_patterns['date'] = pd.to_datetime(monthly_patterns[['year', 'month']].assign(day=1))
    
    # Create comprehensive temporal visualizations
    fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(18, 15))
    
    # 1. Daily volume time series
    ax1.plot(daily_data['eff_gas_day'], daily_data['total_volume'], alpha=0.7, linewidth=1)
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Daily Total Volume')
    ax1.set_title('Daily Volume Time Series')
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Monthly trends
    ax2.plot(monthly_patterns['date'], monthly_patterns['total_volume'], marker='o', linewidth=2)
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Average Monthly Volume')
    ax2.set_title('Monthly Volume Trends')
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. Seasonal patterns (by month)
    seasonal_data = daily_data.groupby('month')['total_volume'].mean()
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    ax3.bar(range(1, 13), seasonal_data.values, alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Month')
    ax3.set_ylabel('Average Daily Volume')
    ax3.set_title('Seasonal Volume Patterns')
    ax3.set_xticks(range(1, 13))
    ax3.set_xticklabels(month_names)
    
    # 4. Day of week patterns
    dow_data = daily_data.groupby('day_of_week')['total_volume'].mean()
    dow_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    colors = ['lightblue' if i < 5 else 'lightcoral' for i in range(7)]
    ax4.bar(range(7), dow_data.values, alpha=0.7, color=colors, edgecolor='black')
    ax4.set_xlabel('Day of Week')
    ax4.set_ylabel('Average Daily Volume')
    ax4.set_title('Day of Week Volume Patterns')
    ax4.set_xticks(range(7))
    ax4.set_xticklabels(dow_names)
    
    # 5. Year-over-year comparison
    yearly_data = daily_data.groupby('year')['total_volume'].agg(['mean', 'sum', 'count'])
    ax5.bar(yearly_data.index, yearly_data['sum'], alpha=0.7, edgecolor='black')
    ax5.set_xlabel('Year')
    ax5.set_ylabel('Total Annual Volume')
    ax5.set_title('Year-over-Year Volume Comparison')
    
    # 6. Volume distribution over time
    ax6.hist(daily_data['total_volume'], bins=50, alpha=0.7, edgecolor='black')
    ax6.set_xlabel('Daily Volume')
    ax6.set_ylabel('Frequency')
    ax6.set_title('Daily Volume Distribution')
    ax6.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "comprehensive_temporal_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save temporal data
    daily_data.to_csv(OUTPUT_DIR / "daily_temporal_data.csv", index=False)
    daily_data.to_excel(OUTPUT_DIR / "daily_temporal_data.xlsx", index=False)
    
    monthly_patterns.to_csv(OUTPUT_DIR / "monthly_temporal_patterns.csv", index=False)
    monthly_patterns.to_excel(OUTPUT_DIR / "monthly_temporal_patterns.xlsx", index=False)
    
    # Calculate key metrics
    seasonal_variation = (seasonal_data.max() - seasonal_data.min()) / seasonal_data.mean() * 100
    weekend_avg = dow_data[5:7].mean()  # Sat, Sun
    weekday_avg = dow_data[0:5].mean()  # Mon-Fri
    weekend_difference = (weekend_avg - weekday_avg) / weekday_avg * 100
    
    # Year-over-year growth
    yoy_growth = yearly_data['sum'].pct_change() * 100
    
    # Save results
    results = {
        'temporal_metrics': {
            'total_days': len(daily_data),
            'date_range': {
                'start': daily_data['eff_gas_day'].min().isoformat(),
                'end': daily_data['eff_gas_day'].max().isoformat()
            },
            'seasonal_variation_percent': seasonal_variation,
            'weekend_vs_weekday_percent': weekend_difference,
            'peak_month': seasonal_data.idxmax(),
            'low_month': seasonal_data.idxmin()
        },
        'yearly_trends': {
            'years_analyzed': len(yearly_data),
            'yoy_growth_rates': yoy_growth.dropna().to_dict()
        },
        'volume_statistics': {
            'daily_mean': daily_data['total_volume'].mean(),
            'daily_median': daily_data['total_volume'].median(),
            'daily_std': daily_data['total_volume'].std(),
            'max_daily_volume': daily_data['total_volume'].max(),
            'min_daily_volume': daily_data['total_volume'].min()
        }
    }
    
    with open(OUTPUT_DIR / "temporal_analysis_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Summary report
    summary = f"""# Phase 6.2: Temporal Visualizations Summary

## Key Findings
- **Analysis Period**: {results['temporal_metrics']['date_range']['start'][:10]} to {results['temporal_metrics']['date_range']['end'][:10]}
- **Total Days**: {results['temporal_metrics']['total_days']:,}
- **Seasonal Variation**: {results['temporal_metrics']['seasonal_variation_percent']:.1f}%
- **Peak Month**: {results['temporal_metrics']['peak_month']}
- **Low Month**: {results['temporal_metrics']['low_month']}
- **Weekend vs Weekday**: {results['temporal_metrics']['weekend_vs_weekday_percent']:+.1f}%

## Volume Statistics
- **Daily Average**: {results['volume_statistics']['daily_mean']:,.0f}
- **Daily Median**: {results['volume_statistics']['daily_median']:,.0f}
- **Peak Daily Volume**: {results['volume_statistics']['max_daily_volume']:,.0f}
- **Minimum Daily Volume**: {results['volume_statistics']['min_daily_volume']:,.0f}

## Year-over-Year Trends
"""
    
    for year, growth in results['yearly_trends']['yoy_growth_rates'].items():
        summary += f"- **{year}**: {growth:+.1f}% growth\n"
    
    summary += f"""
## Business Implications
- **Seasonal Planning**: {results['temporal_metrics']['seasonal_variation_percent']:.1f}% variation requires seasonal capacity planning
- **Operational Patterns**: {'Significant' if abs(results['temporal_metrics']['weekend_vs_weekday_percent']) > 5 else 'Minimal'} weekend operational differences
- **Growth Trends**: {'Positive' if list(results['yearly_trends']['yoy_growth_rates'].values())[-1] > 0 else 'Negative'} recent growth trajectory

## Files Generated
- comprehensive_temporal_analysis.png - Multi-panel temporal analysis
- daily_temporal_data.csv/xlsx - Complete daily time series
- monthly_temporal_patterns.csv/xlsx - Monthly aggregated patterns
- temporal_analysis_results.json - Complete analysis results
"""
    
    with open(OUTPUT_DIR / "temporal_visualizations_summary.md", 'w') as f:
        f.write(summary)
    
    print(f"✅ Phase 6.2 Complete! Results saved to: {OUTPUT_DIR}")
    return results

if __name__ == "__main__":
    create_temporal_visualizations()
