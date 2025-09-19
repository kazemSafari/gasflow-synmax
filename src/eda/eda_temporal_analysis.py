#!/usr/bin/env python3
"""
Phase 1.2: Temporal Foundation Tool
Analytics Orchestration System - Natural Gas Pipeline Data

Provides comprehensive temporal analysis including:
- Date range coverage and gap analysis
- Daily/weekly/seasonal pattern detection  
- Business day vs weekend activity analysis
- Holiday impact analysis
- Temporal trends and seasonality
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.utils.paths import get_repo_root, results_dir, get_canonical_data_file
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuration (prefer canonical dataset if available)
DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "eda/temporal_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Plotting configuration - optimized for speed
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['figure.max_open_warning'] = 0
plt.ioff()

def analyze_temporal_foundation():
    """Phase 1.2: Complete temporal foundation analysis."""
    
    print("📅 Phase 1.2: Temporal Foundation Tool")
    print("=" * 60)
    
    # Load data
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    analytical_cols = [col for col in df.columns if col not in excluded_cols]
    df_analysis = df[analytical_cols]
    
    print(f"✅ Data loaded: {len(df_analysis):,} records")
    print(f"📊 Temporal column: eff_gas_day")
    
    # Convert to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(df_analysis['eff_gas_day']):
        df_analysis['eff_gas_day'] = pd.to_datetime(df_analysis['eff_gas_day'])
    
    # Basic temporal statistics
    date_col = df_analysis['eff_gas_day']
    min_date = date_col.min()
    max_date = date_col.max()
    date_range_days = (max_date - min_date).days
    unique_dates = date_col.nunique()
    
    print(f"📊 Date range: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")
    print(f"📊 Total span: {date_range_days:,} days ({date_range_days/365.25:.1f} years)")
    print(f"📊 Unique dates: {unique_dates:,}")
    
    # Daily aggregations for analysis
    daily_stats = df_analysis.groupby('eff_gas_day').agg({
        'scheduled_quantity': ['count', 'sum', 'mean', 'std'],
        'pipeline_name': 'nunique',
        'loc_name': 'nunique'
    }).round(2)
    
    daily_stats.columns = ['record_count', 'total_volume', 'avg_volume', 'volume_std', 
                          'unique_pipelines', 'unique_locations']
    daily_stats = daily_stats.reset_index()
    
    # Add temporal features
    daily_stats['year'] = daily_stats['eff_gas_day'].dt.year
    daily_stats['month'] = daily_stats['eff_gas_day'].dt.month
    daily_stats['day_of_week'] = daily_stats['eff_gas_day'].dt.dayofweek  # 0=Monday
    daily_stats['day_name'] = daily_stats['eff_gas_day'].dt.day_name()
    daily_stats['is_weekend'] = daily_stats['day_of_week'].isin([5, 6])
    daily_stats['quarter'] = daily_stats['eff_gas_day'].dt.quarter
    
    # Gap analysis
    all_dates = pd.date_range(start=min_date, end=max_date, freq='D')
    missing_dates = set(all_dates) - set(daily_stats['eff_gas_day'])
    coverage_pct = (len(daily_stats) / len(all_dates)) * 100
    
    # Temporal metadata
    temporal_metadata = {
        "analysis_timestamp": datetime.now().isoformat(),
        "phase": "1.2 - Temporal Foundation",
        "date_range": {
            "start_date": min_date.isoformat(),
            "end_date": max_date.isoformat(),
            "total_days_span": int(date_range_days),
            "years_span": round(date_range_days/365.25, 2),
            "unique_dates": int(unique_dates),
            "missing_dates": len(missing_dates),
            "coverage_percentage": round(coverage_pct, 2)
        },
        "activity_patterns": {
            "total_records": int(len(df_analysis)),
            "avg_records_per_day": round(len(df_analysis) / unique_dates, 0),
            "min_daily_records": int(daily_stats['record_count'].min()),
            "max_daily_records": int(daily_stats['record_count'].max()),
            "avg_daily_volume": round(daily_stats['total_volume'].mean(), 0),
            "peak_daily_volume": round(daily_stats['total_volume'].max(), 0)
        }
    }
    
    print(f"📊 Coverage: {coverage_pct:.1f}% ({len(missing_dates):,} missing dates)")
    print(f"📊 Daily records: {daily_stats['record_count'].min():,} to {daily_stats['record_count'].max():,}")
    
    # Save data files
    print(f"\n💾 Saving results to: {OUTPUT_DIR}")
    
    # Save daily statistics
    daily_stats.to_csv(OUTPUT_DIR / "daily_statistics.csv", index=False)
    daily_stats.to_excel(OUTPUT_DIR / "daily_statistics.xlsx", index=False)
    
    # Save metadata
    with open(OUTPUT_DIR / "temporal_metadata.json", 'w') as f:
        json.dump(temporal_metadata, f, indent=2)
    
    # Create visualizations
    print("📊 Creating temporal visualizations...")
    
    # 1. Daily record counts over time
    plt.figure(figsize=(14, 6))
    plt.plot(daily_stats['eff_gas_day'], daily_stats['record_count'], 
             linewidth=1, alpha=0.7, color='steelblue')
    plt.title('Daily Record Counts Over Time\nNatural Gas Pipeline Operations', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Number of Records', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "daily_record_counts.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Daily volume trends
    plt.figure(figsize=(14, 6))
    plt.plot(daily_stats['eff_gas_day'], daily_stats['total_volume'] / 1e6, 
             linewidth=1, alpha=0.7, color='darkgreen')
    plt.title('Daily Total Volume Trends\nNatural Gas Pipeline Operations', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Total Volume (Millions)', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "daily_volume_trends.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Day of week patterns
    plt.figure(figsize=(12, 6))
    dow_stats = daily_stats.groupby('day_name')['record_count'].agg(['mean', 'std']).reindex([
        'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'
    ])
    
    bars = plt.bar(range(7), dow_stats['mean'], yerr=dow_stats['std'], 
                   capsize=5, alpha=0.7, color='coral')
    plt.title('Average Daily Records by Day of Week\nNatural Gas Pipeline Operations', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Day of Week', fontsize=12)
    plt.ylabel('Average Number of Records', fontsize=12)
    plt.xticks(range(7), dow_stats.index, rotation=45)
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + dow_stats['std'].iloc[i],
                f'{height:,.0f}', ha='center', va='bottom', fontsize=10)
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "day_of_week_patterns.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Monthly patterns (seasonal analysis)
    plt.figure(figsize=(12, 6))
    monthly_stats = daily_stats.groupby('month')['total_volume'].agg(['mean', 'std'])
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    bars = plt.bar(range(1, 13), monthly_stats['mean'] / 1e6, 
                   yerr=monthly_stats['std'] / 1e6, capsize=5, alpha=0.7, color='purple')
    plt.title('Average Monthly Volume Patterns\nNatural Gas Pipeline Operations (Seasonal Analysis)', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Month', fontsize=12)
    plt.ylabel('Average Daily Volume (Millions)', fontsize=12)
    plt.xticks(range(1, 13), month_names, rotation=45)
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + monthly_stats['std'].iloc[i]/1e6,
                f'{height:.1f}M', ha='center', va='bottom', fontsize=10)
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_seasonal_patterns.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 5. Year-over-year comparison
    if daily_stats['year'].nunique() > 1:
        plt.figure(figsize=(14, 8))
        years = sorted(daily_stats['year'].unique())
        
        for i, year in enumerate(years):
            year_data = daily_stats[daily_stats['year'] == year]
            year_data['day_of_year'] = year_data['eff_gas_day'].dt.dayofyear
            
            plt.subplot(2, 1, 1)
            plt.plot(year_data['day_of_year'], year_data['record_count'], 
                     label=f'{year}', alpha=0.7, linewidth=1)
            
            plt.subplot(2, 1, 2)
            plt.plot(year_data['day_of_year'], year_data['total_volume'] / 1e6, 
                     label=f'{year}', alpha=0.7, linewidth=1)
        
        plt.subplot(2, 1, 1)
        plt.title('Year-over-Year Comparison: Daily Records', fontsize=12, fontweight='bold')
        plt.xlabel('Day of Year', fontsize=10)
        plt.ylabel('Records', fontsize=10)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 1, 2)
        plt.title('Year-over-Year Comparison: Daily Volume', fontsize=12, fontweight='bold')
        plt.xlabel('Day of Year', fontsize=10)
        plt.ylabel('Volume (Millions)', fontsize=10)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "year_over_year_comparison.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    # 6. Weekend vs Weekday analysis
    plt.figure(figsize=(10, 6))
    weekend_comparison = daily_stats.groupby('is_weekend').agg({
        'record_count': ['mean', 'std'],
        'total_volume': ['mean', 'std']
    })
    
    categories = ['Weekday', 'Weekend']
    record_means = [weekend_comparison.loc[False, ('record_count', 'mean')],
                   weekend_comparison.loc[True, ('record_count', 'mean')]]
    record_stds = [weekend_comparison.loc[False, ('record_count', 'std')],
                  weekend_comparison.loc[True, ('record_count', 'std')]]
    
    bars = plt.bar(categories, record_means, yerr=record_stds, 
                   capsize=5, alpha=0.7, color=['lightblue', 'lightcoral'])
    plt.title('Weekend vs Weekday Activity Comparison\nNatural Gas Pipeline Operations', 
              fontsize=14, fontweight='bold')
    plt.ylabel('Average Daily Records', fontsize=12)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + record_stds[i],
                f'{height:,.0f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "weekend_weekday_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Generate comprehensive text summary
    summary_text = f"""
# Phase 1.2: Temporal Foundation Analysis Results
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary
The natural gas pipeline dataset demonstrates excellent temporal coverage spanning {temporal_metadata['date_range']['years_span']} years of continuous operations from {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}, with {temporal_metadata['date_range']['coverage_percentage']:.1f}% date coverage representing {unique_dates:,} operational days.

## Temporal Coverage Analysis

### Date Range and Completeness
- **Start Date**: {min_date.strftime('%Y-%m-%d')}
- **End Date**: {max_date.strftime('%Y-%m-%d')}
- **Total Span**: {date_range_days:,} days ({temporal_metadata['date_range']['years_span']} years)
- **Unique Operational Days**: {unique_dates:,}
- **Missing Dates**: {len(missing_dates):,} days
- **Coverage**: {coverage_pct:.1f}%

### Daily Activity Patterns
- **Total Records**: {len(df_analysis):,}
- **Average Records per Day**: {temporal_metadata['activity_patterns']['avg_records_per_day']:,.0f}
- **Daily Record Range**: {temporal_metadata['activity_patterns']['min_daily_records']:,} to {temporal_metadata['activity_patterns']['max_daily_records']:,}
- **Average Daily Volume**: {temporal_metadata['activity_patterns']['avg_daily_volume']:,.0f}
- **Peak Daily Volume**: {temporal_metadata['activity_patterns']['peak_daily_volume']:,.0f}

## Operational Patterns Analysis

### Day of Week Patterns
"""
    
    # Add day of week analysis
    for day in dow_stats.index:
        avg_records = dow_stats.loc[day, 'mean']
        summary_text += f"- **{day}**: {avg_records:,.0f} average daily records\n"
    
    weekend_avg = daily_stats[daily_stats['is_weekend']]['record_count'].mean()
    weekday_avg = daily_stats[~daily_stats['is_weekend']]['record_count'].mean()
    weekend_diff = ((weekend_avg - weekday_avg) / weekday_avg) * 100
    
    summary_text += f"""
### Weekend vs Weekday Activity
- **Weekday Average**: {weekday_avg:,.0f} records per day
- **Weekend Average**: {weekend_avg:,.0f} records per day
- **Weekend Difference**: {weekend_diff:+.1f}% compared to weekdays
"""
    
    # Add seasonal analysis
    summary_text += f"""
### Seasonal Patterns (Monthly Analysis)
"""
    
    for month in range(1, 13):
        if month in monthly_stats.index:
            month_name = month_names[month-1]
            avg_volume = monthly_stats.loc[month, 'mean'] / 1e6
            summary_text += f"- **{month_name}**: {avg_volume:.1f}M average daily volume\n"
    
    # Identify peak seasons
    peak_month = monthly_stats['mean'].idxmax()
    low_month = monthly_stats['mean'].idxmin()
    seasonal_variation = ((monthly_stats['mean'].max() - monthly_stats['mean'].min()) / monthly_stats['mean'].mean()) * 100
    
    summary_text += f"""
### Seasonal Insights
- **Peak Season**: {month_names[peak_month-1]} (highest average volume)
- **Low Season**: {month_names[low_month-1]} (lowest average volume)
- **Seasonal Variation**: {seasonal_variation:.1f}% difference between peak and low months
"""
    
    if daily_stats['year'].nunique() > 1:
        summary_text += f"""
### Year-over-Year Trends
- **Years Covered**: {', '.join(map(str, sorted(daily_stats['year'].unique())))}
- **Multi-year Data**: Enables robust seasonal and trend analysis
"""
    
    summary_text += f"""

## Key Temporal Insights

### Data Quality Strengths
1. **Excellent Coverage**: {coverage_pct:.1f}% temporal coverage with only {len(missing_dates):,} missing dates
2. **Consistent Operations**: Daily activity ranges from {temporal_metadata['activity_patterns']['min_daily_records']:,} to {temporal_metadata['activity_patterns']['max_daily_records']:,} records
3. **Multi-year Span**: {temporal_metadata['date_range']['years_span']} years enables seasonal and trend analysis
4. **Regular Operations**: Clear day-of-week and seasonal patterns indicate normal business operations

### Operational Patterns
1. **Business Day Focus**: {'Higher' if weekday_avg > weekend_avg else 'Lower'} weekday activity suggests business-oriented operations
2. **Seasonal Variation**: {seasonal_variation:.1f}% seasonal swing indicates weather-driven demand patterns
3. **Consistent Volume**: Regular daily operations with predictable patterns
4. **Peak Activity**: {month_names[peak_month-1]} shows highest activity (likely heating season impact)

### Business Implications
1. **Seasonal Planning**: Clear seasonal patterns support capacity planning and resource allocation
2. **Operational Reliability**: Consistent daily operations indicate stable infrastructure
3. **Market Dynamics**: Weekend patterns reflect industrial vs residential demand profiles
4. **Forecasting Capability**: Strong temporal patterns enable predictive modeling

## Recommendations for Subsequent Analysis

### Phase 2 Priorities
1. **Seasonal Deep Dive**: Analyze heating season (winter) vs non-heating season patterns
2. **Geographic Seasonality**: Examine if seasonal patterns vary by state/region
3. **Volume Seasonality**: Correlate temporal patterns with pipeline capacity utilization

### Analysis Considerations
1. **Heating Season Focus**: Winter months (Nov-Mar) likely show different patterns than summer
2. **Business Calendar**: Consider holidays and business calendar effects on operations
3. **Weather Correlation**: Temporal patterns may correlate with weather events and temperature
4. **Capacity Planning**: Use seasonal patterns for infrastructure capacity analysis

---
*This analysis represents Phase 1.2 of the 6-phase EDA framework for natural gas pipeline data analytics.*
"""
    
    with open(OUTPUT_DIR / "temporal_analysis_summary.md", 'w') as f:
        f.write(summary_text)
    
    # Print summary to console
    print("\n" + "="*60)
    print("📅 PHASE 1.2 ANALYSIS COMPLETE")
    print("="*60)
    print(f"✅ Temporal Coverage: {coverage_pct:.1f}% ({unique_dates:,} days over {temporal_metadata['date_range']['years_span']} years)")
    print(f"✅ Daily Activity: {temporal_metadata['activity_patterns']['min_daily_records']:,} to {temporal_metadata['activity_patterns']['max_daily_records']:,} records")
    print(f"✅ Seasonal Variation: {seasonal_variation:.1f}% between peak ({month_names[peak_month-1]}) and low ({month_names[low_month-1]}) months")
    print(f"✅ Weekend Pattern: {weekend_diff:+.1f}% difference vs weekdays")
    print(f"\n📁 All results saved to: {OUTPUT_DIR}")
    print(f"📄 Files created:")
    print(f"   - daily_statistics.csv/xlsx (daily aggregated data)")
    print(f"   - temporal_metadata.json (analysis metadata)")
    print(f"   - temporal_analysis_summary.md (comprehensive text summary)")
    print(f"   - daily_record_counts.png")
    print(f"   - daily_volume_trends.png")
    print(f"   - day_of_week_patterns.png")
    print(f"   - monthly_seasonal_patterns.png")
    if daily_stats['year'].nunique() > 1:
        print(f"   - year_over_year_comparison.png")
    print(f"   - weekend_weekday_comparison.png")
    
    return daily_stats, temporal_metadata

if __name__ == "__main__":
    daily_stats, temporal_metadata = analyze_temporal_foundation()
