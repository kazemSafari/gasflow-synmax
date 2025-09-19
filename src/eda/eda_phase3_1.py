#!/usr/bin/env python3
"""
Phase 3.1: Volume Pattern Analysis Tool
Analytics Orchestration System - Natural Gas Pipeline Data

Provides comprehensive volume pattern analysis including:
- Statistical distribution analysis of scheduled_quantity
- Outlier detection and typical volume ranges
- Volume rankings by pipeline company and delivery point
- Investigation of zero/negative quantities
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
from scipy import stats
warnings.filterwarnings('ignore')

# Configuration (canonical-first)
DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "eda/phase3-1_volume_patterns"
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

def analyze_volume_patterns():
    """Phase 3.1: Complete volume pattern analysis."""
    
    print("📊 Phase 3.1: Volume Pattern Analysis Tool")
    print("=" * 60)
    
    # Load data
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    analytical_cols = [col for col in df.columns if col not in excluded_cols]
    df = df[analytical_cols].copy()
    
    print(f"📊 Dataset: {len(df):,} records × {len(df.columns)} analytical columns")
    
    # Initialize results
    results = {}
    metadata = {
        'phase': '3.1',
        'title': 'Volume Pattern Analysis',
        'generated_at': datetime.now().isoformat(),
        'total_records': len(df),
        'analysis_focus': 'scheduled_quantity distribution and patterns'
    }
    
    # 1. Basic Volume Statistics
    print("\n1️⃣ Basic Volume Statistics")
    volume_col = 'scheduled_quantity'
    volume_data = df[volume_col].dropna()
    
    basic_stats = {
        'count': len(volume_data),
        'mean': volume_data.mean(),
        'median': volume_data.median(),
        'std': volume_data.std(),
        'min': volume_data.min(),
        'max': volume_data.max(),
        'q25': volume_data.quantile(0.25),
        'q75': volume_data.quantile(0.75),
        'iqr': volume_data.quantile(0.75) - volume_data.quantile(0.25),
        'skewness': stats.skew(volume_data),
        'kurtosis': stats.kurtosis(volume_data)
    }
    
    results['basic_statistics'] = basic_stats
    print(f"   Mean: {basic_stats['mean']:,.0f}")
    print(f"   Median: {basic_stats['median']:,.0f}")
    print(f"   Std Dev: {basic_stats['std']:,.0f}")
    print(f"   Range: {basic_stats['min']:,.0f} to {basic_stats['max']:,.0f}")
    
    # 2. Zero and Negative Volume Analysis
    print("\n2️⃣ Zero and Negative Volume Analysis")
    zero_volumes = (volume_data == 0).sum()
    negative_volumes = (volume_data < 0).sum()
    positive_volumes = (volume_data > 0).sum()
    
    volume_categories = {
        'zero_count': zero_volumes,
        'negative_count': negative_volumes,
        'positive_count': positive_volumes,
        'zero_percentage': (zero_volumes / len(volume_data)) * 100,
        'negative_percentage': (negative_volumes / len(volume_data)) * 100,
        'positive_percentage': (positive_volumes / len(volume_data)) * 100
    }
    
    results['volume_categories'] = volume_categories
    print(f"   Zero volumes: {zero_volumes:,} ({volume_categories['zero_percentage']:.1f}%)")
    print(f"   Negative volumes: {negative_volumes:,} ({volume_categories['negative_percentage']:.1f}%)")
    print(f"   Positive volumes: {positive_volumes:,} ({volume_categories['positive_percentage']:.1f}%)")
    
    # 3. Outlier Detection
    print("\n3️⃣ Outlier Detection")
    q1, q3 = volume_data.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outliers_low = volume_data[volume_data < lower_bound]
    outliers_high = volume_data[volume_data > upper_bound]
    
    outlier_analysis = {
        'iqr': iqr,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'low_outliers_count': len(outliers_low),
        'high_outliers_count': len(outliers_high),
        'total_outliers': len(outliers_low) + len(outliers_high),
        'outlier_percentage': ((len(outliers_low) + len(outliers_high)) / len(volume_data)) * 100
    }
    
    results['outlier_analysis'] = outlier_analysis
    print(f"   IQR: {iqr:,.0f}")
    print(f"   Outlier bounds: [{lower_bound:,.0f}, {upper_bound:,.0f}]")
    print(f"   Total outliers: {outlier_analysis['total_outliers']:,} ({outlier_analysis['outlier_percentage']:.1f}%)")
    
    # 4. Volume by Pipeline Company
    print("\n4️⃣ Volume by Pipeline Company")
    pipeline_volumes = df.groupby('pipeline_name')[volume_col].agg([
        'count', 'sum', 'mean', 'median', 'std'
    ]).round(2)
    pipeline_volumes.columns = ['transaction_count', 'total_volume', 'mean_volume', 'median_volume', 'std_volume']
    pipeline_volumes = pipeline_volumes.sort_values('total_volume', ascending=False)
    
    # Top 20 pipelines by volume
    top_pipelines = pipeline_volumes.head(20).copy()
    top_pipelines.to_csv(OUTPUT_DIR / "top_pipelines_by_volume.csv")
    top_pipelines.to_excel(OUTPUT_DIR / "top_pipelines_by_volume.xlsx", index=True)
    
    print(f"   Analyzed {len(pipeline_volumes)} pipeline companies")
    print(f"   Top pipeline: {top_pipelines.index[0]} ({top_pipelines.iloc[0]['total_volume']:,.0f} total volume)")
    
    # 5. Volume by Delivery Point
    print("\n5️⃣ Volume by Delivery Point")
    location_volumes = df.groupby('loc_name')[volume_col].agg([
        'count', 'sum', 'mean', 'median'
    ]).round(2)
    location_volumes.columns = ['transaction_count', 'total_volume', 'mean_volume', 'median_volume']
    location_volumes = location_volumes.sort_values('total_volume', ascending=False)
    
    # Top 50 locations by volume
    top_locations = location_volumes.head(50).copy()
    top_locations.to_csv(OUTPUT_DIR / "top_locations_by_volume.csv")
    top_locations.to_excel(OUTPUT_DIR / "top_locations_by_volume.xlsx", index=True)
    
    print(f"   Analyzed {len(location_volumes)} delivery locations")
    print(f"   Top location: {top_locations.index[0]} ({top_locations.iloc[0]['total_volume']:,.0f} total volume)")
    
    # 6. Volume Distribution Analysis
    print("\n6️⃣ Volume Distribution Analysis")
    
    # Create volume distribution plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Histogram of all volumes
    ax1.hist(volume_data, bins=100, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Scheduled Quantity')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Volume Distribution - All Data')
    ax1.set_yscale('log')
    
    # Histogram of positive volumes only
    positive_data = volume_data[volume_data > 0]
    ax2.hist(positive_data, bins=100, alpha=0.7, color='green', edgecolor='black')
    ax2.set_xlabel('Scheduled Quantity')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Volume Distribution - Positive Values Only')
    ax2.set_yscale('log')
    
    # Box plot
    ax3.boxplot(volume_data, vert=True)
    ax3.set_ylabel('Scheduled Quantity')
    ax3.set_title('Volume Distribution - Box Plot')
    
    # Log-scale box plot for positive values
    ax4.boxplot(positive_data, vert=True)
    ax4.set_ylabel('Scheduled Quantity (Log Scale)')
    ax4.set_yscale('log')
    ax4.set_title('Volume Distribution - Box Plot (Log Scale, Positive Only)')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "volume_distribution_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 7. Volume Percentile Analysis
    print("\n7️⃣ Volume Percentile Analysis")
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    percentile_values = volume_data.quantile([p/100 for p in percentiles])
    
    percentile_df = pd.DataFrame({
        'percentile': percentiles,
        'value': percentile_values.values
    })
    percentile_df.to_csv(OUTPUT_DIR / "volume_percentiles.csv", index=False)
    percentile_df.to_excel(OUTPUT_DIR / "volume_percentiles.xlsx", index=False)
    
    results['percentile_analysis'] = percentile_df.to_dict('records')
    
    # 8. Create Volume Range Categories
    print("\n8️⃣ Volume Range Categories")
    
    # Define volume ranges
    ranges = [
        (0, 0, 'Zero'),
        (1, 1000, 'Very Small (1-1K)'),
        (1001, 10000, 'Small (1K-10K)'),
        (10001, 100000, 'Medium (10K-100K)'),
        (100001, 1000000, 'Large (100K-1M)'),
        (1000001, float('inf'), 'Very Large (>1M)')
    ]
    
    range_analysis = []
    for min_val, max_val, label in ranges:
        if max_val == float('inf'):
            count = (volume_data > min_val).sum()
        else:
            count = ((volume_data >= min_val) & (volume_data <= max_val)).sum()
        
        percentage = (count / len(volume_data)) * 100
        range_analysis.append({
            'range': label,
            'min_value': min_val,
            'max_value': max_val if max_val != float('inf') else volume_data.max(),
            'count': count,
            'percentage': percentage
        })
    
    range_df = pd.DataFrame(range_analysis)
    range_df.to_csv(OUTPUT_DIR / "volume_range_categories.csv", index=False)
    range_df.to_excel(OUTPUT_DIR / "volume_range_categories.xlsx", index=False)
    
    results['range_analysis'] = range_analysis
    
    # Plot volume ranges
    plt.figure(figsize=(12, 8))
    plt.bar(range_df['range'], range_df['count'], alpha=0.7, edgecolor='black')
    plt.xlabel('Volume Range')
    plt.ylabel('Number of Transactions')
    plt.title('Transaction Count by Volume Range')
    plt.xticks(rotation=45)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "volume_range_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 9. Pipeline Company Volume Distribution
    print("\n9️⃣ Pipeline Company Volume Distribution")
    
    # Top 15 pipelines by total volume
    top_15_pipelines = pipeline_volumes.head(15)
    
    plt.figure(figsize=(15, 8))
    bars = plt.bar(range(len(top_15_pipelines)), top_15_pipelines['total_volume'], 
                   alpha=0.7, edgecolor='black')
    plt.xlabel('Pipeline Company')
    plt.ylabel('Total Volume')
    plt.title('Top 15 Pipeline Companies by Total Volume')
    plt.xticks(range(len(top_15_pipelines)), top_15_pipelines.index, rotation=45, ha='right')
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_pipelines_volume_chart.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 10. Save comprehensive results
    print("\n🔟 Saving Results")
    
    # Save metadata
    with open(OUTPUT_DIR / "volume_analysis_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    # Save complete results
    with open(OUTPUT_DIR / "volume_pattern_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Create summary report
    summary_report = f"""# Phase 3.1: Volume Pattern Analysis Summary

    ## Overview
    - **Total Records**: {len(df):,}
    - **Volume Records**: {len(volume_data):,}
    - **Analysis Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}

    ## Key Findings

    ### Volume Distribution
    - **Mean Volume**: {basic_stats['mean']:,.0f}
    - **Median Volume**: {basic_stats['median']:,.0f}
    - **Standard Deviation**: {basic_stats['std']:,.0f}
    - **Range**: {basic_stats['min']:,.0f} to {basic_stats['max']:,.0f}
    - **Skewness**: {basic_stats['skewness']:.2f}
    - **Kurtosis**: {basic_stats['kurtosis']:.2f}

    ### Volume Categories
    - **Zero Volumes**: {volume_categories['zero_count']:,} ({volume_categories['zero_percentage']:.1f}%)
    - **Negative Volumes**: {volume_categories['negative_count']:,} ({volume_categories['negative_percentage']:.1f}%)
    - **Positive Volumes**: {volume_categories['positive_count']:,} ({volume_categories['positive_percentage']:.1f}%)

    ### Outlier Analysis
    - **Total Outliers**: {outlier_analysis['total_outliers']:,} ({outlier_analysis['outlier_percentage']:.1f}%)
    - **Low Outliers**: {outlier_analysis['low_outliers_count']:,}
    - **High Outliers**: {outlier_analysis['high_outliers_count']:,}
    - **IQR**: {outlier_analysis['iqr']:,.0f}

    ### Top Performers
    - **Top Pipeline**: {top_pipelines.index[0]} ({top_pipelines.iloc[0]['total_volume']:,.0f} total volume)
    - **Top Location**: {top_locations.index[0]} ({top_locations.iloc[0]['total_volume']:,.0f} total volume)

    ## Business Implications

    ### Volume Patterns
    The volume distribution shows {'high' if basic_stats['skewness'] > 1 else 'moderate' if basic_stats['skewness'] > 0.5 else 'low'} skewness ({basic_stats['skewness']:.2f}), indicating {'a few very high-volume transactions dominate' if basic_stats['skewness'] > 1 else 'some concentration in higher volumes' if basic_stats['skewness'] > 0.5 else 'relatively balanced volume distribution'}.

    ### Market Concentration
    - **Pipeline Market**: {len(pipeline_volumes)} companies with top company controlling {(top_pipelines.iloc[0]['total_volume'] / pipeline_volumes['total_volume'].sum() * 100):.1f}% of total volume
    - **Location Concentration**: {len(location_volumes)} delivery points with top location handling {(top_locations.iloc[0]['total_volume'] / location_volumes['total_volume'].sum() * 100):.1f}% of total volume

    ### Operational Insights
    - **Zero Volume Transactions**: {volume_categories['zero_percentage']:.1f}% may indicate scheduling placeholders or cancelled transactions
    - **Negative Volumes**: {volume_categories['negative_percentage']:.1f}% likely represent flow reversals or corrections
    - **Outliers**: {outlier_analysis['outlier_percentage']:.1f}% of transactions are statistical outliers, requiring investigation

    ## Files Generated
    - `volume_distribution_analysis.png` - Distribution plots and box plots
    - `volume_range_distribution.png` - Transaction count by volume ranges
    - `top_pipelines_volume_chart.png` - Top 15 pipeline companies by volume
    - `top_pipelines_by_volume.csv/xlsx` - Top 20 pipeline companies analysis
    - `top_locations_by_volume.csv/xlsx` - Top 50 delivery locations analysis
    - `volume_percentiles.csv/xlsx` - Percentile analysis
    - `volume_range_categories.csv/xlsx` - Volume range categorization
    - `volume_analysis_metadata.json` - Analysis metadata
    - `volume_pattern_results.json` - Complete results data

    ## Next Steps
    - Investigate high-volume outliers for operational significance
    - Analyze temporal patterns in volume distribution (Phase 3.2)
    - Examine correlations between volume and other variables (Phase 4.1)
    """
    
    with open(OUTPUT_DIR / "volume_pattern_summary.md", 'w') as f:
        f.write(summary_report)
    
    print(f"✅ Phase 3.1 Complete! Results saved to: {OUTPUT_DIR}")
    print(f"📊 Generated {len(list(OUTPUT_DIR.glob('*')))} output files")
    
    return results

if __name__ == "__main__":
    analyze_volume_patterns()
