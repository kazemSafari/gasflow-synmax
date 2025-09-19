#!/usr/bin/env python3
"""
Yearly Anomaly Detection
Synmax Natural Gas Pipeline Analytics Framework

This module performs yearly anomaly detection on natural gas pipeline networks using
rolling z-score statistical analysis. It analyzes daily aggregate patterns across years
and identifies significant deviations from historical norms within each year.

Key Features:
    - Per-year anomaly detection (detects anomalies within each year separately)
    - Analysis of 2 key metrics: netflow and scheduled_quantity
    - Standardized log transformations using src.utils.formulas
    - 2x1 subplot visualization with multiple years as colored lines
    - Configurable rolling window and column selection parameters
    - Uses canonical dataset from data_transformed/ directory

Algorithm Overview:
    The system applies yearly rolling z-score anomaly detection with the following approach:
    - Groups data by year and applies rolling z-score within each year
    - Uses log-transformed values for better distribution characteristics
    - Creates comparative visualizations across multiple years
    - Supports configurable z-score thresholds and window sizes

Data Processing Flow:
    1. Load canonical gas pipeline dataset from data_transformed/
    2. Compute daily aggregates for 2 metrics with log transformations  
    3. Group by year and apply rolling z-score anomaly detection within each year
    4. Generate 2x1 comparative visualizations across years
    5. Export consolidated yearly anomaly results

Input Data Requirements:
    - Canonical dataset with columns:
        * eff_gas_day: Effective gas flow date
        * scheduled_quantity: Planned gas volume  
        * rec_del_sign: Receipt/delivery direction indicator (+1/-1)
        * pipeline_name: Pipeline identifier for aggregation

Output Artifacts:
    - results/anomaly_detection/yearly_rolling_zscore_rollingWindow={window}/yearly_anomalies.csv:
        Comprehensive yearly anomaly analysis results
    - results/anomaly_detection/yearly_rolling_zscore_rollingWindow={window}/yearly_comparison.png:
        2x1 plot comparing anomaly patterns across years

Usage Example:
    # Default 30-day window, netflow column
    python -m src.anomaly_detection.yearly_anomaly_detection
    
    # Custom window and column
    python -m src.anomaly_detection.yearly_anomaly_detection --rolling-window 60 --column scheduled_quantity

Author: Data Analytics Team
Created: Part of Synmax natural gas pipeline analysis framework
Runtime: ~3-7 minutes for yearly aggregation and analysis
"""

import sys
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Dict
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count

# Enable local src imports and set repository root
from src.utils.paths import get_repo_root, src_dir, anomaly_detection_output_dir, get_canonical_data_file
from src.utils.formulas import log_transform
from src.anomaly_detection.detect_anomalies import rolling_zscore

REPO_ROOT = get_repo_root()
SRC_DIR = src_dir()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)


def create_output_dir(rolling_window: int) -> Path:
    """Create output directory with rolling window in name."""
    out_dir = anomaly_detection_output_dir() / f"yearly_rolling_zscore_rollingWindow={rolling_window}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def load_and_prepare_yearly_data() -> pd.DataFrame:
    """
    Load canonical dataset and prepare daily aggregates by year.
        
    Returns:
        DataFrame with daily aggregates and year grouping for all three analysis columns
    """
    print("📁 Loading canonical dataset...")
    canonical_file = get_canonical_data_file()
    df = pd.read_parquet(DATA_FILE)
    print(f"   Loaded {len(df):,} records from {canonical_file}")
    
    # Prepare base columns
    df['eff_gas_day'] = pd.to_datetime(df['eff_gas_day'])
    df = df.dropna(subset=['eff_gas_day', 'scheduled_quantity'])
    
    # Create the analysis columns
    df['netflow'] = df['scheduled_quantity'] * df['rec_del_sign']  # Directional flow
    
    # Extract year for grouping
    df['year'] = df['eff_gas_day'].dt.year
    
    print(f"📊 Data spans years: {df['year'].min()} - {df['year'].max()}")
    
    # Create daily aggregates across all pipelines
    print("🔄 Computing daily aggregates...")
    daily_agg = df.groupby(['eff_gas_day', 'year']).agg({
        'netflow': 'sum',
        'scheduled_quantity': 'sum'
    }).reset_index()
    
    # Apply log transformations using standardized formula
    print("🔢 Applying log transformations...")
    daily_agg['log_netflow'] = log_transform(daily_agg['netflow'])
    daily_agg['log_scheduled_quantity'] = log_transform(daily_agg['scheduled_quantity'])
    
    # Add day of year for comparative plotting
    daily_agg['day_of_year'] = daily_agg['eff_gas_day'].dt.dayofyear
    
    print(f"✅ Prepared {len(daily_agg):,} daily aggregate records")
    return daily_agg


def detect_yearly_anomalies(daily_agg: pd.DataFrame, rolling_window: int, z_threshold: float = 3.0) -> Dict[str, pd.DataFrame]:
    """
    Detect anomalies within each year separately using rolling z-score for both columns.
    
    Args:
        daily_agg: Daily aggregated data with year grouping
        rolling_window: Rolling window size in days
        z_threshold: Z-score threshold for anomaly detection
        
    Returns:
        Dictionary with column names as keys and DataFrames with anomaly flags as values
    """
    print(f"🔍 Detecting anomalies for all columns (window={rolling_window}, threshold={z_threshold})...")
    
    columns = ['netflow', 'scheduled_quantity']
    all_results = {}
    
    years = sorted(daily_agg['year'].unique())
    
    for column in columns:
        print(f"   📊 Processing {column}...")
        log_column = f"log_{column}"
        results = []
        
        for year in years:
            year_data = daily_agg[daily_agg['year'] == year].copy().sort_values('eff_gas_day')
            
            if len(year_data) < rolling_window * 2:  # Need enough data for rolling window
                if column == columns[0]:  # Only print warning once
                    print(f"     ⚠️  Skipping {year}: insufficient data ({len(year_data)} days)")
                continue
                
            # Create time series for anomaly detection
            ts = year_data.set_index('eff_gas_day')[log_column]
            
            # Detect anomalies using rolling z-score (within year)
            anomaly_flags = rolling_zscore(ts, window=rolling_window, z=z_threshold, consec=1)
            
            # Compute rolling statistics for visualization
            roll_mean = ts.rolling(window=rolling_window, center=True).mean()
            roll_std = ts.rolling(window=rolling_window, center=True).std()
            
            # Prepare results
            year_results = year_data.copy()
            year_results['is_anomaly'] = anomaly_flags.fillna(False).values
            year_results['rolling_mean'] = roll_mean.values
            year_results['rolling_std'] = roll_std.values
            year_results['column_analyzed'] = column
            
            # Compute z-scores for reference
            with np.errstate(divide='ignore', invalid='ignore'):
                year_results['zscore'] = (
                    (year_results[log_column] - year_results['rolling_mean']) / year_results['rolling_std']
                ).replace([np.inf, -np.inf], np.nan)
            
            results.append(year_results)
            
        if results:
            all_results[column] = pd.concat(results, ignore_index=True)
            total_anomalies = int(all_results[column]['is_anomaly'].sum())
            print(f"     ✅ {column}: {total_anomalies} total anomalies across all years")
        else:
            print(f"     ❌ {column}: No sufficient data for any year")
    
    if not all_results:
        raise ValueError("No columns had sufficient data for analysis")
        
    return all_results


def create_yearly_comparison_plot(all_results: Dict[str, pd.DataFrame], rolling_window: int, output_dir: Path):
    """
    Create 2x1 comparative plots showing anomaly patterns across years for both columns.
    
    Args:
        all_results: Dictionary with column names as keys and results DataFrames as values
        rolling_window: Rolling window size used
        output_dir: Directory to save plots
    """
    print("📊 Creating yearly comparison plots...")
    
    # Define the two columns to plot
    columns_to_plot = ['netflow', 'scheduled_quantity'] 
    log_columns = [f'log_{col}' for col in columns_to_plot]
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    
    # Get all years from the first available results
    first_results = next(iter(all_results.values()))
    years = sorted(first_results['year'].unique())
    
    # Define specific colors for each year
    year_colors = {
        2022: 'blue',
        2023: 'green', 
        2024: 'orange',
        2025: 'black'
    }
    colors = [year_colors.get(year, 'gray') for year in years]
    
    for i, (col, log_col) in enumerate(zip(columns_to_plot, log_columns)):
        ax = axes[i]
        
        if col in all_results:
            results = all_results[col]
            
            for j, year in enumerate(years):
                year_data = results[results['year'] == year].sort_values('day_of_year')
                
                if len(year_data) == 0:
                    continue
                    
                # Plot the log-transformed time series
                ax.plot(year_data['day_of_year'], year_data[log_col], 
                       alpha=0.7, linewidth=1.5, color=colors[j], label=f'{year}')
                
                # Highlight anomalies for this year
                anomalies = year_data[year_data['is_anomaly']]
                if len(anomalies) > 0:
                    ax.scatter(anomalies['day_of_year'], anomalies[log_col], 
                              color=colors[j], s=40, marker='o', alpha=0.8, 
                              edgecolor='red', linewidth=1.5, zorder=5)
        else:
            # If column not available, show empty plot with message
            ax.text(0.5, 0.5, f'No data available for {col}', 
                   transform=ax.transAxes, ha='center', va='center')
        
        # Formatting
        ax.set_xlabel('Day of Year' if i == 1 else '')
        ax.set_ylabel(f'Log {col.replace("_", " ").title()}')
        ax.set_title(f'Yearly Anomaly Comparison: {col.replace("_", " ").title()} (Window={rolling_window}d)')
        ax.grid(True, alpha=0.3)
        if i == 0:  # Only show legend on first subplot
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    
    # Save plot
    plot_file = output_dir / 'yearly_comparison.png'
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"   📊 Saved comparison plot: {plot_file}")


def run_yearly_anomaly_detection(rolling_window: int = 30):
    """
    Execute yearly anomaly detection analysis for both columns.
    
    Args:
        rolling_window: Size of rolling window for z-score calculation
    """
    print("🧘‍♀️ **Starting Yearly Anomaly Detection**")
    print("=" * 60)
    
    # Configuration info
    print(f"🔧 **Configuration:**")
    print(f"   Rolling Window: {rolling_window} days")
    print(f"   Z-Score Threshold: 3.0 standard deviations")
    print(f"   Analysis Columns: netflow, scheduled_quantity")
    print(f"   Detection Method: Per-year rolling z-score")
    print(f"   Data Source: data_transformed/canonical_dataset.parquet")
    print(f"   Log Transform: sign(x) * log(1 + abs(x))")
    
    # User guidance messages
    print(f"\n📋 **Analysis Options:**")
    print(f"   Rolling Window: Choose 1-360 days (current: {rolling_window})")
    print(f"   Analysis Type: Automatically analyzes both key columns")
    print(f"   💡 Tip: Use --rolling-window parameter to customize sensitivity")
    print(f"   📊 Note: Detects anomalies within each year separately")
    print(f"        Creates 2x1 plot comparing both columns across years")
    
    # Create output directory
    output_dir = create_output_dir(rolling_window)
    print(f"\n🎯 **Output Directory:** {output_dir}")
    
    # Load and prepare data
    daily_agg = load_and_prepare_yearly_data()
    
    # Detect anomalies for all columns
    all_results = detect_yearly_anomalies(daily_agg, rolling_window)
    
    # Create visualizations
    create_yearly_comparison_plot(all_results, rolling_window, output_dir)
    
    # Save results for each column
    total_anomalies_all = 0
    total_days_all = 0
    for column, results in all_results.items():
        results_file = output_dir / f'yearly_anomalies_{column}.csv'
        results.to_csv(results_file, index=False)
        total_anomalies_all += int(results['is_anomaly'].sum())
        total_days_all += len(results)
    
    # Summary statistics
    print(f"\n✅ **Results Summary:**")
    years_analyzed = len(daily_agg['year'].unique()) if daily_agg is not None else 0
    columns_analyzed = len(all_results)
    
    print(f"   Total anomalies detected: {total_anomalies_all}")
    print(f"   Years analyzed: {years_analyzed}")
    print(f"   Columns analyzed: {columns_analyzed}")
    print(f"   Total column-days: {total_days_all:,}")
    if total_days_all > 0:
        anomaly_rate = (total_anomalies_all / total_days_all) * 100
        print(f"   Overall anomaly rate: {anomaly_rate:.2f}%")
    print(f"   Rolling window: {rolling_window} days")
    
    # Per-column breakdown
    print(f"\n📊 **Per-Column Breakdown:**")
    for column, results in all_results.items():
        anomalies = int(results['is_anomaly'].sum())
        days = len(results)
        rate = (anomalies / days) * 100 if days > 0 else 0
        print(f"   {column}: {anomalies} anomalies in {days:,} days ({rate:.2f}%)")
    
    print(f"\n📁 **Files Generated:**")
    print(f"   📊 Yearly comparison plot: yearly_comparison.png")
    print(f"   📄 Anomaly results: yearly_anomalies_{{column}}.csv (one per column)")
    
    print(f"\n🎯 **Find Results At:**")
    print(f"   {output_dir}")


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Yearly Anomaly Detection for Natural Gas Pipeline Data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    Examples:
        # Run with default settings (30-day window, analyzes all 3 columns)
        python -m src.anomaly_detection.yearly_anomaly_detection
        
        # Run with 7-day window (more sensitive)
        python -m src.anomaly_detection.yearly_anomaly_detection --rolling-window 7
        
        # Run with 60-day window (less sensitive)
        python -m src.anomaly_detection.yearly_anomaly_detection --rolling-window 60
        
Note: This tool automatically analyzes both key columns:
- netflow (directional flow: scheduled_quantity * rec_del_sign)
- scheduled_quantity (raw planned gas volumes)
            """
    )
    
    parser.add_argument(
        '--rolling-window',
        type=int,
        default=30,
        help='Rolling window size in days (1-360, default: 30)'
    )
    
    args = parser.parse_args()
    
    # Validate parameters
    if not 1 <= args.rolling_window <= 360:
        print(f"❌ Error: Rolling window must be between 1-360 days (got: {args.rolling_window})")
        return
        
    if args.rolling_window < 7:
        print("⚠️  Warning: Rolling window < 7 days may produce noisy results")
    elif args.rolling_window > 90:
        print("⚠️  Warning: Rolling window > 90 days may miss short-term anomalies")
    
    # Run analysis
    try:
        run_yearly_anomaly_detection(rolling_window=args.rolling_window)
    except Exception as e:
        print(f"❌ Error during analysis: {str(e)}")
        raise


if __name__ == "__main__":
    main()
