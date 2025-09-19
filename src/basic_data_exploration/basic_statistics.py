#!/usr/bin/env python3
"""
Basic Statistics Tool

Provides essential statistical summaries and analysis including:
- Numeric column statistics (mean, median, std, quartiles)
- Value range analysis
- Distribution insights
- Temporal statistics for date columns

Focuses on quick statistical insights without heavy computation.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import polars as pl
import pandas as pd
from dataclasses import dataclass
from datetime import datetime


@dataclass
class StatsSummary:
    """Statistical summary for a numeric column."""
    column: str
    count: int
    mean: float
    median: float
    std: float
    min_val: float
    max_val: float
    q25: float
    q75: float
    range_span: float
    outliers_count: int


def compute_basic_stats(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Compute basic statistical summaries for all numeric columns.
    
    Args:
        df: Polars DataFrame with canonical dataset
        
    Returns:
        Dict containing statistical summaries including:
        - Numeric columns statistics
        - Value ranges and distributions
        - Outlier detection results
        - Temporal analysis for date columns
        
    Example:
        >>> df = pl.read_parquet("data_transformed/canonical_dataset.parquet")
        >>> stats = compute_basic_stats(df)
        >>> print(f"Analyzed {len(stats['numeric_columns'])} numeric columns")
    """
    
    # Identify numeric columns
    numeric_columns = []
    date_columns = []
    text_columns = []
    
    for col, dtype in df.schema.items():
        if dtype in [pl.Int64, pl.Int32, pl.Float64, pl.Float32]:
            numeric_columns.append(col)
        elif dtype in [pl.Date, pl.Datetime]:
            date_columns.append(col)
        elif dtype in [pl.Utf8, pl.String]:
            text_columns.append(col)
    
    # Compute statistics for numeric columns
    numeric_stats = {}
    for col in numeric_columns:
        try:
            stats_summary = _compute_column_stats(df, col)
            numeric_stats[col] = stats_summary
        except Exception as e:
            numeric_stats[col] = f"Error computing stats: {str(e)}"
    
    # Temporal statistics for date columns
    temporal_stats = {}
    for col in date_columns:
        try:
            temp_stats = _compute_temporal_stats(df, col)
            temporal_stats[col] = temp_stats
        except Exception as e:
            temporal_stats[col] = f"Error computing temporal stats: {str(e)}"
    
    # Dataset overview
    dataset_overview = {
        'total_columns': df.width,
        'numeric_columns': len(numeric_columns),
        'date_columns': len(date_columns),
        'text_columns': len(text_columns),
        'total_rows': df.height
    }
    
    return {
        'dataset_overview': dataset_overview,
        'numeric_columns': numeric_columns,
        'date_columns': date_columns,
        'numeric_statistics': numeric_stats,
        'temporal_statistics': temporal_stats
    }


def get_numeric_summary(df: pl.DataFrame, column: str) -> StatsSummary:
    """
    Get detailed numeric summary for a specific column.
    
    Args:
        df: Polars DataFrame
        column: Name of numeric column to analyze
        
    Returns:
        StatsSummary dataclass with comprehensive statistics
        
    Raises:
        ValueError: If column doesn't exist or isn't numeric
        
    Example:
        >>> summary = get_numeric_summary(df, "scheduled_quantity")
        >>> print(f"Mean: {summary.mean:,.0f}, Std: {summary.std:,.0f}")
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataset")
    
    dtype = df.schema[column]
    if dtype not in [pl.Int64, pl.Int32, pl.Float64, pl.Float32]:
        raise ValueError(f"Column '{column}' is not numeric (type: {dtype})")
    
    return _compute_column_stats(df, column)


def get_value_ranges(df: pl.DataFrame) -> pd.DataFrame:
    """
    Get value ranges for all numeric columns as a summary table.
    
    Args:
        df: Polars DataFrame
        
    Returns:
        Pandas DataFrame with columns: column_name, min_value, max_value, range_span
        
    Example:
        >>> ranges_df = get_value_ranges(df)
        >>> print(ranges_df.to_string())
    """
    rows = []
    
    for col, dtype in df.schema.items():
        if dtype in [pl.Int64, pl.Int32, pl.Float64, pl.Float32]:
            try:
                # Compute min, max for this column
                stats = df.select([
                    pl.col(col).min().alias('min_val'),
                    pl.col(col).max().alias('max_val'),
                    pl.col(col).count().alias('count')
                ])
                
                min_val = stats.select('min_val').item()
                max_val = stats.select('max_val').item()
                count = stats.select('count').item()
                
                if min_val is not None and max_val is not None:
                    range_span = max_val - min_val
                    rows.append({
                        'column_name': col,
                        'min_value': min_val,
                        'max_value': max_val,
                        'range_span': range_span,
                        'non_null_count': count
                    })
            except Exception:
                continue
    
    return pd.DataFrame(rows)


def _compute_column_stats(df: pl.DataFrame, column: str) -> StatsSummary:
    """Compute comprehensive statistics for a numeric column."""
    
    # Core statistics
    stats = df.select([
        pl.col(column).count().alias('count'),
        pl.col(column).mean().alias('mean'),
        pl.col(column).median().alias('median'),
        pl.col(column).std().alias('std'),
        pl.col(column).min().alias('min_val'),
        pl.col(column).max().alias('max_val'),
        pl.col(column).quantile(0.25).alias('q25'),
        pl.col(column).quantile(0.75).alias('q75')
    ])
    
    # Extract values
    count = stats.select('count').item()
    mean_val = stats.select('mean').item() or 0
    median_val = stats.select('median').item() or 0
    std_val = stats.select('std').item() or 0
    min_val = stats.select('min_val').item() or 0
    max_val = stats.select('max_val').item() or 0
    q25_val = stats.select('q25').item() or 0
    q75_val = stats.select('q75').item() or 0
    
    range_span = max_val - min_val
    
    # Simple outlier detection using IQR method
    iqr = q75_val - q25_val
    outlier_threshold_low = q25_val - 1.5 * iqr
    outlier_threshold_high = q75_val + 1.5 * iqr
    
    try:
        outliers_count = df.filter(
            (pl.col(column) < outlier_threshold_low) | 
            (pl.col(column) > outlier_threshold_high)
        ).height
    except:
        outliers_count = 0
    
    return StatsSummary(
        column=column,
        count=count,
        mean=mean_val,
        median=median_val,
        std=std_val,
        min_val=min_val,
        max_val=max_val,
        q25=q25_val,
        q75=q75_val,
        range_span=range_span,
        outliers_count=outliers_count
    )


def _compute_temporal_stats(df: pl.DataFrame, column: str) -> Dict[str, Any]:
    """Compute temporal statistics for date/datetime columns."""
    
    # Basic temporal statistics
    stats = df.select([
        pl.col(column).count().alias('count'),
        pl.col(column).min().alias('earliest'),
        pl.col(column).max().alias('latest'),
        pl.col(column).n_unique().alias('unique_dates')
    ])
    
    count = stats.select('count').item()
    earliest = stats.select('earliest').item()
    latest = stats.select('latest').item()
    unique_dates = stats.select('unique_dates').item()
    
    # Calculate time span
    time_span_days = None
    if earliest and latest:
        try:
            if hasattr(earliest, 'date'):
                earliest_date = earliest.date()
                latest_date = latest.date()
            else:
                earliest_date = earliest
                latest_date = latest
            time_span_days = (latest_date - earliest_date).days
        except:
            time_span_days = None
    
    return {
        'count': count,
        'earliest_date': str(earliest) if earliest else None,
        'latest_date': str(latest) if latest else None,
        'unique_dates': unique_dates,
        'time_span_days': time_span_days,
        'date_coverage': round((unique_dates / time_span_days) * 100, 2) if time_span_days and time_span_days > 0 else None
    }


# Console display utilities
def print_statistics_summary(df: pl.DataFrame) -> None:
    """Print formatted statistical summary to console."""
    stats = compute_basic_stats(df)
    
    print("\n" + "="*60)
    print("📊 BASIC STATISTICS SUMMARY")
    print("="*60)
    
    # Dataset overview
    overview = stats['dataset_overview']
    print(f"📈 Dataset: {overview['total_rows']:,} rows × {overview['total_columns']} columns")
    print(f"🔢 Numeric columns: {overview['numeric_columns']}")
    print(f"📅 Date columns: {overview['date_columns']}")
    print(f"📝 Text columns: {overview['text_columns']}")
    
    # Numeric statistics highlights
    if stats['numeric_statistics']:
        print(f"\n📊 Key Numeric Statistics:")
        for col, summary in list(stats['numeric_statistics'].items())[:3]:  # Show top 3
            if isinstance(summary, StatsSummary):
                print(f"   {col}:")
                print(f"     Mean: {summary.mean:,.2f}, Median: {summary.median:,.2f}")
                print(f"     Range: {summary.min_val:,.2f} to {summary.max_val:,.2f}")
                if summary.outliers_count > 0:
                    print(f"     Outliers: {summary.outliers_count:,} ({summary.outliers_count/summary.count*100:.1f}%)")
    
    # Temporal statistics highlights
    if stats['temporal_statistics']:
        print(f"\n📅 Temporal Analysis:")
        for col, temp_stats in stats['temporal_statistics'].items():
            if isinstance(temp_stats, dict):
                print(f"   {col}:")
                if temp_stats.get('earliest_date') and temp_stats.get('latest_date'):
                    print(f"     Period: {temp_stats['earliest_date']} to {temp_stats['latest_date']}")
                if temp_stats.get('time_span_days'):
                    print(f"     Span: {temp_stats['time_span_days']} days")
                if temp_stats.get('unique_dates'):
                    print(f"     Unique dates: {temp_stats['unique_dates']:,}")
    
    print("="*60)


def save_statistics_to_csv(df: pl.DataFrame, output_path: Path) -> None:
    """Save comprehensive statistics to CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    stats = compute_basic_stats(df)
    
    # Create detailed statistics report
    rows = []
    for col, summary in stats['numeric_statistics'].items():
        if isinstance(summary, StatsSummary):
            rows.append({
                'column_name': col,
                'data_type': str(df.schema[col]),
                'count': summary.count,
                'mean': round(summary.mean, 4),
                'median': round(summary.median, 4),
                'std': round(summary.std, 4),
                'min': summary.min_val,
                'max': summary.max_val,
                'q25': round(summary.q25, 4),
                'q75': round(summary.q75, 4),
                'range_span': round(summary.range_span, 4),
                'outliers_count': summary.outliers_count,
                'outliers_percentage': round((summary.outliers_count / summary.count) * 100, 2) if summary.count > 0 else 0
            })
    
    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(output_path, index=False)
    print(f"✅ Statistics saved to: {output_path}")
