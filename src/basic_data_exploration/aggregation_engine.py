#!/usr/bin/env python3
"""
Aggregation Engine Tool

Simple dimensional aggregations and summary computations including:
- Basic aggregations by key dimensions (state, category, time)
- Total volume and transaction count summaries
- Group-by analysis with multiple metrics
- Time-based aggregations

Focuses on fast, straightforward aggregations without complex analytics.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
import polars as pl
import pandas as pd
from dataclasses import dataclass


@dataclass
class AggregationResult:
    """Results from a dimensional aggregation."""
    dimension: str
    total_records: int
    unique_groups: int
    aggregated_data: pd.DataFrame
    summary_stats: Dict[str, Any]


def aggregate_by_dimension(df: pl.DataFrame, dimension: str, 
                         metrics: Optional[List[str]] = None) -> AggregationResult:
    """
    Aggregate data by a specified dimension with multiple metrics.
    
    Args:
        df: Polars DataFrame with canonical dataset
        dimension: Column name to group by (e.g., 'state_abb', 'category_short')
        metrics: List of metric columns to aggregate. If None, uses common metrics
        
    Returns:
        AggregationResult with aggregated data and summary statistics
        
    Raises:
        ValueError: If dimension column doesn't exist
        
    Example:
        >>> result = aggregate_by_dimension(df, "state_abb")
        >>> print(f"Aggregated {result.total_records} records into {result.unique_groups} states")
        >>> print(result.aggregated_data.head())
    """
    if dimension not in df.columns:
        raise ValueError(f"Dimension column '{dimension}' not found in dataset")
    
    # Default metrics if none specified
    if metrics is None:
        metrics = _get_default_metrics(df)
    
    # Validate metrics exist
    valid_metrics = [m for m in metrics if m in df.columns]
    if not valid_metrics:
        raise ValueError("No valid metric columns found in dataset")
    
    # Perform aggregation
    try:
        agg_expressions = []
        
        # Count of records
        agg_expressions.append(pl.count().alias('record_count'))
        
        # For each metric, compute sum and mean if numeric
        for metric in valid_metrics:
            dtype = df.schema[metric]
            if dtype in [pl.Int64, pl.Int32, pl.Float64, pl.Float32]:
                agg_expressions.extend([
                    pl.col(metric).sum().alias(f'{metric}_total'),
                    pl.col(metric).mean().alias(f'{metric}_mean'),
                    pl.col(metric).count().alias(f'{metric}_non_null_count')
                ])
            else:
                # For non-numeric, just count unique values
                agg_expressions.append(
                    pl.col(metric).n_unique().alias(f'{metric}_unique_count')
                )
        
        # Execute aggregation
        aggregated = df.group_by(dimension).agg(agg_expressions).sort('record_count', descending=True)
        
        # Convert to pandas for easier display
        agg_df = aggregated.to_pandas()
        
        # Summary statistics
        total_records = df.height
        unique_groups = aggregated.height
        
        summary_stats = {
            'total_records': total_records,
            'unique_groups': unique_groups,
            'average_records_per_group': round(total_records / unique_groups, 2) if unique_groups > 0 else 0,
            'metrics_analyzed': valid_metrics
        }
        
        return AggregationResult(
            dimension=dimension,
            total_records=total_records,
            unique_groups=unique_groups,
            aggregated_data=agg_df,
            summary_stats=summary_stats
        )
        
    except Exception as e:
        raise RuntimeError(f"Aggregation failed: {str(e)}")


def compute_totals(df: pl.DataFrame, metric_columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Compute total values for key metric columns.
    
    Args:
        df: Polars DataFrame
        metric_columns: List of columns to compute totals for. If None, uses numeric columns
        
    Returns:
        Dict with total computations and dataset summary
        
    Example:
        >>> totals = compute_totals(df, ["scheduled_quantity"])
        >>> print(f"Total scheduled quantity: {totals['totals']['scheduled_quantity']:,.0f}")
    """
    
    # Default to numeric columns if none specified
    if metric_columns is None:
        metric_columns = []
        for col, dtype in df.schema.items():
            if dtype in [pl.Int64, pl.Int32, pl.Float64, pl.Float32]:
                metric_columns.append(col)
    
    # Validate columns exist
    valid_columns = [col for col in metric_columns if col in df.columns]
    
    # Compute totals
    totals = {}
    non_null_counts = {}
    
    for col in valid_columns:
        try:
            # Compute total and non-null count
            stats = df.select([
                pl.col(col).sum().alias('total'),
                pl.col(col).count().alias('non_null_count')
            ])
            
            total = stats.select('total').item()
            non_null_count = stats.select('non_null_count').item()
            
            totals[col] = total if total is not None else 0
            non_null_counts[col] = non_null_count
            
        except Exception:
            totals[col] = 0
            non_null_counts[col] = 0
    
    # Dataset summary
    dataset_summary = {
        'total_rows': df.height,
        'columns_analyzed': len(valid_columns),
        'columns_with_data': len([col for col, count in non_null_counts.items() if count > 0])
    }
    
    return {
        'totals': totals,
        'non_null_counts': non_null_counts,
        'dataset_summary': dataset_summary
    }


def summarize_by_groups(df: pl.DataFrame, group_columns: List[str], 
                       metrics: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Summarize data by multiple grouping columns.
    
    Args:
        df: Polars DataFrame
        group_columns: List of columns to group by
        metrics: List of metric columns to summarize
        
    Returns:
        Pandas DataFrame with grouped summary
        
    Example:
        >>> summary = summarize_by_groups(df, ["state_abb", "category_short"])
        >>> print(summary.head())
    """
    
    # Validate group columns exist
    valid_groups = [col for col in group_columns if col in df.columns]
    if not valid_groups:
        raise ValueError("No valid group columns found in dataset")
    
    # Default metrics
    if metrics is None:
        metrics = _get_default_metrics(df)
    
    valid_metrics = [m for m in metrics if m in df.columns]
    
    # Build aggregation expressions
    agg_expressions = [pl.count().alias('record_count')]
    
    for metric in valid_metrics:
        dtype = df.schema[metric]
        if dtype in [pl.Int64, pl.Int32, pl.Float64, pl.Float32]:
            agg_expressions.extend([
                pl.col(metric).sum().alias(f'{metric}_sum'),
                pl.col(metric).mean().alias(f'{metric}_avg')
            ])
        else:
            agg_expressions.append(
                pl.col(metric).n_unique().alias(f'{metric}_unique')
            )
    
    # Execute grouping
    try:
        grouped = df.group_by(valid_groups).agg(agg_expressions).sort('record_count', descending=True)
        return grouped.to_pandas()
    except Exception as e:
        raise RuntimeError(f"Group summarization failed: {str(e)}")


def _get_default_metrics(df: pl.DataFrame) -> List[str]:
    """Get default metric columns for aggregation."""
    default_metrics = []
    
    # Prioritized metric columns
    priority_metrics = [
        'scheduled_quantity', 'volume', 'amount',  # Volume measures
        'transaction_count', 'record_count'       # Count measures
    ]
    
    # Add priority metrics that exist
    for metric in priority_metrics:
        if metric in df.columns:
            default_metrics.append(metric)
    
    # Add other numeric columns
    for col, dtype in df.schema.items():
        if dtype in [pl.Int64, pl.Int32, pl.Float64, pl.Float32]:
            if col not in default_metrics:
                default_metrics.append(col)
    
    return default_metrics


# Specific aggregation functions for common use cases
def aggregate_by_state(df: pl.DataFrame) -> pd.DataFrame:
    """Aggregate data by state with standard gas pipeline metrics."""
    state_col = 'state_abb' if 'state_abb' in df.columns else 'state'
    if state_col not in df.columns:
        raise ValueError("No state column found (state_abb or state)")
    
    result = aggregate_by_dimension(df, state_col)
    return result.aggregated_data


def aggregate_by_category(df: pl.DataFrame) -> pd.DataFrame:
    """Aggregate data by category with standard metrics."""
    category_col = 'category_short'
    if category_col not in df.columns:
        raise ValueError("Category column 'category_short' not found")
    
    result = aggregate_by_dimension(df, category_col)
    return result.aggregated_data


def aggregate_by_time(df: pl.DataFrame, time_column: str = 'eff_gas_day', 
                     frequency: str = 'monthly') -> pd.DataFrame:
    """
    Aggregate data by time periods.
    
    Args:
        df: Polars DataFrame
        time_column: Name of date column
        frequency: Time frequency ('daily', 'monthly', 'yearly')
        
    Returns:
        Pandas DataFrame with time-based aggregation
    """
    if time_column not in df.columns:
        raise ValueError(f"Time column '{time_column}' not found")
    
    try:
        # Convert to datetime if needed
        df_temp = df.with_columns([
            pl.col(time_column).cast(pl.Date).alias('date_col')
        ])
        
        # Create time grouping based on frequency
        if frequency == 'monthly':
            time_expr = pl.col('date_col').dt.truncate('1mo').alias('time_period')
        elif frequency == 'yearly':
            time_expr = pl.col('date_col').dt.truncate('1y').alias('time_period')
        else:  # daily
            time_expr = pl.col('date_col').alias('time_period')
        
        df_temp = df_temp.with_columns([time_expr])
        
        # Aggregate by time period
        metrics = _get_default_metrics(df)
        agg_expressions = [pl.count().alias('record_count')]
        
        for metric in metrics:
            if metric in df.columns:
                dtype = df.schema[metric]
                if dtype in [pl.Int64, pl.Int32, pl.Float64, pl.Float32]:
                    agg_expressions.extend([
                        pl.col(metric).sum().alias(f'{metric}_total'),
                        pl.col(metric).mean().alias(f'{metric}_average')
                    ])
        
        time_agg = df_temp.group_by('time_period').agg(agg_expressions).sort('time_period')
        return time_agg.to_pandas()
        
    except Exception as e:
        raise RuntimeError(f"Time aggregation failed: {str(e)}")


# Console display utilities
def print_aggregation_summary(result: AggregationResult) -> None:
    """Print formatted aggregation summary to console."""
    print(f"\n" + "="*60)
    print(f"📊 AGGREGATION SUMMARY - {result.dimension.upper()}")
    print("="*60)
    
    stats = result.summary_stats
    print(f"📈 Aggregated: {stats['total_records']:,} records into {stats['unique_groups']} groups")
    print(f"📊 Average per group: {stats['average_records_per_group']:.1f} records")
    print(f"🔢 Metrics analyzed: {len(stats['metrics_analyzed'])}")
    
    # Show top groups
    if len(result.aggregated_data) > 0:
        print(f"\n🔝 Top Groups by Record Count:")
        top_groups = result.aggregated_data.head(5)
        for idx, row in top_groups.iterrows():
            dimension_val = row[result.dimension]
            record_count = row['record_count']
            print(f"   {dimension_val}: {record_count:,} records")
    
    print("="*60)


def save_aggregation_to_csv(result: AggregationResult, output_path: Path) -> None:
    """Save aggregation results to CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    result.aggregated_data.to_csv(output_path, index=False)
    print(f"✅ Aggregation results saved to: {output_path}")
