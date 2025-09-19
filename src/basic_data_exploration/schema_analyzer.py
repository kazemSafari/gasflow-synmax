#!/usr/bin/env python3
"""
Schema Analyzer Tool

Provides comprehensive schema analysis for the canonical dataset including:
- Column information and data types
- Entity resolution column mapping
- Sample values and basic metadata
- Schema validation and completeness

Focuses on tabular outputs suitable for console display and CSV export.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import polars as pl
import pandas as pd
from dataclasses import dataclass


@dataclass 
class ColumnInfo:
    """Structured information about a dataset column."""
    name: str
    dtype: str
    is_canonical: bool
    original_column: Optional[str]
    sample_values: List[str]
    null_count: int
    null_percentage: float
    unique_count: int
    unique_percentage: float


def analyze_schema(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Comprehensive schema analysis of the dataset.
    
    Args:
        df: Polars DataFrame with canonical dataset
        
    Returns:
        Dict containing complete schema analysis including:
        - Basic dataset metrics (rows, columns, memory)
        - Column categorization (canonical vs original)
        - Entity resolution mapping summary
        - Data type distribution
        
    Example:
        >>> df = pl.read_parquet("data_transformed/canonical_dataset.parquet")
        >>> schema = analyze_schema(df)
        >>> print(f"Dataset: {schema['basic_info']['row_count']} rows x {schema['basic_info']['column_count']} cols")
    """
    
    # Basic dataset information
    basic_info = {
        'row_count': df.height,
        'column_count': df.width,
        'memory_usage_mb': round(df.estimated_size('mb'), 2) if hasattr(df, 'estimated_size') else 'unknown'
    }
    
    # Categorize columns by type
    canonical_columns = [col for col in df.columns if col.startswith('er_') or col.endswith('_canonical')]
    original_columns = [col for col in df.columns if not col.startswith('er_') and not col.endswith('_canonical')]
    
    # Entity resolution column mapping
    er_mapping = _detect_er_mapping(df.columns)
    
    # Data type analysis
    dtype_summary = {}
    for col, dtype in df.schema.items():
        dtype_str = str(dtype)
        if dtype_str not in dtype_summary:
            dtype_summary[dtype_str] = 0
        dtype_summary[dtype_str] += 1
    
    return {
        'basic_info': basic_info,
        'column_categories': {
            'canonical_columns': canonical_columns,
            'original_columns': original_columns,
            'canonical_count': len(canonical_columns),
            'original_count': len(original_columns)
        },
        'entity_resolution': er_mapping,
        'data_types': dtype_summary
    }


def get_column_info(df: pl.DataFrame, column_name: str) -> ColumnInfo:
    """
    Get detailed information about a specific column.
    
    Args:
        df: Polars DataFrame
        column_name: Name of column to analyze
        
    Returns:
        ColumnInfo dataclass with comprehensive column details
        
    Raises:
        ValueError: If column doesn't exist in dataset
        
    Example:
        >>> info = get_column_info(df, "pipeline_name")
        >>> print(f"{info.name}: {info.unique_count} unique values, {info.null_percentage:.1f}% missing")
    """
    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in dataset")
    
    # Basic column statistics
    col_data = df.select(column_name)
    null_count = col_data.null_count().item()
    null_percentage = (null_count / df.height) * 100 if df.height > 0 else 0
    unique_count = col_data.n_unique()
    unique_percentage = (unique_count / df.height) * 100 if df.height > 0 else 0
    
    # Sample values (non-null, deduplicated)
    sample_values = []
    try:
        non_null_values = col_data.drop_nulls().unique().limit(5)
        sample_values = [str(val) for val in non_null_values.to_series().to_list()]
    except:
        sample_values = ["Unable to extract samples"]
    
    # Determine if canonical and find original column
    is_canonical = column_name.startswith('er_') or column_name.endswith('_canonical')
    original_column = _find_original_column(column_name) if is_canonical else None
    
    return ColumnInfo(
        name=column_name,
        dtype=str(df.schema[column_name]),
        is_canonical=is_canonical,
        original_column=original_column,
        sample_values=sample_values,
        null_count=null_count,
        null_percentage=null_percentage,
        unique_count=unique_count,
        unique_percentage=unique_percentage
    )


def get_data_types(df: pl.DataFrame) -> pd.DataFrame:
    """
    Get data types summary as a pandas DataFrame for easy display.
    
    Args:
        df: Polars DataFrame
        
    Returns:
        Pandas DataFrame with columns: column_name, data_type, category
        
    Example:
        >>> types_df = get_data_types(df)
        >>> print(types_df.to_string())
    """
    rows = []
    for col, dtype in df.schema.items():
        category = _categorize_column(col, dtype)
        rows.append({
            'column_name': col,
            'data_type': str(dtype),
            'category': category
        })
    
    return pd.DataFrame(rows)


def _detect_er_mapping(columns: List[str]) -> Dict[str, Any]:
    """Detect entity resolution column mapping patterns."""
    er_columns = [col for col in columns if col.startswith('er_') and col.endswith('_canonical')]
    original_keys = ['pipeline_name', 'connecting_pipeline', 'connecting_entity', 'loc_name']
    
    mappings = {}
    for er_col in er_columns:
        for key in original_keys:
            if key in er_col:
                mappings[key] = er_col
                break
    
    return {
        'mapped_columns': mappings,
        'er_column_count': len(er_columns),
        'coverage': len(mappings) / len(original_keys) * 100 if original_keys else 0
    }


def _find_original_column(canonical_column: str) -> Optional[str]:
    """Find the original column name for a canonical column."""
    if canonical_column.startswith('er_') and canonical_column.endswith('_canonical'):
        # Extract the middle part: er_pipeline_name_canonical -> pipeline_name
        return canonical_column[3:-10]  # Remove 'er_' prefix and '_canonical' suffix
    return None


def _categorize_column(column_name: str, dtype) -> str:
    """Categorize column by business meaning."""
    name_lower = column_name.lower()
    
    # Entity resolution columns
    if column_name.startswith('er_') or column_name.endswith('_canonical'):
        return 'canonical_entity'
    
    # Business categories based on column names
    if any(key in name_lower for key in ['pipeline', 'entity', 'loc_name']):
        return 'infrastructure'
    elif any(key in name_lower for key in ['state', 'county', 'region']):
        return 'geographic'
    elif 'quantity' in name_lower or 'volume' in name_lower:
        return 'volume_measure'
    elif 'day' in name_lower or 'date' in name_lower or 'time' in name_lower:
        return 'temporal'
    elif 'category' in name_lower or 'sign' in name_lower:
        return 'categorical'
    elif 'id' in name_lower:
        return 'identifier'
    else:
        return 'other'


# Additional utility functions for console display
def print_schema_summary(df: pl.DataFrame) -> None:
    """Print a formatted schema summary to console."""
    analysis = analyze_schema(df)
    
    print("\n" + "="*60)
    print("📋 DATASET SCHEMA SUMMARY")
    print("="*60)
    
    # Basic info
    info = analysis['basic_info']
    print(f"📊 Dataset Size: {info['row_count']:,} rows × {info['column_count']} columns")
    if info['memory_usage_mb'] != 'unknown':
        print(f"💾 Memory Usage: {info['memory_usage_mb']} MB")
    
    # Column categories
    cats = analysis['column_categories']
    print(f"🏷️  Column Types: {cats['canonical_count']} canonical, {cats['original_count']} original")
    
    # Entity resolution
    er = analysis['entity_resolution']
    print(f"🔗 Entity Resolution: {len(er['mapped_columns'])} mapped columns ({er['coverage']:.0f}% coverage)")
    
    # Data types
    print(f"\n📝 Data Type Distribution:")
    for dtype, count in analysis['data_types'].items():
        print(f"   {dtype}: {count} columns")
    
    print("="*60)


def save_schema_to_csv(df: pl.DataFrame, output_path: Path) -> None:
    """Save complete schema analysis to CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create detailed column analysis
    rows = []
    for col in df.columns:
        info = get_column_info(df, col)
        rows.append({
            'column_name': info.name,
            'data_type': info.dtype,
            'is_canonical': info.is_canonical,
            'original_column': info.original_column or '',
            'category': _categorize_column(info.name, df.schema[info.name]),
            'null_count': info.null_count,
            'null_percentage': round(info.null_percentage, 2),
            'unique_count': info.unique_count, 
            'unique_percentage': round(info.unique_percentage, 2),
            'sample_values': '; '.join(info.sample_values[:3])  # Limit for CSV
        })
    
    schema_df = pd.DataFrame(rows)
    schema_df.to_csv(output_path, index=False)
    print(f"✅ Schema analysis saved to: {output_path}")
