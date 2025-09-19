#!/usr/bin/env python3
"""
Entity Counter Tool

Comprehensive entity analysis and counting including:
- Unique value counting across key columns
- Entity consolidation analysis (raw vs canonical)
- Top value frequency analysis
- Entity relationship exploration

Focuses on understanding the entity landscape in the dataset.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
import polars as pl
import pandas as pd
from dataclasses import dataclass
from collections import Counter


@dataclass
class EntityAnalysis:
    """Analysis results for a specific entity column."""
    column_name: str
    total_records: int
    unique_entities: int
    uniqueness_ratio: float
    top_entities: List[Tuple[str, int]]
    consolidation_info: Optional[Dict[str, Any]]


def count_unique_entities(df: pl.DataFrame, columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Count unique entities across key columns in the dataset.
    
    Args:
        df: Polars DataFrame with canonical dataset
        columns: Optional list of columns to analyze. If None, analyzes all key entity columns
        
    Returns:
        Dict containing entity counts and analysis including:
        - Per-column unique counts
        - Consolidation ratios for canonical vs original columns
        - Entity distribution statistics
        - Top entities by frequency
        
    Example:
        >>> df = pl.read_parquet("data_transformed/canonical_dataset.parquet")
        >>> entities = count_unique_entities(df)
        >>> print(f"Unique pipelines: {entities['entity_counts']['pipeline_name']}")
    """
    
    # Default entity columns if none specified
    if columns is None:
        columns = _get_key_entity_columns(df)
    
    # Count unique entities per column
    entity_counts = {}
    entity_analysis = {}
    
    for col in columns:
        if col in df.columns:
            analysis = _analyze_entity_column(df, col)
            entity_counts[col] = analysis.unique_entities
            entity_analysis[col] = analysis
    
    # Calculate consolidation ratios where applicable
    consolidation_ratios = _calculate_consolidation_ratios(df, entity_analysis)
    
    # Overall dataset entity metrics
    dataset_metrics = {
        'total_records': df.height,
        'analyzed_columns': len(entity_analysis),
        'entity_columns': columns
    }
    
    return {
        'dataset_metrics': dataset_metrics,
        'entity_counts': entity_counts,
        'entity_analysis': {col: analysis for col, analysis in entity_analysis.items()},
        'consolidation_ratios': consolidation_ratios
    }


def analyze_entity_consolidation(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Analyze entity consolidation between original and canonical columns.
    
    Args:
        df: Polars DataFrame with both original and canonical entity columns
        
    Returns:
        Dict with consolidation analysis including reduction ratios and mapping stats
        
    Example:
        >>> consolidation = analyze_entity_consolidation(df)
        >>> print(f"Pipeline consolidation: {consolidation['pipeline_name']['reduction_ratio']:.1f}%")
    """
    
    # Define entity column pairs (original -> canonical)
    entity_pairs = {
        'pipeline_name': 'er_pipeline_name_canonical',
        'connecting_pipeline': 'er_connecting_pipeline_canonical',
        'connecting_entity': 'er_connecting_entity_canonical',
        'loc_name': 'er_loc_name_canonical'
    }
    
    consolidation_results = {}
    
    for original_col, canonical_col in entity_pairs.items():
        if original_col in df.columns and canonical_col in df.columns:
            consolidation = _analyze_column_consolidation(df, original_col, canonical_col)
            consolidation_results[original_col] = consolidation
    
    # Overall consolidation summary
    total_original = sum(result['original_unique'] for result in consolidation_results.values())
    total_canonical = sum(result['canonical_unique'] for result in consolidation_results.values())
    
    overall_reduction = ((total_original - total_canonical) / total_original * 100) if total_original > 0 else 0
    
    return {
        'consolidation_by_column': consolidation_results,
        'overall_summary': {
            'total_original_entities': total_original,
            'total_canonical_entities': total_canonical,
            'overall_reduction_percentage': round(overall_reduction, 2)
        }
    }


def get_top_values(df: pl.DataFrame, column: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Get top values by frequency for a specific column.
    
    Args:
        df: Polars DataFrame
        column: Column name to analyze
        limit: Maximum number of top values to return
        
    Returns:
        List of dicts with value, count, and percentage information
        
    Raises:
        ValueError: If column doesn't exist in dataset
        
    Example:
        >>> top_pipelines = get_top_values(df, "pipeline_name", 5)
        >>> for item in top_pipelines:
        ...     print(f"{item['value']}: {item['count']} ({item['percentage']:.1f}%)")
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataset")
    
    # Get value counts
    value_counts = df.group_by(column).agg(
        pl.count().alias('count')
    ).sort('count', descending=True).limit(limit)
    
    total_records = df.height
    
    # Convert to list of dicts with percentages
    results = []
    for row in value_counts.iter_rows(named=True):
        value = row[column]
        count = row['count']
        percentage = (count / total_records) * 100 if total_records > 0 else 0
        
        results.append({
            'value': str(value) if value is not None else 'NULL',
            'count': count,
            'percentage': round(percentage, 2)
        })
    
    return results


def _get_key_entity_columns(df: pl.DataFrame) -> List[str]:
    """Identify key entity columns in the dataset."""
    key_columns = []
    
    # Prioritize canonical columns if available
    candidate_columns = [
        'er_pipeline_name_canonical', 'pipeline_name',
        'er_connecting_pipeline_canonical', 'connecting_pipeline',  
        'er_connecting_entity_canonical', 'connecting_entity',
        'er_loc_name_canonical', 'loc_name',
        'entity_name_canonical', 'entity_id',
        'state_abb', 'state', 'category_short'
    ]
    
    for col in candidate_columns:
        if col in df.columns:
            key_columns.append(col)
    
    return key_columns


def _analyze_entity_column(df: pl.DataFrame, column: str) -> EntityAnalysis:
    """Analyze a single entity column comprehensively."""
    
    # Basic counts
    total_records = df.height
    unique_count = df.select(pl.col(column).n_unique()).item()
    uniqueness_ratio = (unique_count / total_records) if total_records > 0 else 0
    
    # Top entities
    try:
        top_entities_df = df.group_by(column).agg(
            pl.count().alias('count')
        ).sort('count', descending=True).limit(10)
        
        top_entities = []
        for row in top_entities_df.iter_rows(named=True):
            value = row[column]
            count = row['count']
            top_entities.append((str(value) if value is not None else 'NULL', count))
            
    except Exception:
        top_entities = []
    
    # Check if this is a canonical column
    consolidation_info = None
    if column.startswith('er_') or column.endswith('_canonical'):
        # Try to find corresponding original column
        original_col = _find_corresponding_original_column(df.columns, column)
        if original_col:
            consolidation_info = _get_consolidation_info(df, original_col, column)
    
    return EntityAnalysis(
        column_name=column,
        total_records=total_records,
        unique_entities=unique_count,
        uniqueness_ratio=uniqueness_ratio,
        top_entities=top_entities,
        consolidation_info=consolidation_info
    )


def _analyze_column_consolidation(df: pl.DataFrame, original_col: str, canonical_col: str) -> Dict[str, Any]:
    """Analyze consolidation between an original and canonical column pair."""
    
    # Count unique values in each column
    original_unique = df.select(pl.col(original_col).n_unique()).item()
    canonical_unique = df.select(pl.col(canonical_col).n_unique()).item()
    
    # Calculate reduction
    reduction_count = original_unique - canonical_unique
    reduction_ratio = (reduction_count / original_unique * 100) if original_unique > 0 else 0
    
    # Sample mapping (original -> canonical)
    try:
        mapping_sample = df.select([original_col, canonical_col]).unique().limit(5)
        mapping_examples = []
        for row in mapping_sample.iter_rows(named=True):
            orig = str(row[original_col]) if row[original_col] is not None else 'NULL'
            canon = str(row[canonical_col]) if row[canonical_col] is not None else 'NULL'
            mapping_examples.append({'original': orig, 'canonical': canon})
    except:
        mapping_examples = []
    
    return {
        'original_unique': original_unique,
        'canonical_unique': canonical_unique,
        'reduction_count': reduction_count,
        'reduction_ratio': round(reduction_ratio, 2),
        'mapping_examples': mapping_examples
    }


def _calculate_consolidation_ratios(df: pl.DataFrame, entity_analysis: Dict[str, EntityAnalysis]) -> Dict[str, float]:
    """Calculate consolidation ratios for canonical vs original columns."""
    ratios = {}
    
    for col, analysis in entity_analysis.items():
        if analysis.consolidation_info:
            ratios[col] = analysis.consolidation_info['reduction_ratio']
    
    return ratios


def _find_corresponding_original_column(columns: List[str], canonical_column: str) -> Optional[str]:
    """Find the original column corresponding to a canonical column."""
    if canonical_column.startswith('er_') and canonical_column.endswith('_canonical'):
        # Extract middle part: er_pipeline_name_canonical -> pipeline_name
        original_name = canonical_column[3:-10]
        return original_name if original_name in columns else None
    return None


def _get_consolidation_info(df: pl.DataFrame, original_col: str, canonical_col: str) -> Dict[str, Any]:
    """Get consolidation information between original and canonical columns."""
    try:
        return _analyze_column_consolidation(df, original_col, canonical_col)
    except:
        return {'error': 'Could not compute consolidation info'}


# Console display utilities
def print_entity_summary(df: pl.DataFrame) -> None:
    """Print formatted entity analysis summary to console."""
    entities = count_unique_entities(df)
    
    print("\n" + "="*60)
    print("🏷️  ENTITY ANALYSIS SUMMARY")
    print("="*60)
    
    # Dataset overview
    metrics = entities['dataset_metrics']
    print(f"📊 Dataset: {metrics['total_records']:,} records")
    print(f"🔍 Analyzed: {metrics['analyzed_columns']} entity columns")
    
    # Entity counts
    print(f"\n📈 Entity Counts:")
    for col, count in entities['entity_counts'].items():
        analysis = entities['entity_analysis'][col]
        uniqueness_pct = analysis.uniqueness_ratio * 100
        print(f"   {col}: {count:,} unique entities ({uniqueness_pct:.1f}% uniqueness)")
    
    # Consolidation highlights
    if entities['consolidation_ratios']:
        print(f"\n🔗 Consolidation Impact:")
        for col, ratio in entities['consolidation_ratios'].items():
            print(f"   {col}: {ratio:.1f}% reduction from entity resolution")
    
    # Top entities sample
    print(f"\n🔝 Sample Top Entities:")
    for col, analysis in list(entities['entity_analysis'].items())[:2]:  # Show first 2 columns
        if analysis.top_entities:
            print(f"   {col}:")
            for entity, count in analysis.top_entities[:3]:  # Top 3 per column
                pct = (count / analysis.total_records) * 100
                print(f"     • {entity}: {count:,} records ({pct:.1f}%)")
    
    print("="*60)


def save_entity_analysis_to_csv(df: pl.DataFrame, output_path: Path) -> None:
    """Save comprehensive entity analysis to CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    entities = count_unique_entities(df)
    
    # Create detailed entity analysis report
    rows = []
    for col, analysis in entities['entity_analysis'].items():
        # Get consolidation info if available
        consolidation = analysis.consolidation_info or {}
        
        rows.append({
            'column_name': col,
            'total_records': analysis.total_records,
            'unique_entities': analysis.unique_entities,
            'uniqueness_percentage': round(analysis.uniqueness_ratio * 100, 2),
            'top_entity': analysis.top_entities[0][0] if analysis.top_entities else '',
            'top_entity_count': analysis.top_entities[0][1] if analysis.top_entities else 0,
            'is_canonical': col.startswith('er_') or col.endswith('_canonical'),
            'consolidation_reduction': consolidation.get('reduction_ratio', ''),
            'original_unique_count': consolidation.get('original_unique', ''),
            'canonical_unique_count': consolidation.get('canonical_unique', '')
        })
    
    entity_df = pd.DataFrame(rows)
    entity_df.to_csv(output_path, index=False)
    print(f"✅ Entity analysis saved to: {output_path}")
