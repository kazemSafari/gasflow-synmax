"""
Basic Data Exploration Module

Simple tools for basic data profiling, schema analysis, and statistical summaries.
Focused on tabular outputs and console summaries without visualizations.

This module provides fundamental data exploration capabilities including:
- Schema and column analysis  
- Data quality assessment
- Basic statistical summaries
- Entity counting and unique value analysis
- Simple dimensional aggregations

All tools return structured data suitable for console display and CSV export.
"""

__version__ = "1.0.0"

# Import main tools for easy access
from .schema_analyzer import analyze_schema, get_column_info, get_data_types
from .data_quality_checker import check_data_quality, analyze_missing_data, find_duplicates
from .basic_statistics import compute_basic_stats, get_numeric_summary, get_value_ranges
from .entity_counter import count_unique_entities, analyze_entity_consolidation, get_top_values
from .aggregation_engine import (
    aggregate_by_dimension, compute_totals, summarize_by_groups,
    aggregate_by_state, aggregate_by_category, aggregate_by_time
)

__all__ = [
    # Schema analysis
    'analyze_schema',
    'get_column_info', 
    'get_data_types',
    
    # Data quality
    'check_data_quality',
    'analyze_missing_data',
    'find_duplicates',
    
    # Statistics
    'compute_basic_stats',
    'get_numeric_summary',
    'get_value_ranges',
    
    # Entity analysis
    'count_unique_entities',
    'analyze_entity_consolidation',
    'get_top_values',
    
    # Aggregations
    'aggregate_by_dimension',
    'compute_totals',
    'summarize_by_groups',
    'aggregate_by_state',
    'aggregate_by_category', 
    'aggregate_by_time'
]
