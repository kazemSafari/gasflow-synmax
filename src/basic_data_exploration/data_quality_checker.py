#!/usr/bin/env python3
"""
Data Quality Checker Tool

Comprehensive data quality assessment including:
- Missing data analysis and patterns
- Duplicate detection and analysis  
- Data completeness scoring
- Integrity validation across key columns

Focuses on actionable insights for data quality improvement.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import polars as pl
import pandas as pd
from dataclasses import dataclass


@dataclass
class QualityReport:
    """Structured data quality report for a column or dataset."""
    completeness_score: float
    missing_count: int
    missing_percentage: float
    duplicate_count: int
    quality_grade: str
    issues: List[str]
    recommendations: List[str]


def check_data_quality(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Comprehensive data quality assessment of the entire dataset.
    
    Args:
        df: Polars DataFrame with canonical dataset
        
    Returns:
        Dict containing complete data quality analysis including:
        - Overall quality score and grade
        - Column-by-column quality assessment
        - Missing data patterns
        - Duplicate analysis
        - Quality improvement recommendations
        
    Example:
        >>> df = pl.read_parquet("data_transformed/canonical_dataset.parquet")
        >>> quality = check_data_quality(df)
        >>> print(f"Overall Quality Score: {quality['overall_score']:.1f}/100")
    """
    
    # Overall dataset statistics
    total_cells = df.height * df.width
    missing_cells = df.null_count().sum_horizontal().item() if df.height > 0 else 0
    overall_completeness = ((total_cells - missing_cells) / total_cells * 100) if total_cells > 0 else 0
    
    # Per-column quality analysis
    column_quality = {}
    quality_issues = []
    recommendations = []
    
    for col in df.columns:
        col_quality = _assess_column_quality(df, col)
        column_quality[col] = col_quality
        
        if col_quality.missing_percentage > 50:
            quality_issues.append(f"{col}: High missing data ({col_quality.missing_percentage:.1f}%)")
        if col_quality.missing_percentage > 20:
            recommendations.append(f"Consider imputation strategy for {col}")
    
    # Duplicate analysis
    duplicate_info = find_duplicates(df)
    if duplicate_info['duplicate_count'] > 0:
        quality_issues.append(f"Dataset contains {duplicate_info['duplicate_count']} duplicate rows")
        recommendations.append("Consider deduplication process for better data quality")
    
    # Overall quality grade
    overall_grade = _calculate_quality_grade(overall_completeness, duplicate_info['duplicate_percentage'])
    
    return {
        'overall_score': round(overall_completeness, 2),
        'overall_grade': overall_grade,
        'total_cells': total_cells,
        'missing_cells': missing_cells,
        'column_quality': column_quality,
        'duplicate_info': duplicate_info,
        'quality_issues': quality_issues,
        'recommendations': recommendations
    }


def analyze_missing_data(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Detailed missing data analysis with patterns and insights.
    
    Args:
        df: Polars DataFrame
        
    Returns:
        Dict with missing data analysis including:
        - Per-column missing statistics
        - Missing data patterns
        - Correlation between missing columns
        - Actionable insights
        
    Example:
        >>> missing_analysis = analyze_missing_data(df)
        >>> print(f"Columns with missing data: {len(missing_analysis['columns_with_missing'])}")
    """
    
    # Per-column missing analysis
    null_counts = df.null_count()
    columns_with_missing = []
    complete_columns = []
    
    missing_stats = {}
    for col in df.columns:
        null_count = null_counts.select(col).item()
        null_pct = (null_count / df.height) * 100 if df.height > 0 else 0
        
        missing_stats[col] = {
            'missing_count': null_count,
            'missing_percentage': round(null_pct, 2),
            'complete_count': df.height - null_count
        }
        
        if null_count > 0:
            columns_with_missing.append(col)
        else:
            complete_columns.append(col)
    
    # Missing data severity classification
    severe_missing = [col for col, stats in missing_stats.items() if stats['missing_percentage'] > 50]
    moderate_missing = [col for col, stats in missing_stats.items() if 20 <= stats['missing_percentage'] <= 50]
    light_missing = [col for col, stats in missing_stats.items() if 0 < stats['missing_percentage'] < 20]
    
    # Pattern analysis
    patterns = _analyze_missing_patterns(df, columns_with_missing)
    
    return {
        'summary': {
            'complete_columns': len(complete_columns),
            'columns_with_missing': len(columns_with_missing),
            'severe_missing_columns': len(severe_missing),
            'moderate_missing_columns': len(moderate_missing),
            'light_missing_columns': len(light_missing)
        },
        'missing_stats': missing_stats,
        'severity_classification': {
            'severe_missing': severe_missing,
            'moderate_missing': moderate_missing,
            'light_missing': light_missing,
            'complete_columns': complete_columns
        },
        'patterns': patterns
    }


def find_duplicates(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Comprehensive duplicate analysis with detection and insights.
    
    Args:
        df: Polars DataFrame
        
    Returns:
        Dict with duplicate analysis including counts, percentages, and samples
        
    Example:
        >>> dup_info = find_duplicates(df)
        >>> if dup_info['has_duplicates']:
        ...     print(f"Found {dup_info['duplicate_count']} duplicate rows")
    """
    
    try:
        # Use polars-native duplicate detection
        is_duplicated = df.is_duplicated()
        duplicate_count = is_duplicated.sum()
        
        has_duplicates = duplicate_count > 0
        duplicate_percentage = (duplicate_count / df.height) * 100 if df.height > 0 else 0
        unique_rows = df.height - duplicate_count
        
        # Get sample duplicates if they exist
        duplicate_samples = []
        if has_duplicates and df.height > 0:
            try:
                # Get first few duplicate rows for inspection
                duplicate_mask = df.with_row_count().filter(pl.col("row_nr").is_in(
                    df.with_row_count().filter(is_duplicated).select("row_nr").head(3).to_series()
                ))
                
                for row in duplicate_mask.head(3).iter_rows(named=True):
                    # Create a sample showing key identifying columns
                    sample = {}
                    key_cols = ['pipeline_name', 'eff_gas_day', 'loc_name', 'scheduled_quantity']
                    for col in key_cols:
                        if col in row:
                            sample[col] = row[col]
                    duplicate_samples.append(sample)
                    
            except Exception:
                duplicate_samples = ["Unable to extract duplicate samples"]
        
        return {
            'has_duplicates': has_duplicates,
            'duplicate_count': int(duplicate_count),
            'duplicate_percentage': round(duplicate_percentage, 2),
            'unique_rows': int(unique_rows),
            'uniqueness_percentage': round(100 - duplicate_percentage, 2),
            'duplicate_samples': duplicate_samples
        }
        
    except Exception as e:
        return {
            'has_duplicates': False,
            'duplicate_count': 0,
            'duplicate_percentage': 0.0,
            'unique_rows': df.height,
            'uniqueness_percentage': 100.0,
            'error': f"Duplicate detection failed: {str(e)}",
            'duplicate_samples': []
        }


def _assess_column_quality(df: pl.DataFrame, column: str) -> QualityReport:
    """Assess quality of a specific column."""
    null_count = df.select(pl.col(column).is_null().sum()).item()
    missing_pct = (null_count / df.height) * 100 if df.height > 0 else 0
    completeness = 100 - missing_pct
    
    # Quality grade based on completeness
    if completeness >= 95:
        grade = "A"
    elif completeness >= 85:
        grade = "B" 
    elif completeness >= 70:
        grade = "C"
    elif completeness >= 50:
        grade = "D"
    else:
        grade = "F"
    
    # Identify issues
    issues = []
    recommendations = []
    
    if missing_pct > 50:
        issues.append("High missing data rate")
        recommendations.append("Consider data collection improvements or imputation")
    elif missing_pct > 20:
        issues.append("Moderate missing data")
        recommendations.append("Evaluate imputation strategies")
    
    if missing_pct == 0:
        recommendations.append("Excellent data quality - maintain current processes")
    
    return QualityReport(
        completeness_score=completeness,
        missing_count=null_count,
        missing_percentage=missing_pct,
        duplicate_count=0,  # Column-level duplicates not computed here
        quality_grade=grade,
        issues=issues,
        recommendations=recommendations
    )


def _calculate_quality_grade(completeness: float, duplicate_pct: float) -> str:
    """Calculate overall dataset quality grade."""
    # Penalty for duplicates
    adjusted_score = completeness - (duplicate_pct * 2)  # 2x penalty for duplicates
    
    if adjusted_score >= 95:
        return "A"
    elif adjusted_score >= 85:
        return "B"
    elif adjusted_score >= 70:
        return "C"
    elif adjusted_score >= 50:
        return "D"
    else:
        return "F"


def _analyze_missing_patterns(df: pl.DataFrame, missing_columns: List[str]) -> Dict[str, Any]:
    """Analyze patterns in missing data across columns."""
    if not missing_columns or df.height == 0:
        return {'pattern_analysis': 'No missing data to analyze'}
    
    try:
        # Check if missing data is correlated between columns
        patterns = {}
        
        # Simple pattern: are there rows where multiple columns are missing together?
        if len(missing_columns) > 1:
            # Count rows with multiple missing values
            missing_expr = [pl.col(col).is_null() for col in missing_columns[:5]]  # Limit to avoid memory issues
            multi_missing = df.select(
                pl.sum_horizontal(missing_expr).alias('missing_count')
            ).filter(pl.col('missing_count') > 1)
            
            patterns['multi_column_missing_rows'] = multi_missing.height
            patterns['multi_column_missing_percentage'] = (multi_missing.height / df.height) * 100 if df.height > 0 else 0
        
        return patterns
        
    except Exception as e:
        return {'pattern_analysis': f'Pattern analysis failed: {str(e)}'}


# Console display utilities
def print_quality_summary(df: pl.DataFrame) -> None:
    """Print formatted data quality summary to console."""
    quality = check_data_quality(df)
    
    print("\n" + "="*60)
    print("🔍 DATA QUALITY ASSESSMENT")
    print("="*60)
    
    print(f"📊 Overall Quality Score: {quality['overall_score']:.1f}/100 (Grade: {quality['overall_grade']})")
    print(f"📈 Data Completeness: {quality['overall_score']:.1f}%")
    print(f"🔢 Total Data Points: {quality['total_cells']:,}")
    print(f"❌ Missing Data Points: {quality['missing_cells']:,}")
    
    # Duplicate info
    dup = quality['duplicate_info']
    if dup['has_duplicates']:
        print(f"🔄 Duplicates: {dup['duplicate_count']:,} rows ({dup['duplicate_percentage']:.1f}%)")
    else:
        print("✅ No duplicate rows detected")
    
    # Issues and recommendations
    if quality['quality_issues']:
        print(f"\n⚠️  Quality Issues:")
        for issue in quality['quality_issues']:
            print(f"   • {issue}")
    
    if quality['recommendations']:
        print(f"\n💡 Recommendations:")
        for rec in quality['recommendations']:
            print(f"   • {rec}")
    
    print("="*60)


def save_quality_report_to_csv(df: pl.DataFrame, output_path: Path) -> None:
    """Save comprehensive data quality report to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    quality = check_data_quality(df)
    
    # Create detailed column quality report
    rows = []
    for col, col_quality in quality['column_quality'].items():
        rows.append({
            'column_name': col,
            'quality_grade': col_quality.quality_grade,
            'completeness_score': round(col_quality.completeness_score, 2),
            'missing_count': col_quality.missing_count,
            'missing_percentage': round(col_quality.missing_percentage, 2),
            'issues': '; '.join(col_quality.issues) if col_quality.issues else 'None',
            'recommendations': '; '.join(col_quality.recommendations) if col_quality.recommendations else 'None'
        })
    
    quality_df = pd.DataFrame(rows)
    quality_df.to_csv(output_path, index=False)
    print(f"✅ Quality report saved to: {output_path}")
