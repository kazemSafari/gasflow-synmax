#!/usr/bin/env python3
"""
Preliminary Raw Data Analysis
First step in comprehensive  pipeline - explores raw pipeline data

This is the foundational analysis that examines the raw records before any
processing or analysis phases. Provides essential data understanding and
quality insights.
"""

from pathlib import Path
import warnings
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import median_abs_deviation
from src.shared.paths import get_repo_root, results_dir, get_raw_data_file

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


class Preliminary:
    """Comprehensive preliminary analysis of raw pipeline data"""

    def __init__(self, data_file: str, output_dir: str):
        self.data_file = Path(data_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Analysis parameters
        self.MAX_CATS_SHOW = 30  # Top-N categories to display
        self.SAMPLE_ROWS = None  # Set to limit for faster processing

        # Configure plotting
        sns.set_theme(style="whitegrid", context="notebook")
        plt.style.use('seaborn-v0_8-whitegrid')

        # Analysis metadata
        self.metadata = {
            'analysis_name': 'Phase 0: Preliminary Raw Data Analysis',
            'execution_time': datetime.now().isoformat(),
            'data_file': str(self.data_file),
            'output_directory': str(self.output_dir)
        }

    def format_bytes(self, num_bytes: int) -> str:
        """Return human-readable string for number of bytes"""
        size = float(num_bytes)
        for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
            if size < 1024:
                return f"{size:.2f} {unit}"
            size /= 1024
        return f"{size:.2f} EB"

    def load_data(self):
        """Load and validate the raw dataset"""
        print("🧘‍♀️ Phase 0: Preliminary Raw Data Analysis")
        print("=" * 60)

        if not self.data_file.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_file}")

        # Load with optimal settings
        read_kwargs = {"engine": "pyarrow"} if "pyarrow" in str(pd.__version__) else {}

        print(f"📂 Loading data from: {self.data_file}")
        self.df = pd.read_parquet(self.data_file, **read_kwargs)

        # Sample if requested
        if self.SAMPLE_ROWS and len(self.df) > self.SAMPLE_ROWS:
            self.df = self.df.sample(n=self.SAMPLE_ROWS, random_state=17)
            print(f"🔄 Sampled to {self.SAMPLE_ROWS:,} rows for analysis")

        # Basic info
        memory_usage = self.df.memory_usage(deep=True).sum()
        print(f"📊 Dataset shape: {self.df.shape[0]:,} rows × {self.df.shape[1]:,} columns")
        print(f"💾 Memory usage: {self.format_bytes(memory_usage)}")
        print()

        # Store basic stats
        self.metadata.update({
            'total_rows': len(self.df),
            'total_columns': len(self.df.columns),
            'memory_usage_bytes': int(memory_usage),
            'sample_applied': self.SAMPLE_ROWS is not None
        })

    def infer_column_kind(self, series):
        """Infer semantic kind of a pandas Series"""
        name = series.name.lower() if series.name else ""
        dtype_str = str(series.dtype)

        # Datetime patterns
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"

        # Boolean patterns
        if pd.api.types.is_bool_dtype(series):
            return "boolean"

        # Numeric patterns
        if pd.api.types.is_numeric_dtype(series):
            # Check if it looks like an ID
            if any(x in name for x in ["id", "_id", "key", "index"]):
                return "identifier"
            return "numeric"

        # String/object patterns
        if dtype_str == 'object':
            # Check for datetime strings
            if any(x in name for x in ["date", "time", "_dt", "timestamp"]):
                return "datetime_string"

            # Check for boolean-like strings
            unique_vals = set(str(x).lower() for x in series.dropna().unique()[:10])
            if unique_vals.issubset({'true', 'false', '1', '0', 'yes', 'no'}):
                return "boolean_string"

            # Check for categorical (low cardinality)
            if series.nunique() / len(series) < 0.5:  # Less than 50% unique
                return "categorical"

            return "text"

        return "unknown"

    def get_sample_values(self, series, n=3):
        """Get sample values for a series"""
        try:
            if series.nunique() <= n:
                return list(series.dropna().unique())

            # For high-cardinality, show a mix of first and random
            samples = list(series.dropna().head(n//2))
            random_samples = list(series.dropna().sample(n - len(samples), random_state=42))
            return samples + random_samples
        except:
            return ["<sampling error>"]

    def analyze_data_overview(self):
        """Comprehensive overview of all columns"""
        print("📋 DATA OVERVIEW")
        print("-" * 40)

        overview_data = []

        for col in self.df.columns:
            series = self.df[col]

            # Basic stats
            total_count = len(series)
            non_null_count = series.count()
            null_count = total_count - non_null_count
            null_pct = (null_count / total_count * 100) if total_count > 0 else 0

            # Unique values
            unique_count = series.nunique()
            unique_pct = (unique_count / non_null_count * 100) if non_null_count > 0 else 0

            # Infer semantic meaning
            kind = self.infer_column_kind(series)

            # Sample values
            samples = self.get_sample_values(series, 3)

            overview_data.append({
                'Column': col,
                'Data_Type': str(series.dtype),
                'Semantic_Kind': kind,
                'Total_Count': total_count,
                'Non_Null_Count': non_null_count,
                'Null_Count': null_count,
                'Null_Percentage': round(null_pct, 2),
                'Unique_Count': unique_count,
                'Unique_Percentage': round(unique_pct, 2),
                'Sample_Values': str(samples)
            })

        # Create overview DataFrame
        self.overview_df = pd.DataFrame(overview_data)

        # Display key insights
        print(f"📊 Total columns: {len(self.df.columns)}")
        print(f"🔍 Column types breakdown:")
        type_counts = self.overview_df['Semantic_Kind'].value_counts()
        for kind, count in type_counts.items():
            print(f"   • {kind}: {count} columns")

        print(f"\n🚨 Data quality insights:")
        high_null_cols = self.overview_df[self.overview_df['Null_Percentage'] > 10]
        if len(high_null_cols) > 0:
            print(f"   • {len(high_null_cols)} columns with >10% missing data")

        low_cardinality_cols = self.overview_df[
            (self.overview_df['Unique_Percentage'] < 1) &
            (self.overview_df['Unique_Count'] > 1)
        ]
        if len(low_cardinality_cols) > 0:
            print(f"   • {len(low_cardinality_cols)} low-cardinality columns (<1% unique)")

        # Save overview
        overview_file = self.output_dir / "data_overview.csv"
        self.overview_df.to_csv(overview_file, index=False)
        print(f"💾 Saved overview to: {overview_file}")
        print()

        return self.overview_df

    def analyze_numeric_columns(self):
        """Detailed analysis of numeric columns"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) == 0:
            print("⚠️  No numeric columns found")
            return

        print("🔢 NUMERIC COLUMNS ANALYSIS")
        print("-" * 40)

        # Generate comprehensive statistics
        stats_df = self.df[numeric_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])

        # Add additional statistics
        additional_stats = []
        for col in numeric_cols:
            series = self.df[col].dropna()
            if len(series) > 0:
                mad_val = median_abs_deviation(series, scale='normal')
                skew_val = series.skew()
                kurt_val = series.kurtosis()

                additional_stats.append({
                    'Column': col,
                    'MAD': mad_val,
                    'Skewness': skew_val,
                    'Kurtosis': kurt_val,
                    'Zeros_Count': (series == 0).sum(),
                    'Zeros_Percentage': (series == 0).mean() * 100
                })

        additional_df = pd.DataFrame(additional_stats)

        # Display key insights
        print(f"📊 Found {len(numeric_cols)} numeric columns")
        for col in numeric_cols[:5]:  # Show first 5
            series = self.df[col].dropna()
            print(f"   • {col}: range [{series.min():.2f}, {series.max():.2f}], mean {series.mean():.2f}")

        if len(numeric_cols) > 5:
            print(f"   ... and {len(numeric_cols) - 5} more columns")

        # Save statistics
        stats_file = self.output_dir / "numeric_statistics.csv"
        stats_df.to_csv(stats_file)

        additional_file = self.output_dir / "numeric_additional_stats.csv"
        additional_df.to_csv(additional_file, index=False)

        print(f"💾 Saved numeric stats to: {stats_file}")
        print(f"💾 Saved additional stats to: {additional_file}")
        print()

    def analyze_categorical_columns(self):
        """Detailed analysis of categorical columns"""
        categorical_cols = self.overview_df[
            self.overview_df['Semantic_Kind'] == 'categorical'
        ]['Column'].tolist()

        if len(categorical_cols) == 0:
            print("⚠️  No categorical columns found")
            return

        print("📂 CATEGORICAL COLUMNS ANALYSIS")
        print("-" * 40)

        cat_analysis = []

        for col in categorical_cols:
            series = self.df[col].dropna()
            value_counts = series.value_counts()

            # Top categories
            top_categories = value_counts.head(self.MAX_CATS_SHOW)

            cat_analysis.append({
                'Column': col,
                'Unique_Values': len(value_counts),
                'Top_Category': value_counts.index[0] if len(value_counts) > 0 else None,
                'Top_Category_Count': value_counts.iloc[0] if len(value_counts) > 0 else 0,
                'Top_Category_Percentage': (value_counts.iloc[0] / len(series) * 100) if len(series) > 0 else 0,
                'Coverage_Top_10': value_counts.head(10).sum() / len(series) * 100 if len(series) > 0 else 0
            })

            # Save individual category analysis
            cat_file = self.output_dir / f"categorical_{col}_analysis.csv"
            top_categories.to_csv(cat_file)

        # Create categorical summary
        cat_summary = pd.DataFrame(cat_analysis)

        # Display insights
        print(f"📊 Found {len(categorical_cols)} categorical columns")
        for _, row in cat_summary.head(3).iterrows():
            print(f"   • {row['Column']}: {row['Unique_Values']} unique values, "
                  f"top category covers {row['Top_Category_Percentage']:.1f}%")

        # Save summary
        summary_file = self.output_dir / "categorical_summary.csv"
        cat_summary.to_csv(summary_file, index=False)
        print(f"💾 Saved categorical analysis to: {summary_file}")
        print()

    def create_visualizations(self):
        """Generate key visualizations for preliminary analysis"""
        print("📊 CREATING VISUALIZATIONS")
        print("-" * 40)

        # 1. Data completeness heatmap
        plt.figure(figsize=(12, 8))

        # Calculate missing data percentage
        missing_pct = (self.df.isnull().sum() / len(self.df) * 100).sort_values(ascending=False)

        if missing_pct.max() > 0:
            # Create missing data visualization
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

            # Missing data bar chart
            missing_pct.plot(kind='bar', ax=ax1, color='coral')
            ax1.set_title('Missing Data Percentage by Column', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Missing Data %')
            ax1.tick_params(axis='x', rotation=45)

            # Missing data heatmap (sample of rows)
            sample_size = min(1000, len(self.df))
            sample_df = self.df.sample(n=sample_size, random_state=42).reset_index(drop=True)
            sns.heatmap(sample_df.isnull(), cbar=True, ax=ax2, cmap='viridis')
            ax2.set_title(f'Missing Data Pattern (Sample of {sample_size:,} rows)', fontsize=14)
            ax2.set_yticks([])

            plt.tight_layout()
            plt.savefig(self.output_dir / 'data_completeness_analysis.png', dpi=300, bbox_inches='tight')
            print("📈 Saved data completeness analysis")

        else:
            print("✅ No missing data found - skipping missing data visualizations")

        # 2. Data types distribution
        plt.figure(figsize=(10, 6))
        type_counts = self.overview_df['Semantic_Kind'].value_counts()
        colors = plt.cm.Set3(np.linspace(0, 1, len(type_counts)))

        plt.pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%',
                colors=colors, startangle=90)
        plt.title('Distribution of Column Types', fontsize=14, fontweight='bold')
        plt.savefig(self.output_dir / 'column_types_distribution.png', dpi=300, bbox_inches='tight')
        print("📈 Saved column types distribution")

        # 3. Sample records preview
        sample_records = self.df.head(10)

        # Create a text summary for sample records
        sample_file = self.output_dir / "sample_records.csv"
        sample_records.to_csv(sample_file, index=True)
        print("📋 Saved sample records")

        plt.close('all')  # Clean up
        print()

    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        print("📝 GENERATING SUMMARY REPORT")
        print("-" * 40)

        # Compile key insights
        insights = {
            'dataset_summary': {
                'total_rows': len(self.df),
                'total_columns': len(self.df.columns),
                'memory_usage': self.format_bytes(self.df.memory_usage(deep=True).sum()),
                'data_file': str(self.data_file)
            },
            'data_quality': {
                'columns_with_missing_data': len(self.overview_df[self.overview_df['Null_Count'] > 0]),
                'max_missing_percentage': self.overview_df['Null_Percentage'].max(),
                'completely_null_columns': len(self.overview_df[self.overview_df['Null_Percentage'] == 100])
            },
            'column_analysis': {
                'semantic_types': self.overview_df['Semantic_Kind'].value_counts().to_dict(),
                'data_types': self.overview_df['Data_Type'].value_counts().to_dict()
            }
        }

        # Update metadata
        self.metadata['analysis_results'] = insights

        # Save metadata
        metadata_file = self.output_dir / "preliminary_analysis_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)

        # Create markdown report
        report_content = f"""# Phase 0: Preliminary Raw Data Analysis

**Analysis Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Data Source:** `{self.data_file}`

## 📊 Dataset Summary

- **Total Records:** {insights['dataset_summary']['total_rows']:,}
- **Total Columns:** {insights['dataset_summary']['total_columns']}
- **Memory Usage:** {insights['dataset_summary']['memory_usage']}
- **Data File Size:** {self.format_bytes(self.data_file.stat().st_size)}

## 🔍 Column Analysis

### Data Types Breakdown
"""

        for dtype, count in insights['column_analysis']['semantic_types'].items():
            report_content += f"- **{dtype}:** {count} columns\n"

        report_content += f"""
## 📈 Data Quality Assessment

- **Columns with Missing Data:** {insights['data_quality']['columns_with_missing_data']}/{len(self.df.columns)}
- **Maximum Missing %:** {insights['data_quality']['max_missing_percentage']:.1f}%
- **Completely Null Columns:** {insights['data_quality']['completely_null_columns']}

## 📁 Generated Files

- `data_overview.csv` - Complete column analysis
- `numeric_statistics.csv` - Numeric column statistics  
- `categorical_summary.csv` - Categorical analysis
- `data_completeness_analysis.png` - Missing data visualization
- `column_types_distribution.png` - Data types chart
- `sample_records.csv` - First 10 records sample

## 🎯 Key Insights for Next Phases

This preliminary analysis provides the foundation for subsequent  phases:

1. **Data Quality:** {len(self.df.columns) - insights['data_quality']['columns_with_missing_data']} columns have complete data
2. **Analysis Readiness:** Dataset is loaded and ready for phase-based analysis
3. **Scale:** {insights['dataset_summary']['total_rows']:,} records require efficient processing approaches

---
*This analysis serves as Phase 0 in the comprehensive  pipeline.*
"""

        report_file = self.output_dir / "preliminary_analysis_report.md"
        with open(report_file, 'w') as f:
            f.write(report_content)

        print(f"📋 Generated comprehensive report: {report_file}")
        print(f"📊 Analysis metadata saved: {metadata_file}")
        print()

    def run_complete_analysis(self):
        """Execute the complete preliminary analysis workflow"""
        try:
            # Core analysis workflow
            self.load_data()
            self.analyze_data_overview()
            self.analyze_numeric_columns()
            self.analyze_categorical_columns()
            self.create_visualizations()
            self.generate_summary_report()

            print("✅ PRELIMINARY ANALYSIS COMPLETE")
            print("=" * 60)
            print(f"📁 All outputs saved to: {self.output_dir}")
            print("🔄 Ready for Phase 1 analysis")
            print()

            return True

        except Exception as e:
            print(f"❌ Analysis failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main entry point for Phase 0 analysis"""

    # Configuration (RAW only)
    data_file = get_raw_data_file()
    output_dir = results_dir() / "dataset_overview" / "phase0_preliminary"

    # Run analysis
    analyzer = Preliminary(data_file, output_dir)
    success = analyzer.run_complete_analysis()

    if success:
        print("🎯 Phase 0 complete! Proceed to Phase 1 analysis.")
    else:
        print("❌ Phase 0 analysis encountered errors.")
        return 1

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())


