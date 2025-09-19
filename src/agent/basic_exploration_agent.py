#!/usr/bin/env python3
"""
Basic Data Exploration Agent

Agent that specializes in basic data profiling, schema analysis, and statistical exploration.
Handles fundamental data exploration questions without complex analytics or visualizations.

Supports both stub (keyword-based) and LLM-powered query processing.
Integrates with basic_data_exploration tools for comprehensive data understanding.
"""

import os
import sys
from typing import Dict, Any, Optional
from pathlib import Path

# Add paths for imports
repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root / "src"))

from .base_agent import BaseAgent
from .query_processor import StubQueryProcessor, LLMQueryProcessor

# Import our basic exploration tools
from basic_data_exploration import (
    analyze_schema, get_column_info, get_data_types,
    check_data_quality, analyze_missing_data, find_duplicates,
    compute_basic_stats, get_numeric_summary, get_value_ranges,
    count_unique_entities, analyze_entity_consolidation, get_top_values,
    aggregate_by_dimension, compute_totals, summarize_by_groups,
    aggregate_by_state, aggregate_by_category, aggregate_by_time
)


class BasicDataExplorationAgent(BaseAgent):
    """
    Agent specialized for basic data exploration and profiling.
    
    Provides:
    - Schema analysis and column profiling
    - Data quality assessment and missing data analysis
    - Basic statistical summaries and value ranges
    - Entity counting and consolidation analysis
    - Simple dimensional aggregations
    - Natural language interface with configurable processing (stub or LLM)
    """
    
    def __init__(self, use_llm: bool = False, data_path: str = "data/pipeline_data.parquet"):
        """
        Initialize basic exploration agent with configurable query processing.
        
        Args:
            use_llm: If True, use LLM for query processing; if False, use keyword matching
            data_path: Path to the canonical dataset file
        """
        # Create appropriate query processor
        if use_llm:
            try:
                query_processor = LLMQueryProcessor()
                print("🤖 Using LLM-powered query processing")
            except Exception as e:
                print(f"❌ Failed to initialize LLM processor: {e}")
                print("💥 Terminating - LLM mode explicitly requested but failed")
                raise
        else:
            query_processor = StubQueryProcessor()
            print("🎯 Using keyword-based query processing")
        
        # Initialize base agent with selected processor
        super().__init__(query_processor, data_path)
        self.use_llm = use_llm
        self.register_exploration_tools()
    
    # ---- Tool Registration ----
    def register_exploration_tools(self) -> None:
        """Register all basic data exploration tools."""
        
        # Schema Analysis Tools
        self.register_tool(
            name="analyze_schema",
            tool_func=self.run_schema_analysis,
            description="Analyze dataset schema including columns, data types, and entity resolution mapping"
        )
        
        self.register_tool(
            name="get_column_info",
            tool_func=self.run_column_info,
            description="Get detailed information about a specific column including samples and statistics"
        )
        
        self.register_tool(
            name="show_data_types",
            tool_func=self.run_data_types_analysis,
            description="Display data types and categorization for all columns"
        )
        
        # Data Quality Tools
        self.register_tool(
            name="check_data_quality",
            tool_func=self.run_data_quality_check,
            description="Comprehensive data quality assessment including completeness and duplicates"
        )
        
        self.register_tool(
            name="analyze_missing_data",
            tool_func=self.run_missing_data_analysis,
            description="Detailed missing data analysis with patterns and severity classification"
        )
        
        self.register_tool(
            name="find_duplicates",
            tool_func=self.run_duplicate_detection,
            description="Detect and analyze duplicate records in the dataset"
        )
        
        # Statistical Tools
        self.register_tool(
            name="compute_basic_stats",
            tool_func=self.run_basic_statistics,
            description="Compute basic statistical summaries for all numeric columns"
        )
        
        self.register_tool(
            name="get_value_ranges",
            tool_func=self.run_value_ranges_analysis,
            description="Get min/max value ranges for all numeric columns"
        )
        
        # Entity Analysis Tools
        self.register_tool(
            name="count_entities",
            tool_func=self.run_entity_counting,
            description="Count unique entities across key columns like pipelines, locations, companies"
        )
        
        self.register_tool(
            name="analyze_consolidation",
            tool_func=self.run_consolidation_analysis,
            description="Analyze entity consolidation (Note: requires canonical dataset - use canonical_dataset.parquet for full analysis)"
        )
        
        self.register_tool(
            name="get_top_values",
            tool_func=self.run_top_values_analysis,
            description="Get top values by frequency for any column"
        )
        
        # Aggregation Tools
        self.register_tool(
            name="aggregate_by_dimension",
            tool_func=self.run_dimensional_aggregation,
            description="Aggregate data by any dimension (state, category, etc.) with multiple metrics"
        )
        
        self.register_tool(
            name="compute_totals",
            tool_func=self.run_totals_computation,
            description="Compute total values for key metric columns"
        )
        
        self.register_tool(
            name="summarize_by_groups",
            tool_func=self.run_group_summarization,
            description="Summarize data by multiple grouping columns"
        )
    
    # ---- Schema Analysis Tasks ----
    def run_schema_analysis(self, **kwargs) -> Dict[str, Any]:
        """Run comprehensive schema analysis."""
        try:
            print("📋 Analyzing dataset schema...")
            
            schema_results = analyze_schema(self._df)
            
            # Print summary to console
            print(f"\n✅ Schema Analysis Complete:")
            print(f"   📊 Dataset: {schema_results['basic_info']['row_count']:,} rows × {schema_results['basic_info']['column_count']} columns")
            print(f"   🏷️  Canonical columns: {schema_results['column_categories']['canonical_count']}")
            print(f"   🔗 Entity resolution coverage: {schema_results['entity_resolution']['coverage']:.0f}%")
            
            # Save to CSV if requested
            save_csv = kwargs.get('save_csv', True)
            if save_csv:
                from basic_data_exploration.schema_analyzer import save_schema_to_csv
                output_path = Path("results/basic_data_exploration/schema_analysis.csv")
                save_schema_to_csv(self._df, output_path)
            
            return {
                "analysis_type": "schema_analysis",
                "results": schema_results,
                "summary": f"Analyzed {schema_results['basic_info']['column_count']} columns with {schema_results['entity_resolution']['coverage']:.0f}% ER coverage"
            }
            
        except Exception as e:
            return {"error": f"Schema analysis failed: {str(e)}", "analysis_type": "schema_analysis"}
    
    def run_column_info(self, **kwargs) -> Dict[str, Any]:
        """Get detailed information about a specific column."""
        try:
            column_name = kwargs.get('column_name', kwargs.get('column'))
            if not column_name:
                return {"error": "Column name required. Use column_name parameter.", "analysis_type": "column_info"}
            
            print(f"🔍 Analyzing column: {column_name}")
            
            column_info = get_column_info(self._df, column_name)
            
            print(f"\n✅ Column Analysis Complete:")
            print(f"   📝 {column_info.name} ({column_info.dtype})")
            print(f"   📊 {column_info.unique_count:,} unique values ({column_info.unique_percentage:.1f}% unique)")
            print(f"   ✅ {column_info.null_percentage:.1f}% missing data")
            print(f"   📋 Sample values: {', '.join(column_info.sample_values[:3])}")
            
            return {
                "analysis_type": "column_info",
                "column_name": column_name,
                "results": {
                    "name": column_info.name,
                    "dtype": column_info.dtype,
                    "is_canonical": column_info.is_canonical,
                    "unique_count": column_info.unique_count,
                    "unique_percentage": column_info.unique_percentage,
                    "null_count": column_info.null_count,
                    "null_percentage": column_info.null_percentage,
                    "sample_values": column_info.sample_values
                },
                "summary": f"{column_name}: {column_info.unique_count:,} unique, {column_info.null_percentage:.1f}% missing"
            }
            
        except Exception as e:
            return {"error": f"Column analysis failed: {str(e)}", "analysis_type": "column_info"}
    
    def run_data_types_analysis(self, **kwargs) -> Dict[str, Any]:
        """Display data types for all columns."""
        try:
            print("📝 Analyzing data types...")
            
            types_df = get_data_types(self._df)
            
            print(f"\n✅ Data Types Analysis:")
            print(types_df.to_string(index=False))
            
            # Save to CSV if requested
            save_csv = kwargs.get('save_csv', True)
            if save_csv:
                output_path = Path("results/basic_data_exploration/data_types.csv")
                output_path.parent.mkdir(parents=True, exist_ok=True)
                types_df.to_csv(output_path, index=False)
                print(f"📊 Data types saved to: {output_path}")
            
            return {
                "analysis_type": "data_types",
                "results": types_df.to_dict('records'),
                "summary": f"Analyzed {len(types_df)} columns with data type categorization"
            }
            
        except Exception as e:
            return {"error": f"Data types analysis failed: {str(e)}", "analysis_type": "data_types"}
    
    # ---- Data Quality Tasks ----
    def run_data_quality_check(self, **kwargs) -> Dict[str, Any]:
        """Run comprehensive data quality assessment."""
        try:
            print("🔍 Checking data quality...")
            
            quality_results = check_data_quality(self._df)
            
            print(f"\n✅ Data Quality Assessment Complete:")
            print(f"   📊 Overall Quality Score: {quality_results['overall_score']:.1f}/100 (Grade: {quality_results['overall_grade']})")
            print(f"   ❌ Missing Data Points: {quality_results['missing_cells']:,}")
            
            if quality_results['duplicate_info']['has_duplicates']:
                print(f"   🔄 Duplicate Rows: {quality_results['duplicate_info']['duplicate_count']:,}")
            else:
                print(f"   ✅ No duplicate rows detected")
            
            # Save to CSV if requested
            save_csv = kwargs.get('save_csv', True)
            if save_csv:
                from basic_data_exploration.data_quality_checker import save_quality_report_to_csv
                output_path = Path("results/basic_data_exploration/data_quality_report.csv")
                save_quality_report_to_csv(self._df, output_path)
            
            return {
                "analysis_type": "data_quality",
                "results": quality_results,
                "summary": f"Quality Score: {quality_results['overall_score']:.1f}/100 (Grade: {quality_results['overall_grade']})"
            }
            
        except Exception as e:
            return {"error": f"Data quality check failed: {str(e)}", "analysis_type": "data_quality"}
    
    def run_missing_data_analysis(self, **kwargs) -> Dict[str, Any]:
        """Analyze missing data patterns."""
        try:
            print("📊 Analyzing missing data patterns...")
            
            missing_results = analyze_missing_data(self._df)
            
            summary = missing_results['summary']
            print(f"\n✅ Missing Data Analysis Complete:")
            print(f"   📈 Complete columns: {summary['complete_columns']}")
            print(f"   ⚠️  Columns with missing data: {summary['columns_with_missing']}")
            print(f"   🔴 Severe missing (>50%): {summary['severe_missing_columns']}")
            print(f"📁 See also: KEEP/MISC/missing_data_heatmap.png for visual analysis")
            
            return {
                "analysis_type": "missing_data",
                "results": missing_results,
                "summary": f"{summary['complete_columns']} complete columns, {summary['severe_missing_columns']} with severe missing data",
                "reference": "Visual analysis available in KEEP/MISC/missing_data_heatmap.png"
            }
            
        except Exception as e:
            return {"error": f"Missing data analysis failed: {str(e)}", "analysis_type": "missing_data"}
    
    def run_duplicate_detection(self, **kwargs) -> Dict[str, Any]:
        """Detect and analyze duplicates."""
        try:
            print("🔄 Detecting duplicate records...")
            
            duplicate_results = find_duplicates(self._df)
            
            if duplicate_results['has_duplicates']:
                print(f"\n⚠️  Duplicates Found:")
                print(f"   🔄 Duplicate rows: {duplicate_results['duplicate_count']:,} ({duplicate_results['duplicate_percentage']:.2f}%)")
                print(f"   ✅ Unique rows: {duplicate_results['unique_rows']:,}")
            else:
                print(f"\n✅ No duplicate rows detected")
                print(f"   📊 All {duplicate_results['unique_rows']:,} rows are unique")
            
            return {
                "analysis_type": "duplicate_detection",
                "results": duplicate_results,
                "summary": f"{'Found' if duplicate_results['has_duplicates'] else 'No'} duplicates: {duplicate_results['duplicate_count']:,} rows"
            }
            
        except Exception as e:
            return {"error": f"Duplicate detection failed: {str(e)}", "analysis_type": "duplicate_detection"}
    
    # ---- Statistical Tasks ----
    def run_basic_statistics(self, **kwargs) -> Dict[str, Any]:
        """Compute basic statistical summaries."""
        try:
            print("📊 Computing basic statistics...")
            
            stats_results = compute_basic_stats(self._df)
            
            overview = stats_results['dataset_overview']
            print(f"\n✅ Basic Statistics Complete:")
            print(f"   🔢 Numeric columns: {overview['numeric_columns']}")
            print(f"   📅 Date columns: {overview['date_columns']}")
            print(f"   📝 Text columns: {overview['text_columns']}")
            print(f"📁 See also: KEEP/MISC/daily_volume.png and daily_record_counts.png")
            
            # Save to CSV if requested  
            save_csv = kwargs.get('save_csv', True)
            if save_csv:
                from basic_data_exploration.basic_statistics import save_statistics_to_csv
                output_path = Path("results/basic_data_exploration/basic_statistics.csv")
                save_statistics_to_csv(self._df, output_path)
            
            return {
                "analysis_type": "basic_statistics",
                "results": stats_results,
                "summary": f"Computed statistics for {overview['numeric_columns']} numeric and {overview['date_columns']} date columns",
                "reference": "Daily patterns available in KEEP/MISC/daily_volume.png and daily_record_counts.png"
            }
            
        except Exception as e:
            return {"error": f"Statistics computation failed: {str(e)}", "analysis_type": "basic_statistics"}
    
    def run_value_ranges_analysis(self, **kwargs) -> Dict[str, Any]:
        """Get value ranges for numeric columns."""
        try:
            print("📈 Analyzing value ranges...")
            
            ranges_df = get_value_ranges(self._df)
            
            print(f"\n✅ Value Ranges Analysis:")
            print(ranges_df.to_string(index=False))
            
            return {
                "analysis_type": "value_ranges",
                "results": ranges_df.to_dict('records'),
                "summary": f"Analyzed value ranges for {len(ranges_df)} numeric columns"
            }
            
        except Exception as e:
            return {"error": f"Value ranges analysis failed: {str(e)}", "analysis_type": "value_ranges"}
    
    # ---- Entity Analysis Tasks ----
    def run_entity_counting(self, **kwargs) -> Dict[str, Any]:
        """Count unique entities across key columns."""
        try:
            print("🏷️  Counting unique entities...")
            
            entity_results = count_unique_entities(self._df)
            
            print(f"\n✅ Entity Counting Complete:")
            for col, count in entity_results['entity_counts'].items():
                print(f"   {col}: {count:,} unique entities")
            print(f"📁 See also: KEEP/MISC/unique_value_counts.png for visual analysis")
            
            # Save to CSV if requested
            save_csv = kwargs.get('save_csv', True)
            if save_csv:
                from basic_data_exploration.entity_counter import save_entity_analysis_to_csv
                output_path = Path("results/basic_data_exploration/entity_analysis.csv")
                save_entity_analysis_to_csv(self._df, output_path)
            
            return {
                "analysis_type": "entity_counting",
                "results": entity_results,
                "summary": f"Counted entities across {len(entity_results['entity_counts'])} key columns",
                "reference": "Visual analysis available in KEEP/MISC/unique_value_counts.png"
            }
            
        except Exception as e:
            return {"error": f"Entity counting failed: {str(e)}", "analysis_type": "entity_counting"}
    
    def run_consolidation_analysis(self, **kwargs) -> Dict[str, Any]:
        """Analyze entity consolidation from original to canonical."""
        try:
            print("🔗 Analyzing entity consolidation...")
            
            # Check if canonical columns exist (only in processed data)
            canonical_cols = [col for col in self._df.columns if col.startswith('er_') or col.endswith('_canonical')]
            
            if not canonical_cols:
                print("\n⚠️  No canonical columns found in raw data")
                print("📁 For entity consolidation analysis, see: KEEP/MISC/er_reduction_grouped_bars.png")
                print("📊 Use data_transformed/canonical_dataset.parquet for full consolidation analysis")
                
                return {
                    "analysis_type": "consolidation_analysis",
                    "results": {"note": "Raw data contains no canonical columns"},
                    "summary": "Entity consolidation analysis requires canonical dataset",
                    "reference": "See KEEP/MISC/er_reduction_grouped_bars.png for consolidation visualization"
                }
            
            consolidation_results = analyze_entity_consolidation(self._df)
            
            overall = consolidation_results['overall_summary']
            print(f"\n✅ Consolidation Analysis Complete:")
            print(f"   📊 Overall reduction: {overall['overall_reduction_percentage']:.1f}%")
            print(f"   🔢 Original entities: {overall['total_original_entities']:,}")
            print(f"   ✨ Canonical entities: {overall['total_canonical_entities']:,}")
            print(f"📁 See also: KEEP/MISC/er_reduction_grouped_bars.png")
            
            return {
                "analysis_type": "consolidation_analysis", 
                "results": consolidation_results,
                "summary": f"{overall['overall_reduction_percentage']:.1f}% entity consolidation achieved"
            }
            
        except Exception as e:
            return {"error": f"Consolidation analysis failed: {str(e)}", "analysis_type": "consolidation_analysis"}
    
    def run_top_values_analysis(self, **kwargs) -> Dict[str, Any]:
        """Get top values for a specific column."""
        try:
            column_name = kwargs.get('column_name', kwargs.get('column'))
            limit = kwargs.get('limit', 10)
            
            if not column_name:
                return {"error": "Column name required. Use column_name parameter.", "analysis_type": "top_values"}
            
            print(f"🔝 Getting top values for: {column_name}")
            
            top_values = get_top_values(self._df, column_name, limit)
            
            print(f"\n✅ Top {limit} values for {column_name}:")
            for i, item in enumerate(top_values, 1):
                print(f"   {i}. {item['value']}: {item['count']:,} ({item['percentage']:.1f}%)")
            
            return {
                "analysis_type": "top_values",
                "column_name": column_name,
                "results": top_values,
                "summary": f"Top {len(top_values)} values for {column_name}"
            }
            
        except Exception as e:
            return {"error": f"Top values analysis failed: {str(e)}", "analysis_type": "top_values"}
    
    # ---- Aggregation Tasks ----
    def run_dimensional_aggregation(self, **kwargs) -> Dict[str, Any]:
        """Aggregate data by specified dimension."""
        try:
            dimension = kwargs.get('dimension', kwargs.get('group_by'))
            
            if not dimension:
                # Default to state aggregation
                dimension = 'state_abb' if 'state_abb' in self._df.columns else 'state'
            
            print(f"📊 Aggregating data by: {dimension}")
            
            agg_result = aggregate_by_dimension(self._df, dimension)
            
            print(f"\n✅ Aggregation Complete:")
            print(f"   📈 {agg_result.total_records:,} records grouped into {agg_result.unique_groups} {dimension} groups")
            print(f"   📊 Average per group: {agg_result.summary_stats['average_records_per_group']:.1f} records")
            
            # Add geographic reference for state aggregations
            if 'state' in dimension.lower():
                print(f"📁 See also: KEEP/MISC/gas_flow_interactive_map.html for geographic analysis")
            
            # Save to CSV if requested
            save_csv = kwargs.get('save_csv', True)
            if save_csv:
                output_path = Path(f"results/basic_data_exploration/aggregation_by_{dimension}.csv")
                output_path.parent.mkdir(parents=True, exist_ok=True)
                agg_result.aggregated_data.to_csv(output_path, index=False)
                print(f"📁 Results saved to: {output_path}")
            
            return {
                "analysis_type": "dimensional_aggregation",
                "dimension": dimension,
                "results": {
                    "summary_stats": agg_result.summary_stats,
                    "aggregated_data": agg_result.aggregated_data.head(10).to_dict('records')  # Top 10 for response
                },
                "summary": f"Aggregated by {dimension}: {agg_result.unique_groups} groups from {agg_result.total_records:,} records",
                "reference": "KEEP/MISC/gas_flow_interactive_map.html" if 'state' in dimension.lower() else None
            }
            
        except Exception as e:
            return {"error": f"Dimensional aggregation failed: {str(e)}", "analysis_type": "dimensional_aggregation"}
    
    def run_totals_computation(self, **kwargs) -> Dict[str, Any]:
        """Compute totals for metric columns."""
        try:
            print("🧮 Computing totals for metric columns...")
            
            totals_results = compute_totals(self._df)
            
            print(f"\n✅ Totals Computation Complete:")
            for col, total in totals_results['totals'].items():
                print(f"   {col}: {total:,.0f}")
            
            return {
                "analysis_type": "totals_computation",
                "results": totals_results,
                "summary": f"Computed totals for {len(totals_results['totals'])} metric columns"
            }
            
        except Exception as e:
            return {"error": f"Totals computation failed: {str(e)}", "analysis_type": "totals_computation"}
    
    def run_group_summarization(self, **kwargs) -> Dict[str, Any]:
        """Summarize data by multiple grouping columns."""
        try:
            group_columns = kwargs.get('group_columns', ['state_abb', 'category_short'])
            
            # Validate group columns exist
            valid_groups = [col for col in group_columns if col in self._df.columns]
            if not valid_groups:
                valid_groups = ['state_abb'] if 'state_abb' in self._df.columns else ['state']
            
            print(f"📊 Summarizing by groups: {valid_groups}")
            
            summary_df = summarize_by_groups(self._df, valid_groups)
            
            print(f"\n✅ Group Summarization Complete:")
            print(f"   📈 {len(summary_df)} unique group combinations")
            print(summary_df.head().to_string(index=False))
            
            return {
                "analysis_type": "group_summarization", 
                "group_columns": valid_groups,
                "results": summary_df.head(20).to_dict('records'),  # Top 20 for response
                "summary": f"Summarized by {valid_groups}: {len(summary_df)} group combinations"
            }
            
        except Exception as e:
            return {"error": f"Group summarization failed: {str(e)}", "analysis_type": "group_summarization"}


# ---- Direct execution support ----
def main():
    """
    Main entry point for direct script execution.
    Demonstrates agent capabilities in both stub and LLM modes.
    """
    print("🔍 Basic Data Exploration Agent Demo")
    print("=" * 50)
    
    # Check if LLM mode is requested via environment variable
    use_llm = os.getenv("USE_LLM", "false").lower() == "true"
    
    try:
        # Initialize agent
        agent = BasicDataExplorationAgent(use_llm=use_llm)
        success = agent.initialize()
        
        if not success:
            print("❌ Agent initialization failed")
            return
        
        # Demo queries
        demo_queries = [
            "What columns are in the dataset?",
            "Check data quality of the dataset", 
            "Count unique entities in key columns",
            "Show me basic statistics",
            "Aggregate data by state"
        ]
        
        print(f"\n🎯 Running demo queries in {'LLM' if use_llm else 'stub'} mode:")
        
        for i, query in enumerate(demo_queries, 1):
            print(f"\n--- Query {i}: {query} ---")
            
            try:
                result = agent.query(query)
                print(result.get("response", "No response"))
                
                if "tool_result" in result:
                    tool_result = result["tool_result"]
                    if "summary" in tool_result:
                        print(f"Summary: {tool_result['summary']}")
                        
            except Exception as e:
                print(f"❌ Query failed: {e}")
        
        print(f"\n✅ Demo completed successfully!")
        print(f"🔧 Available tools: {', '.join(agent.list_tools())}")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")


if __name__ == "__main__":
    main()
