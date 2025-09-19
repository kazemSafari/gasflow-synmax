#!/usr/bin/env python3
"""
Anomaly Detection Agent

Agent that specializes in anomaly detection using pipeline rolling z-score analysis.
Integrates with pipeline_rolling_zscore.py for natural language anomaly detection queries.

Supports both stub (keyword-based) and LLM-powered query processing.
Follows modular design with proper class structure and main guard.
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


class AnomalyAgent(BaseAgent):
    """
    Agent specialized for anomaly detection in pipeline data.
    
    Provides:
    - Pipeline anomaly detection via rolling z-score analysis
    - Natural language interface with configurable processing (stub or LLM)
    - Integration with existing anomaly detection tools
    """
    
    def __init__(self, use_llm: bool = False, data_path: str = "data_transformed/canonical_dataset.parquet"):
        """
        Initialize anomaly agent with configurable query processing.
        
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
        self.register_anomaly_tools()
    
    # ---- Tool Registration ----
    def register_anomaly_tools(self) -> None:
        """Register anomaly detection tools."""
        self.register_tool(
            name="pipeline_rolling_zscore",
            tool_func=self.run_pipeline_anomaly_detection,
            description="Detect anomalies in pipeline daily net flows using rolling z-score analysis (30-day window, 3σ threshold)"
        )
        
        self.register_tool(
            name="yearly_anomaly_detection",
            tool_func=self.run_yearly_anomaly_detection,
            description="Detect anomalies in yearly patterns using rolling z-score analysis across both key columns (netflow, scheduled_quantity)"
        )
    
    # ---- Core Anomaly Detection Tasks ----
    def run_pipeline_anomaly_detection(self, **kwargs) -> Dict[str, Any]:
        """
        Execute the pipeline rolling z-score anomaly detection.
        
        Returns:
            Dict containing results, output files, and summary statistics
        """
        try:
            print("🔍 Running pipeline anomaly detection...")
            
            # Extract rolling window from tool parameters if available
            rolling_window = kwargs.get('rolling_window', 30)
            
            # Execute the anomaly detection
            self.execute_anomaly_detection(rolling_window=rolling_window)
            
            # Analyze results  
            results_summary = self.analyze_anomaly_results(rolling_window=rolling_window)
            results_summary["parameters"] = {"rolling_window": rolling_window}
            
            return results_summary
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"❌ Anomaly detection failed: {str(e)}",
                "error_details": str(e)
            }
    
    def run_yearly_anomaly_detection(self, **kwargs) -> Dict[str, Any]:
        """
        Execute the yearly anomaly detection across all columns.
        
        Returns:
            Dict containing results, output files, and summary statistics
        """
        try:
            print("📅 Running yearly anomaly detection...")
            
            # Extract rolling window from tool parameters if available
            rolling_window = kwargs.get('rolling_window', 30)
            
            # Execute the yearly anomaly detection
            self.execute_yearly_anomaly_detection(rolling_window=rolling_window)
            
            # Analyze results  
            results_summary = self.analyze_yearly_anomaly_results(rolling_window)
            results_summary["parameters"] = {"rolling_window": rolling_window}
            
            return results_summary
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"❌ Yearly anomaly detection failed: {str(e)}",
                "error_details": str(e)
            }
    
    def execute_anomaly_detection(self, rolling_window: int = 30) -> None:
        """Execute the pipeline rolling z-score anomaly detection module."""
        from src.anomaly_detection.pipeline_rolling_zscore import run_pipeline_anomaly_detection
        run_pipeline_anomaly_detection(rolling_window=rolling_window)
    
    def execute_yearly_anomaly_detection(self, rolling_window: int = 30) -> None:
        """Execute the yearly anomaly detection module."""
        from src.anomaly_detection.yearly_anomaly_detection import run_yearly_anomaly_detection
        run_yearly_anomaly_detection(rolling_window=rolling_window)
    
    def analyze_anomaly_results(self, rolling_window: int = 30) -> Dict[str, Any]:
        """Analyze and summarize anomaly detection results."""
        results_dir = repo_root / "results" / "anomaly_detection" / f"pipeline_rolling_zscore_rollingWindow={rolling_window}"
        output_csv = results_dir / "pipeline_anomalies.csv"
        
        if not output_csv.exists():
            return {
                "status": "error",
                "message": "Anomaly detection completed but output file not found",
                "expected_output": str(output_csv)
            }
        
        # Load and summarize results
        import polars as pl
        anomaly_df = pl.read_csv(output_csv)
        
        summary_stats = self.compute_anomaly_summary(anomaly_df)
        output_files = self.get_output_files(results_dir)
        
        return {
            "status": "success",
            "message": f"✅ Anomaly detection completed successfully",
            "summary": summary_stats,
            "top_anomalous_pipelines": summary_stats["top_pipelines"],
            "output_files": output_files,
            "methodology": {
                "algorithm": "Rolling Z-Score",
                "window_size": "30 days",
                "threshold": "3 standard deviations",
                "detection_type": "Daily net flow anomalies"
            }
        }
    
    def compute_anomaly_summary(self, anomaly_df) -> Dict[str, Any]:
        """Compute summary statistics from anomaly detection results."""
        import polars as pl
        
        # Count anomalies by pipeline
        anomaly_summary = (
            anomaly_df
            .filter(pl.col("is_anomaly") == True)
            .group_by("pipeline_name")
            .len()
            .sort("len", descending=True)
        )
        
        # Count total anomalies
        total_anomalies = int(anomaly_df.filter(pl.col("is_anomaly") == True).height)
        total_pipelines = int(anomaly_df.select("pipeline_name").n_unique())
        pipelines_with_anomalies = int(anomaly_summary.height)
        anomaly_rate = f"{(total_anomalies / len(anomaly_df)) * 100:.2f}%" if len(anomaly_df) > 0 else "0%"
        
        return {
            "total_anomalies": total_anomalies,
            "total_pipelines_analyzed": total_pipelines,
            "pipelines_with_anomalies": pipelines_with_anomalies,
            "anomaly_rate": anomaly_rate,
            "top_pipelines": anomaly_summary.head(5).to_dicts() if anomaly_summary.height > 0 else []
        }
    
    def get_output_files(self, results_dir: Path) -> Dict[str, Any]:
        """Get information about output files generated."""
        png_files = list(results_dir.glob("pipeline_*.png"))
        output_csv = results_dir / "pipeline_anomalies.csv"
        
        return {
            "csv_results": str(output_csv),
            "visualizations": [str(f) for f in png_files[:5]],  # Show first 5
            "total_visualizations": len(png_files)
        }
    
    def analyze_yearly_anomaly_results(self, rolling_window: int) -> Dict[str, Any]:
        """Analyze and summarize yearly anomaly detection results."""
        results_dir = repo_root / "results" / "anomaly_detection" / f"yearly_rolling_zscore_rollingWindow={rolling_window}"
        
        # Check for expected output files
        plot_file = results_dir / "yearly_comparison.png"
        csv_files = list(results_dir.glob("yearly_anomalies_*.csv"))
        
        if not plot_file.exists() or not csv_files:
            return {
                "status": "error",
                "message": "Yearly anomaly detection completed but output files not found",
                "expected_files": [str(plot_file)] + [str(f) for f in csv_files]
            }
        
        # Load and summarize results for each column
        import polars as pl
        total_anomalies_all = 0
        total_days_all = 0
        column_summaries = {}
        
        for csv_file in csv_files:
            column_name = csv_file.stem.replace('yearly_anomalies_', '')
            try:
                df = pl.read_csv(csv_file)
                anomalies = int(df.filter(pl.col("is_anomaly") == True).height)
                days = len(df)
                years = df.select("year").n_unique()
                
                total_anomalies_all += anomalies
                total_days_all += days
                
                column_summaries[column_name] = {
                    "anomalies": anomalies,
                    "days": days,
                    "years": years,
                    "anomaly_rate": f"{(anomalies / days) * 100:.2f}%" if days > 0 else "0%"
                }
            except Exception as e:
                print(f"Error processing {csv_file}: {e}")
        
        overall_rate = f"{(total_anomalies_all / total_days_all) * 100:.2f}%" if total_days_all > 0 else "0%"
        
        return {
            "status": "success",
            "message": f"✅ Yearly anomaly detection completed successfully",
            "summary": {
                "total_anomalies": total_anomalies_all,
                "total_column_days": total_days_all,
                "columns_analyzed": len(column_summaries),
                "overall_anomaly_rate": overall_rate,
                "per_column": column_summaries
            },
            "output_files": {
                "comparison_plot": str(plot_file),
                "csv_results": [str(f) for f in csv_files],
                "total_files": len(csv_files) + 1
            },
            "methodology": {
                "algorithm": "Yearly Rolling Z-Score",
                "window_size": f"{rolling_window} days",
                "threshold": "3 standard deviations",
                "detection_type": "Per-year anomalies in netflow and scheduled_quantity",
                "columns": ["netflow", "scheduled_quantity"]
            }
        }
    
    # ---- Query Processing ----
    def query(self, question: str) -> Dict[str, Any]:
        """
        Process anomaly-related questions using base agent query processing.
        
        Args:
            question: Natural language question about anomalies
            
        Returns:
            Dict containing response and evidence
        """
        if not self.initialized:
            return {
                "response": "❌ Agent not initialized. Please call initialize() first.",
                "status": "error"
            }
        
        # Use base agent query processing
        result = super().query(question)
        
        # Format the response for anomaly-specific output
        if result["status"] == "success" and result.get("tool_result"):
            return self.format_anomaly_response(result["tool_result"], result)
        elif result["status"] == "info":
            return self.provide_help_response(question, result)
        else:
            return result
    
    def format_anomaly_response(self, tool_result: Dict[str, Any], base_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """Format the anomaly detection results into a user-friendly response."""
        # Handle both flat and nested summary structures
        if "summary" in tool_result:
            summary = tool_result["summary"]
        else:
            # Fallback: construct summary from available data
            summary = {
                "total_anomalies": tool_result.get("total_anomalies", 0),
                "pipelines_with_anomalies": tool_result.get("pipelines_with_anomalies", 0),
                "total_pipelines_analyzed": tool_result.get("total_pipelines_analyzed", 0),
                "anomaly_rate": tool_result.get("anomaly_rate", "0%")
            }
        methodology = tool_result.get("methodology", {})
        
        # Check if this is pipeline or yearly detection based on summary structure
        if "pipelines_with_anomalies" in summary:
            # Pipeline detection format
            response = f"""🔍 **Pipeline Anomaly Analysis Results**

        **Column Definitions:**
        - `scheduled_quantity`: Raw planned gas volume
        - `rec_del_sign`: Receipt/delivery direction indicator (+1 for receipts, -1 for deliveries)
        - `netflow`: Directional flow (scheduled_quantity * rec_del_sign)

        Found **{summary['total_anomalies']} anomalies** across **{summary['pipelines_with_anomalies']} pipelines** (out of {summary['total_pipelines_analyzed']} total pipelines analyzed).

        **Anomaly Rate:** {summary['anomaly_rate']}

        **Most Anomalous Pipelines:**"""
            
            if tool_result.get("top_anomalous_pipelines"):
                for i, pipeline in enumerate(tool_result["top_anomalous_pipelines"], 1):
                    response += f"\n        {i}. {pipeline['pipeline_name']}: {pipeline['len']} anomalies"
            else:
                response += "\n        No significant anomalies detected."
            
            response += f"""

        **Analysis Details:**
        - Method: {methodology.get('algorithm', 'Unknown')}
        - Window: {methodology.get('window_size', 'Unknown')}
        - Threshold: {methodology.get('threshold', 'Unknown')}
        - Results saved to: `{tool_result.get('output_files', {}).get('csv_results', 'N/A')}`
        - Visualizations: {tool_result.get('output_files', {}).get('total_visualizations', 0)} charts generated"""
        
        else:
            # Yearly detection format
            response = f"""📅 **Yearly Anomaly Analysis Results**

        **Column Definitions:**
        - `scheduled_quantity`: Raw planned gas volume
        - `rec_del_sign`: Receipt/delivery direction indicator (+1 for receipts, -1 for deliveries)
        - `netflow`: Directional flow (scheduled_quantity * rec_del_sign)

        Found **{summary['total_anomalies']} anomalies** across **{summary['columns_analyzed']} columns** spanning multiple years.

        **Overall Anomaly Rate:** {summary['overall_anomaly_rate']}

        **Per-Column Analysis:**"""
            
            for column, stats in summary.get("per_column", {}).items():
                response += f"\n        - {column}: {stats['anomalies']} anomalies in {stats['days']:,} days ({stats['anomaly_rate']})"
            
            output_files = tool_result.get("output_files", {})
            response += f"""

        **Analysis Details:**
        - Method: {methodology.get('algorithm', 'Unknown')}
        - Window: {methodology.get('window_size', 'Unknown')}
        - Threshold: {methodology.get('threshold', 'Unknown')}
        - Columns: {', '.join(methodology.get('columns', []))}
        - Comparison plot: `{output_files.get('comparison_plot', 'N/A')}`
        - Result files: {output_files.get('total_files', 0)} files generated"""
        
        # Combine base result evidence with tool-specific evidence
        evidence = base_result.get("evidence", {}) if base_result else {}
        tool_name = "pipeline_rolling_zscore" if "pipelines_with_anomalies" in summary else "yearly_anomaly_detection"
        
        evidence.update({
            "tool_used": tool_name,
            "methodology": methodology,
            "summary_stats": summary,
            "output_files": tool_result.get("output_files", {}),
            "parameters": tool_result.get("parameters", {})
        })
        
        return {
            "response": response,
            "evidence": evidence,
            "status": "success"
        }
    
    def provide_help_response(self, question: str, base_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """Provide help response for non-anomaly queries."""
        # Get processing information from base result
        processing_info = base_result.get("processing", {}) if base_result else {}
        method = processing_info.get("method", "unknown")
        
        response = f"""This agent specializes in **anomaly detection**. Try asking about:
        - 'Find anomalies in the pipeline data'
        - 'Are there any unusual patterns?'
        - 'Detect outliers in gas flow'
        
        Your question: '{question}' doesn't appear to be anomaly-related.
        Processing method: {method} (LLM: {self.use_llm})"""
        
        # Combine evidence from base result
        evidence = base_result.get("evidence", {}) if base_result else {}
        evidence.update({
            "available_tools": list(self.tools.keys()),
            "specialization": "Pipeline anomaly detection",
            "llm_enabled": self.use_llm
        })
        
        return {
            "response": response,
            "evidence": evidence,
            "status": "info"
        }


def main():
    """Main function for standalone execution with mode selection."""
    print("🚀 Starting Anomaly Detection Agent...")
    
    # Check if LLM mode was requested via environment variable
    use_llm = os.getenv("USE_LLM", "false").lower() in ["true", "1", "yes"]
    
    # Initialize agent with selected mode
    print(f"🔧 Mode: {'LLM-powered' if use_llm else 'Keyword-based'} query processing")
    agent = AnomalyAgent(use_llm=use_llm)
    success = agent.initialize()
    
    if not success:
        print("❌ Agent initialization failed")
        return
    
    # Demo queries for both anomaly detection tools and non-anomaly cases
    demo_questions = [
        "Find anomalies in the pipeline data",
        "Detect yearly anomalies across time periods",
        "Find anomalies by pipeline company",
        "Show me annual anomaly trends",
        "What is the weather today?"
    ]
    
    for demo_question in demo_questions:
        print(f"\n📝 Demo query: '{demo_question}'")
        
        result = agent.query(demo_question)
        print(f"\n✅ Response:\n{result['response']}")
        
        if result.get('evidence'):
            method = result['evidence'].get('method', 'unknown')
            print(f"\n📊 Processing method: {method}")
            if result['evidence'].get('summary_stats'):
                print(f"📈 Summary: {result['evidence']['summary_stats']}")
        
        print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
