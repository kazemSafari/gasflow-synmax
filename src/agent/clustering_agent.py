#!/usr/bin/env python3
"""
Clustering Analysis Agent for Pipeline Behavioral Analysis

Agent that specializes in pipeline clustering analysis, providing
comprehensive behavioral analysis and interactive dashboard visualization.

Integrates with the clustering analysis dashboard and supports both stub (keyword-based) 
and LLM-powered query processing.

Features:
- Pipeline clustering analysis with K-means behavioral grouping
- Principal Component Analysis (PCA) and feature distribution analysis  
- Interactive cluster exploration with netflow curve visualization
- SHAP explainability for feature importance analysis
- Interactive dashboard launch for cluster visualization
- Top pipeline analysis by netflow within clusters
- Integration with canonical operational data
"""

import os
import sys
import subprocess
import threading
import time
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from datetime import datetime, timedelta

# Add paths for imports
repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root / "src"))

from .base_agent import BaseAgent
from .query_processor import StubQueryProcessor, LLMQueryProcessor


class ClusteringAgent(BaseAgent):
    """
    Agent specialized for pipeline clustering analysis and behavioral grouping.
    
    Provides:
    - Comprehensive clustering analysis with K-means behavioral grouping
    - Principal Component Analysis (PCA) for dimensionality reduction and visualization
    - Interactive cluster exploration with dynamic netflow curve visualization
    - Feature distribution analysis with violin plots and SHAP explainability
    - Interactive dashboard launch for cluster visualization and exploration
    - Top pipeline analysis by netflow volume within each behavioral cluster
    """
    
    def __init__(self, use_llm: bool = False, data_path: str = "data_transformed/canonical_dataset.parquet"):
        """
        Initialize clustering agent with configurable query processing.
        
        Args:
            use_llm: If True, use LLM for query processing; if False, use keyword matching
            data_path: Path to the canonical dataset file
        """
        # Create appropriate query processor
        if use_llm:
            try:
                query_processor = LLMQueryProcessor()
                print("🤖 Using LLM-powered query processing for clustering analysis")
            except Exception as e:
                print(f"❌ Failed to initialize LLM processor: {e}")
                print("💥 Terminating - LLM mode explicitly requested but failed")
                raise
        else:
            query_processor = StubQueryProcessor()
            print("🎯 Using keyword-based query processing for clustering analysis")
        
        # Initialize base agent with selected processor
        super().__init__(query_processor, data_path)
        self.use_llm = use_llm
        self.dashboard_process = None
        self.register_clustering_tools()
    
    # ---- Tool Registration ----
    def register_clustering_tools(self) -> None:
        """Register clustering analysis and dashboard tools."""
        self.register_tool(
            name="launch_clustering_dashboard",
            tool_func=self.launch_clustering_dashboard,
            description="Launch interactive Dash dashboard for pipeline clustering analysis with behavioral grouping, PCA visualization, and netflow curves"
        )
        
    
    # ---- Core Clustering Analysis Tasks ----
    def launch_clustering_dashboard(self, **kwargs) -> Dict[str, Any]:
        """
        Launch the interactive Dash clustering analysis dashboard.
        
        Returns:
            Dict containing dashboard status and access information
        """
        try:
            print("🚀 Launching Pipeline Clustering Dashboard...")
            
            # Get clustering port from config
            from utils.dashboard_ports import get_dashboard_port, get_dashboard_host
            port = get_dashboard_port('clustering')
            host = get_dashboard_host()
            
            # Check if dashboard is already running
            if self.dashboard_process and self.dashboard_process.poll() is None:
                return {
                    "status": "info",
                    "message": "📊 Clustering Dashboard is already running",
                    "access_url": f"http://{host}:{port}",
                    "features": self.get_dashboard_features(),
                    "available_clusters": self.get_available_clusters()["total_clusters"]
                }
            
            # Launch dashboard in background
            dashboard_script = repo_root / "src" / "clustering" / "run_dashboard.py"
            
            if not dashboard_script.exists():
                return {
                    "status": "error",
                    "message": "❌ Dashboard script not found",
                    "error_details": f"Missing file: {dashboard_script}"
                }
            
            # Check if required clustering results exist
            results_check = self.check_clustering_results()
            if not results_check["complete"]:
                return {
                    "status": "error",
                    "message": "❌ Clustering results not found. Please run clustering analysis first.",
                    "error_details": f"Missing files: {', '.join(results_check['missing_files'])}",
                    "solution": "Run: python -m src.clustering.canonical_clustering && python -m src.clustering.shap_explainer"
                }
            
            self.dashboard_process = subprocess.Popen(
                [sys.executable, str(dashboard_script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(repo_root)
            )
            
            # Wait a moment for dashboard to start
            time.sleep(3)
            
            # Check if dashboard started successfully
            if self.dashboard_process.poll() is None:
                return {
                    "status": "success",
                    "message": "✅ Pipeline Clustering Dashboard launched successfully",
                    "access_url": f"http://{host}:{port}",
                    "dashboard_pid": self.dashboard_process.pid,
                    "features": self.get_dashboard_features(),
                    "available_clusters": self.get_available_clusters()["total_clusters"],
                    "cluster_details": self.get_available_clusters()["cluster_names"],
                    "instructions": {
                        "access": f"Open browser to http://{host}:{port}",
                        "cluster_selection": "Use dropdown to select different behavioral clusters",
                        "analysis_types": ["Model Selection (Elbow/Silhouette)", "PCA Visualization", "Behavioral Profiles", "Feature Distributions", "Netflow Curves"],
                        "usage": "Select cluster from dropdown to explore behavioral characteristics and top pipelines"
                    }
                }
            else:
                stderr_output = ""
                if self.dashboard_process.stderr:
                    stderr_output = self.dashboard_process.stderr.read().decode()
                return {
                    "status": "error",
                    "message": "❌ Dashboard failed to start",
                    "error_details": stderr_output if stderr_output else "Unknown error"
                }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"❌ Failed to launch dashboard: {str(e)}",
                "error_details": str(e)
            }
    
    
    # ---- Helper Methods ----
    def get_dashboard_features(self) -> Dict[str, Any]:
        """Get dashboard feature descriptions."""
        return {
            "static_visualizations": "Model selection (elbow, silhouette), PCA scatter plot, behavioral radar chart",
            "interactive_components": "Cluster selection dropdown, dynamic netflow curves, feature distributions",
            "cluster_analysis": "K-means behavioral grouping with optimized cluster count selection",
            "pca_visualization": "2D PCA scatter plot with feature loading arrows and cluster separation",
            "behavioral_profiles": "Radar chart showing cluster characteristics across key operational metrics",
            "feature_distributions": "Violin plots showing cluster-wise feature distributions with SHAP analysis",
            "netflow_curves": "Interactive time series of top 5 pipelines by netflow within selected cluster",
            "cluster_summary": "Real-time statistics and pipeline counts for each behavioral cluster",
            "color_coordination": "Consistent color scheme across all visualizations (Black, Red, Blue, Green, Orange, Purple)"
        }
    
    def get_available_clusters(self) -> Dict[str, Any]:
        """Load available clusters with behavioral analysis results."""
        try:
            # Check if clustering results exist
            results_dir = repo_root / "results" / "clustering"
            profiles_file = results_dir / "pipeline_profiles_labeled.csv"
            
            if not profiles_file.exists():
                return {"clusters": [], "total_clusters": 0, "cluster_names": {}}
            
            import pandas as pd
            profiles_df = pd.read_csv(profiles_file)
            
            # Get unique clusters
            available_clusters = sorted(profiles_df['cluster'].unique())
            
            # Get cluster names (based on top pipeline in each cluster)
            cluster_names = {}
            for cluster_id in available_clusters:
                cluster_pipelines = profiles_df[profiles_df['cluster'] == cluster_id]
                # Get top pipeline by absolute netflow
                top_pipeline = cluster_pipelines.loc[cluster_pipelines['abs_mean_netflow'].idxmax()]
                cluster_names[cluster_id] = top_pipeline['pipeline_name'][:20] + "..." if len(top_pipeline['pipeline_name']) > 20 else top_pipeline['pipeline_name']
            
            return {
                "clusters": available_clusters,
                "total_clusters": len(available_clusters),
                "cluster_names": cluster_names
            }
        except Exception as e:
            print(f"Error loading clusters: {e}")
            return {"clusters": [], "total_clusters": 0, "cluster_names": {}}
    
    def check_clustering_results(self) -> Dict[str, Any]:
        """Check if all required clustering result files exist."""
        results_dir = repo_root / "results" / "clustering"
        
        required_files = [
            "pipeline_profiles_labeled.csv",
            "elbow_silhouette.png",
            "pca_plot_improved.png", 
            "company_labeled_radar_chart.png",
            "cluster_1_violin.png",
            "cluster_2_violin.png",
            "cluster_3_violin.png"
        ]
        
        missing_files = []
        for file_name in required_files:
            file_path = results_dir / file_name
            if not file_path.exists():
                missing_files.append(file_name)
        
        return {
            "complete": len(missing_files) == 0,
            "missing_files": missing_files,
            "total_required": len(required_files),
            "results_directory": str(results_dir)
        }
    
    # ---- Query Processing ----
    def query(self, question: str) -> Dict[str, Any]:
        """
        Process clustering-related questions using base agent query processing.
        
        Args:
            question: Natural language question about clustering, behavioral analysis, or dashboards
            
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
        
        # Format the response for clustering-specific output
        if result["status"] == "success" and result.get("tool_result"):
            return self.format_clustering_response(result["tool_result"], result)
        elif result["status"] == "info":
            return self.provide_clustering_help_response(question, result)
        else:
            return result
    
    def format_clustering_response(self, tool_result: Dict[str, Any], base_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """Format the clustering analysis results into a user-friendly response."""
        
        tool_name = base_result.get("evidence", {}).get("tool_used", "unknown")
        
        if tool_name == "launch_clustering_dashboard":
            response = f"""🚀 **Pipeline Clustering Analysis Dashboard**

Dashboard Status: {tool_result['message']}

**Access Information:**
- URL: {tool_result.get('access_url', 'N/A')}
- Clusters Available: {tool_result.get('available_clusters', 0)}
- Process ID: {tool_result.get('dashboard_pid', 'N/A')}

**Behavioral Analysis Features:**
- 📊 Model selection with elbow method and silhouette analysis for optimal K
- 🎯 Principal Component Analysis (PCA) with 2D scatter plot and feature loadings  
- 📈 Behavioral profiles with radar chart showing cluster characteristics
- 🎻 Feature distributions with violin plots and SHAP explainability analysis
- 📉 Interactive netflow curves for top 5 pipelines within each cluster
- 📋 Real-time cluster summary statistics and pipeline counts
- 🎨 Color-coordinated visualizations across all components

**Available Clusters:**"""

            if tool_result.get('cluster_details'):
                for cluster_id, cluster_name in tool_result['cluster_details'].items():
                    response += f"\n- Cluster {cluster_id + 1}: {cluster_name}"
            else:
                response += "\n- No cluster information available"

            response += f"""

**Analysis Types Available:**
{', '.join(tool_result.get('instructions', {}).get('analysis_types', []))}

**Instructions:** {tool_result.get('instructions', {}).get('usage', 'Select cluster from dropdown to explore behavioral characteristics')}"""

        else:
            response = f"✅ **{tool_name}** completed successfully.\n\nResults: {tool_result.get('message', 'Analysis complete')}"
        
        # Combine evidence
        evidence = base_result.get("evidence", {}) if base_result else {}
        evidence.update({
            "tool_used": tool_name,
            "analysis_results": tool_result,
            "methodology": tool_result.get("methodology", {}),
        })
        
        return {
            "response": response,
            "evidence": evidence,
            "status": "success"
        }
    
    def provide_clustering_help_response(self, question: str, base_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """Provide help response for clustering analysis queries."""
        processing_info = base_result.get("processing", {}) if base_result else {}
        method = processing_info.get("method", "unknown")
        
        response = f"""This agent specializes in **pipeline clustering analysis and behavioral grouping**. Try asking about:

📊 **Dashboard:**
- 'Launch the clustering dashboard'
- 'Show me the behavioral analysis'
- 'Start the clustering dashboard'
- 'Open cluster visualization'

📈 **Clustering Analysis Capabilities:**  
- K-means behavioral grouping with optimized cluster count selection
- Principal Component Analysis (PCA) for dimensionality reduction
- Feature distribution analysis with violin plots and SHAP explainability
- Interactive cluster exploration with netflow curve visualization
- Behavioral profiling across key operational metrics

🎯 **Dashboard Features:**
- Model selection plots (elbow method, silhouette analysis)
- PCA scatter plot with feature loading arrows
- Behavioral radar chart showing cluster characteristics  
- Interactive netflow curves for top pipelines per cluster
- Real-time cluster summary statistics
- Color-coordinated visualizations

Your question: '{question}' didn't match our clustering analysis capabilities.
Processing method: {method} (LLM: {self.use_llm})"""
        
        evidence = base_result.get("evidence", {}) if base_result else {}
        evidence.update({
            "available_tools": list(self.tools.keys()),
            "specialization": "Pipeline clustering analysis and behavioral grouping",
            "llm_enabled": self.use_llm,
            "dashboard_available": True,
            "analysis_methods": ["k_means", "pca", "shap_explainer", "feature_distributions", "behavioral_profiling"],
            "visualization_types": ["elbow_plot", "silhouette_analysis", "pca_scatter", "radar_chart", "violin_plots", "netflow_curves"]
        })
        
        return {
            "response": response,
            "evidence": evidence,
            "status": "info"
        }
    
    def __del__(self):
        """Cleanup: terminate dashboard process if running."""
        if hasattr(self, 'dashboard_process') and self.dashboard_process and self.dashboard_process.poll() is None:
            try:
                self.dashboard_process.terminate()
                print("🛑 Dashboard process terminated")
            except:
                pass


def main():
    """Main function for standalone execution with mode selection."""
    print("🚀 Starting Pipeline Clustering Analysis Agent...")
    
    # Check if LLM mode was requested via environment variable
    use_llm = os.getenv("USE_LLM", "false").lower() in ["true", "1", "yes"]
    
    # Initialize agent with selected mode
    print(f"🔧 Mode: {'LLM-powered' if use_llm else 'Keyword-based'} query processing")
    agent = ClusteringAgent(use_llm=use_llm)
    success = agent.initialize()
    
    if not success:
        print("❌ Agent initialization failed")
        return
    
    # Demo queries for dashboard functionality
    demo_questions = [
        "Launch the clustering dashboard",
        "Start the behavioral analysis",
        "Show me pipeline clusters", 
        "Open the clustering visualization",
        "What is the weather today?"
    ]
    
    for demo_question in demo_questions:
        print(f"\n📝 Demo query: '{demo_question}'")
        
        result = agent.query(demo_question)
        print(f"\n✅ Response:\n{result['response']}")
        
        if result.get('evidence'):
            method = result['evidence'].get('method', 'unknown')
            print(f"\n📊 Processing method: {method}")
            if result['evidence'].get('analysis_results'):
                print(f"📈 Analysis type: {result['evidence'].get('tool_used', 'unknown')}")
        
        print("\n" + "=" * 60)
    
    # Cleanup
    print("\n🧹 Cleaning up...")


if __name__ == "__main__":
    main()
