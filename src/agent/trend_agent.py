#!/usr/bin/env python3
"""
Trend Analysis Agent for Pipeline Netflow Analysis

Agent that specializes in trend analysis of pipeline netflow data, providing
comprehensive temporal analysis and interactive dashboard visualization.

Integrates with the trend analysis dashboard and supports both stub (keyword-based) 
and LLM-powered query processing.

Features:
- Pipeline trend analysis across multiple time granularities  
- Moving averages, seasonal decomposition, growth rate analysis
- Volatility analysis and change point detection
- Interactive dashboard launch for trend visualization
- Top 20 pipeline analysis with abbreviation support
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

from agent.base_agent import BaseAgent
from agent.query_processor import StubQueryProcessor, LLMQueryProcessor


class TrendAgent(BaseAgent):
    """
    Agent specialized for trend analysis of pipeline netflow data.
    
    Provides:
    - Comprehensive trend analysis across multiple time granularities (daily, weekly, monthly, quarterly, yearly)
    - Statistical methods including moving averages, seasonal decomposition, volatility analysis
    - Top 20 pipeline analysis with netflow and absolute flow metrics
    - Interactive dashboard launch for trend visualization
    - Integration between trend analysis results and canonical pipeline operations
    """
    
    def __init__(self, use_llm: bool = False, data_path: str = "data_transformed/canonical_dataset.parquet"):
        """
        Initialize trend agent with configurable query processing.
        
        Args:
            use_llm: If True, use LLM for query processing; if False, use keyword matching
            data_path: Path to the canonical dataset file
        """
        # Create appropriate query processor
        if use_llm:
            try:
                query_processor = LLMQueryProcessor()
                print("🤖 Using LLM-powered query processing for trend analysis")
            except Exception as e:
                print(f"❌ Failed to initialize LLM processor: {e}")
                print("💥 Terminating - LLM mode explicitly requested but failed")
                raise
        else:
            query_processor = StubQueryProcessor()
            print("🎯 Using keyword-based query processing for trend analysis")
        
        # Initialize base agent with selected processor
        super().__init__(query_processor, data_path)
        self.use_llm = use_llm
        self.dashboard_process = None
        self.register_trend_tools()
    
    # ---- Tool Registration ----
    def register_trend_tools(self) -> None:
        """Register trend analysis and dashboard tools."""
        self.register_tool(
            name="launch_trend_dashboard",
            tool_func=self.launch_trend_dashboard,
            description="Launch interactive Dash dashboard for trend analysis with pipeline netflow visualization across multiple time granularities"
        )
        
    
    # ---- Core Trend Analysis Tasks ----
    def launch_trend_dashboard(self, **kwargs) -> Dict[str, Any]:
        """
        Launch the interactive Dash trend analysis dashboard.
        
        Returns:
            Dict containing dashboard status and access information
        """
        try:
            print("🚀 Launching Pipeline Trend Analysis Dashboard...")
            
            # Get trend dashboard port from config
            from utils.dashboard_ports import get_dashboard_port, get_dashboard_host
            port = get_dashboard_port('trend_analysis')
            host = get_dashboard_host()
            
            # Check if dashboard is already running
            if self.dashboard_process and self.dashboard_process.poll() is None:
                return {
                    "status": "info",
                    "message": "📊 Trend Dashboard is already running",
                    "access_url": f"http://{host}:{port}",
                    "features": self.get_dashboard_features(),
                    "available_companies": self.get_available_companies()["total_companies"]
                }
            
            # Launch dashboard in background
            dashboard_script = repo_root / "src" / "trend_analysis" / "run_dashboard.py"
            
            if not dashboard_script.exists():
                return {
                    "status": "error",
                    "message": "❌ Dashboard script not found",
                    "error_details": f"Missing file: {dashboard_script}"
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
                    "message": "✅ Pipeline Trend Dashboard launched successfully",
                    "access_url": f"http://{host}:{port}",
                    "dashboard_pid": self.dashboard_process.pid,
                    "features": self.get_dashboard_features(),
                    "available_companies": self.get_available_companies()["total_companies"],
                    "instructions": {
                        "access": f"Open browser to http://{host}:{port}",
                        "top_companies": "Select from top 10 pipeline companies by netflow volume",
                        "analysis_types": ["Net Flow Trend", "Absolute Flow Trend", "Transaction Count", "Moving Averages", "Volatility Analysis", "Monthly Aggregation"],
                        "usage": "Select company and analysis type from dropdowns to explore trends"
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
            "trend_analysis": "Comprehensive trend analysis across daily, weekly, monthly, quarterly, yearly granularities",
            "statistical_methods": "Moving averages, seasonal decomposition, growth rates, volatility analysis",
            "top_pipelines": "Focus on top 20 pipeline companies by netflow volume",
            "netflow_analysis": "Signed netflow (scheduled_quantity * rec_del_sign) and absolute flow analysis", 
            "interactive_exploration": "Hover details, zoom, pan capabilities with dynamic explanations",
            "company_abbreviations": "Simple name abbreviations (ANR, DTI, PG&E) for better readability",
            "visual_design": "Black background with light gray plots and large fonts for readability"
        }
    
    def get_available_companies(self) -> Dict[str, Any]:
        """Load available companies with trend analysis results."""
        try:
            # Check if results directory exists
            results_dir = repo_root / "results" / "trend_analysis" / "individual_pipelines"
            if not results_dir.exists():
                return {"companies": [], "total_companies": 0}
            
            # Count available company directories
            company_dirs = [d for d in results_dir.iterdir() if d.is_dir()]
            
            return {
                "companies": [d.name for d in company_dirs[:10]],  # Top 10 for display
                "total_companies": len(company_dirs)
            }
        except Exception as e:
            print(f"Error loading companies: {e}")
            return {"companies": [], "total_companies": 0}
    
    # ---- Query Processing ----
    def query(self, question: str) -> Dict[str, Any]:
        """
        Process trend analysis questions using base agent query processing.
        
        Args:
            question: Natural language question about trends, analysis, or dashboards
            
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
        
        # Format the response for trend-specific output
        if result["status"] == "success" and result.get("tool_result"):
            return self.format_trend_response(result["tool_result"], result)
        elif result["status"] == "info":
            return self.provide_trend_help_response(question, result)
        else:
            return result
    
    def format_trend_response(self, tool_result: Dict[str, Any], base_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """Format the trend analysis results into a user-friendly response."""
        
        tool_name = base_result.get("evidence", {}).get("tool_used", "unknown")
        
        if tool_name == "launch_trend_dashboard":
            response = f"""🚀 **Pipeline Trend Analysis Dashboard**

Dashboard Status: {tool_result['message']}

**Access Information:**
- URL: {tool_result.get('access_url', 'N/A')}
- Companies Available: {tool_result.get('available_companies', 0)}
- Process ID: {tool_result.get('dashboard_pid', 'N/A')}

**Features:**
- 📈 Comprehensive trend analysis across multiple time granularities (daily, weekly, monthly, quarterly, yearly)
- 📊 Statistical methods: moving averages, seasonal decomposition, growth rates, volatility analysis
- 🏭 Top pipeline companies by netflow volume with simple abbreviations (ANR, DTI, PG&E)
- ⚡ Netflow analysis: signed netflow and absolute flow metrics
- 🎨 Professional design: black background, light gray plots, large readable fonts
- 🔍 Interactive exploration with hover details and dynamic method explanations

**Analysis Types Available:**
{', '.join(tool_result.get('instructions', {}).get('analysis_types', []))}

**Instructions:** {tool_result.get('instructions', {}).get('usage', 'Select company and analysis type to explore trends')}"""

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
    
    def provide_trend_help_response(self, question: str, base_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """Provide help response for trend analysis queries."""
        processing_info = base_result.get("processing", {}) if base_result else {}
        method = processing_info.get("method", "unknown")
        
        response = f"""This agent specializes in **pipeline trend analysis and netflow visualization**. Try asking about:

📊 **Dashboard:**
- 'Launch the trend dashboard'
- 'Show me the trend analysis'
- 'Start the pipeline dashboard'
- 'Open trend visualization'

📈 **Analysis Capabilities:**  
- Trend analysis across daily, weekly, monthly, quarterly, yearly granularities
- Moving averages, seasonal decomposition, growth rate analysis
- Volatility analysis and change point detection
- Top 20 pipeline companies by netflow volume
- Netflow (signed) and absolute flow analysis

🎯 **Dashboard Features:**
- Interactive trend visualization
- Company selection with abbreviations  
- Multiple analysis methods with explanations
- Professional design with readable fonts

Your question: '{question}' didn't match our trend analysis capabilities.
Processing method: {method} (LLM: {self.use_llm})"""
        
        evidence = base_result.get("evidence", {}) if base_result else {}
        evidence.update({
            "available_tools": list(self.tools.keys()),
            "specialization": "Pipeline trend analysis and netflow visualization",
            "llm_enabled": self.use_llm,
            "dashboard_available": True,
            "analysis_granularities": ["daily", "weekly", "monthly", "quarterly", "yearly"],
            "statistical_methods": ["moving_averages", "seasonal_decomposition", "growth_rates", "volatility", "change_point"]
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
    print("🚀 Starting Pipeline Trend Analysis Agent...")
    
    # Check if LLM mode was requested via environment variable
    use_llm = os.getenv("USE_LLM", "false").lower() in ["true", "1", "yes"]
    
    # Initialize agent with selected mode
    print(f"🔧 Mode: {'LLM-powered' if use_llm else 'Keyword-based'} query processing")
    agent = TrendAgent(use_llm=use_llm)
    success = agent.initialize()
    
    if not success:
        print("❌ Agent initialization failed")
        return
    
    # Demo queries for dashboard functionality
    demo_questions = [
        "Launch the trend dashboard",
        "Start the trend analysis",
        "Show me pipeline trends",
        "Open the dashboard",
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
