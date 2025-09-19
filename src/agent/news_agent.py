#!/usr/bin/env python3
"""
News Feed/Search Agent for Causal Inference and Timeline Storytelling

Agent that specializes in news search analysis, causal inference between news events
and operational pipeline data, and interactive dashboard visualization.

Integrates with the story dashboard and canonical news search results.
Supports both stub (keyword-based) and LLM-powered query processing.

Features:
- News search and analysis across pipeline entities
- Causal inference between news events and operational changes
- Interactive dashboard launch for timeline storytelling
- Entity-specific deep-dive analysis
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


class NewsAgent(BaseAgent):
    """
    Agent specialized for news feed analysis and causal inference in pipeline data.
    
    Provides:
    - News search and entity analysis across pipeline companies
    - Causal inference between news events and operational metrics
    - Interactive dashboard launch for timeline storytelling
    - Integration between news data and canonical pipeline operations
    """
    
    def __init__(self, use_llm: bool = False, data_path: str = "data_transformed/canonical_dataset.parquet"):
        """
        Initialize news agent with configurable query processing.
        
        Args:
            use_llm: If True, use LLM for query processing; if False, use keyword matching
            data_path: Path to the canonical dataset file
        """
        # Create appropriate query processor
        if use_llm:
            try:
                query_processor = LLMQueryProcessor()
                print("🤖 Using LLM-powered query processing for news analysis")
            except Exception as e:
                print(f"❌ Failed to initialize LLM processor: {e}")
                print("💥 Terminating - LLM mode explicitly requested but failed")
                raise
        else:
            query_processor = StubQueryProcessor()
            print("🎯 Using keyword-based query processing for news analysis")
        
        # Initialize base agent with selected processor
        super().__init__(query_processor, data_path)
        self.use_llm = use_llm
        self.dashboard_process = None
        self.register_news_tools()
    
    # ---- Tool Registration ----
    def register_news_tools(self) -> None:
        """Register news analysis and dashboard tools."""
        self.register_tool(
            name="launch_story_dashboard",
            tool_func=self.launch_story_dashboard,
            description="Launch interactive Dash dashboard for timeline storytelling with news events and operational data integration"
        )
        
    
    # ---- Core News Analysis Tasks ----
    def launch_story_dashboard(self, **kwargs) -> Dict[str, Any]:
        """
        Launch the interactive Dash story dashboard for timeline storytelling.
        
        Returns:
            Dict containing dashboard status and access information
        """
        try:
            print("🚀 Launching Pipeline Story Dashboard...")
            
            # Get news dashboard port from config
            from utils.dashboard_ports import get_dashboard_port, get_dashboard_host
            port = get_dashboard_port('news_search')
            host = get_dashboard_host()
            
            # Check if dashboard is already running
            if self.dashboard_process and self.dashboard_process.poll() is None:
                return {
                    "status": "info",
                    "message": "📊 Dashboard is already running",
                    "access_url": f"http://{host}:{port}",
                    "features": self.get_dashboard_features(),
                    "entities_available": self.get_available_entities()["total_entities"]
                }
            
            # Launch dashboard in background
            dashboard_script = repo_root / "src" / "news_search" / "run_dashboard.py"
            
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
                    "message": "✅ Pipeline Story Dashboard launched successfully",
                    "access_url": f"http://{host}:{port}",
                    "dashboard_pid": self.dashboard_process.pid,
                    "features": self.get_dashboard_features(),
                    "entities_available": self.get_available_entities()["total_entities"],
                    "instructions": {
                        "access": f"Open browser to http://{host}:{port}",
                        "top_entity": "Southern California Gas Company (100 articles)",
                        "usage": "Select entity from dropdown to explore timeline story"
                    }
                }
            else:
                return {
                    "status": "error",
                    "message": "❌ Dashboard failed to start",
                    "error_details": self.dashboard_process.stderr.read().decode() if self.dashboard_process.stderr else "Unknown error"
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
            "timeline_storytelling": "Chronological view of news vs operational data",
            "entity_deep_dive": "Single entity view with dropdown selection",
            "news_annotations": "News events as markers on operational charts",
            "daily_aggregation": "News dates matched to operational days",
            "netflow_analysis": "Netflow analysis with scheduled quantities",
            "interactive_exploration": "Hover details, zoom, pan capabilities"
        }
    
    def get_available_entities(self) -> Dict[str, Any]:
        """Load available entities with news coverage from dashboard integration."""
        try:
            from news_search.run_dashboard import PipelineStoryDashboard
            dashboard = PipelineStoryDashboard()
            entities_df = dashboard.get_entities_with_news()
            
            # Convert DataFrame to expected dict structure
            entities_list = []
            if len(entities_df) > 0:
                entities_list = [
                    {"entity": row["entity"], "results": row["results"], "slug": row["slug"]}
                    for _, row in entities_df.iterrows()
                ]
            
            return {
                "entities": entities_list,
                "total_entities": len(entities_df)
            }
        except Exception as e:
            print(f"Error loading entities: {e}")
            return {"entities": [], "total_entities": 0}
    
    # ---- Query Processing ----
    def query(self, question: str) -> Dict[str, Any]:
        """
        Process news-related questions using base agent query processing.
        
        Args:
            question: Natural language question about news, causality, or dashboards
            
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
        
        # Format the response for news-specific output
        if result["status"] == "success" and result.get("tool_result"):
            return self.format_news_response(result["tool_result"], result)
        elif result["status"] == "info":
            return self.provide_news_help_response(question, result)
        else:
            return result
    
    def format_news_response(self, tool_result: Dict[str, Any], base_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """Format the news analysis results into a user-friendly response."""
        
        tool_name = base_result.get("evidence", {}).get("tool_used", "unknown")
        
        if tool_name == "launch_story_dashboard":
            response = f"""🚀 **Pipeline Story Dashboard**

Dashboard Status: {tool_result['message']}

**Access Information:**
- URL: {tool_result.get('access_url', 'N/A')}
- Entities Available: {tool_result.get('entities_available', 0)}
- Process ID: {tool_result.get('dashboard_pid', 'N/A')}

**Features:**
- 📊 Timeline storytelling with chronological news vs operational data
- 🎯 Entity deep-dive with dropdown selection (ranked by news volume)
- 📰 News annotations as markers on operational charts  
- ⏱️ Daily aggregation matching news dates to operational days
- 📈 Netflow analysis with scheduled quantities and transaction counts

**Top Entity:** {tool_result.get('instructions', {}).get('top_entity', 'Southern California Gas Company')}

**Instructions:** {tool_result.get('instructions', {}).get('usage', 'Select entity from dropdown to explore timeline story')}"""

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
    
    def provide_news_help_response(self, question: str, base_result: Dict[str, Any] = None) -> Dict[str, Any]:
        """Provide help response for news-related queries."""
        processing_info = base_result.get("processing", {}) if base_result else {}
        method = processing_info.get("method", "unknown")
        
        response = f"""This agent specializes in **news feed analysis and causal inference**. Try asking about:

📊 **Dashboard:**
- 'Launch the story dashboard'
- 'Show me the timeline visualization'
- 'Start the news dashboard'

📰 **Dashboard Features:**  
- Interactive timeline storytelling
- News event annotations on operational charts
- Entity deep-dive analysis

Your question: '{question}' didn't match our news analysis capabilities.
Processing method: {method} (LLM: {self.use_llm})"""
        
        evidence = base_result.get("evidence", {}) if base_result else {}
        evidence.update({
            "available_tools": list(self.tools.keys()),
            "specialization": "News feed analysis and causal inference",
            "llm_enabled": self.use_llm,
            "dashboard_available": True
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
    print("🚀 Starting News Feed/Search Agent...")
    
    # Check if LLM mode was requested via environment variable
    use_llm = os.getenv("USE_LLM", "false").lower() in ["true", "1", "yes"]
    
    # Initialize agent with selected mode
    print(f"🔧 Mode: {'LLM-powered' if use_llm else 'Keyword-based'} query processing")
    agent = NewsAgent(use_llm=use_llm)
    success = agent.initialize()
    
    if not success:
        print("❌ Agent initialization failed")
        return
    
    # Demo queries for dashboard functionality
    demo_questions = [
        "Launch the story dashboard",
        "Start the dashboard",
        "Show me the timeline visualization",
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
