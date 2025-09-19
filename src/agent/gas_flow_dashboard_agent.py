#!/usr/bin/env python3
"""
Gas Flow Dashboard Agent for Pipeline Visualization

Agent that specializes in gas flow visualization and analysis, providing
comprehensive pipeline flow analysis and interactive dashboard visualization.

Integrates with the pipeline gas flow dashboard and supports both stub (keyword-based) 
and LLM-powered query processing with data insights generation.

Features:
- Pipeline gas flow visualization across states and regions
- Transaction flow analysis (receipt vs delivery patterns)  
- Geographic distribution and infrastructure analysis
- Interactive dashboard launch for flow visualization
- LLM-generated insights about gas flow patterns
- Integration with canonical operational data
"""

import os
import sys
import subprocess
import threading
import time
import json
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
from datetime import datetime, timedelta

# Add paths for imports
repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root / "src"))

from agent.base_agent import BaseAgent
from agent.query_processor import StubQueryProcessor, LLMQueryProcessor
from utils.paths import get_repo_root, get_canonical_data_file


class GasFlowDashboardAgent(BaseAgent):
    """
    Agent specialized for gas flow visualization and dashboard analysis.
    
    Provides:
    - Comprehensive gas flow analysis across states and regions
    - Transaction flow patterns (receipt vs delivery analysis)
    - Geographic distribution and infrastructure visualization  
    - Interactive dashboard launch for flow visualization
    - LLM-generated insights about gas flow patterns and trends
    - Integration between flow analysis results and canonical pipeline operations
    """
    
    def __init__(self, use_llm: bool = False, data_path: str = "data_transformed/canonical_dataset.parquet"):
        """
        Initialize gas flow dashboard agent with configurable query processing.
        
        Args:
            use_llm: Whether to use LLM-based query processing (default: False for keyword-based)
            data_path: Path to the canonical dataset
        """
        # Set up query processor based on mode
        if use_llm:
            query_processor = LLMQueryProcessor()
        else:
            query_processor = StubQueryProcessor()
            
        # Initialize base agent
        super().__init__(query_processor=query_processor, data_path=data_path)
        
        self.use_llm = use_llm
        self.dashboard_process: Optional[subprocess.Popen] = None
        self.dashboard_port = 8053  # From dashboard_ports.json
        
        # Register tools
        self._register_tools()
        
        print(f"🧘‍♀️ Gas Flow Dashboard Agent initialized (LLM: {use_llm})")
    
    def _register_tools(self):
        """Register gas flow analysis and dashboard tools."""
        self.register_tool(
            name="launch_gas_flow_dashboard",
            tool_func=self.launch_gas_flow_dashboard,
            description="Launch interactive Dash dashboard for gas flow visualization with pipeline netflow, geographic distribution, and transaction analysis"
        )
    
    # ---- Core Gas Flow Dashboard Tasks ----
    def launch_gas_flow_dashboard(self, **kwargs) -> Dict[str, Any]:
        """
        Launch the interactive Dash gas flow dashboard and generate insights.
        
        Args:
            **kwargs: Optional parameters (unused currently)
            
        Returns:
            Dict containing dashboard status, access information, and insights
        """
        try:
            print("🚀 Launching Pipeline Gas Flow Dashboard...")
            
            # Check if dashboard is already running
            if self.dashboard_process and self.dashboard_process.poll() is None:
                return self._get_dashboard_running_response()
            
            # Launch the dashboard
            dashboard_result = self._launch_dashboard_process()
            
            if dashboard_result["status"] == "success":
                # Generate insights about the gas flow data
                insights = self._generate_gas_flow_insights()
                
                return {
                    "status": "success",
                    "message": "✅ Gas Flow Dashboard launched successfully with insights",
                    "access_url": f"http://127.0.0.1:{self.dashboard_port}",
                    "dashboard_pid": dashboard_result.get("process_id"),
                    "insights": insights,
                    "features": self.get_dashboard_features(),
                    "visualizations": 4  # Based on final dashboard structure
                }
            else:
                return dashboard_result
                
        except Exception as e:
            return {
                "status": "error",
                "message": f"❌ Failed to launch dashboard: {str(e)}",
                "error_details": str(e)
            }
    
    def _launch_dashboard_process(self) -> Dict[str, Any]:
        """Launch the dashboard subprocess."""
        try:
            # Get the dashboard script path
            dashboard_script = get_repo_root() / "src" / "pipeline_gas_flow" / "run_dashboard.py"
            
            if not dashboard_script.exists():
                return {
                    "status": "error",
                    "message": f"❌ Dashboard script not found: {dashboard_script}"
                }
            
            # Launch the dashboard in background
            print(f"📊 Starting dashboard process: python -m src.pipeline_gas_flow.run_dashboard")
            
            self.dashboard_process = subprocess.Popen(
                [sys.executable, "-m", "src.pipeline_gas_flow.run_dashboard"],
                cwd=get_repo_root(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            # Give it a moment to start
            time.sleep(3)
            
            # Check if process is still running (didn't crash immediately)
            if self.dashboard_process.poll() is None:
                print(f"✅ Dashboard process started (PID: {self.dashboard_process.pid})")
                
                return {
                    "status": "success", 
                    "process_id": self.dashboard_process.pid
                }
            else:
                # Process failed to start
                stdout, stderr = self.dashboard_process.communicate()
                error_msg = stderr.decode() if stderr else "Unknown error"
                
                return {
                    "status": "error",
                    "message": f"❌ Dashboard process failed to start: {error_msg}"
                }
                
        except Exception as e:
            return {
                "status": "error",
                "message": f"❌ Failed to launch dashboard process: {str(e)}"
            }
    
    def _get_dashboard_running_response(self) -> Dict[str, Any]:
        """Get response when dashboard is already running."""
        insights = self._generate_gas_flow_insights()
        
        return {
            "status": "info",
            "message": "📊 Gas Flow Dashboard is already running",
            "access_url": f"http://127.0.0.1:{self.dashboard_port}",
            "dashboard_pid": self.dashboard_process.pid if self.dashboard_process else None,
            "insights": insights,
            "features": self.get_dashboard_features()
        }
    
    def _generate_gas_flow_insights(self) -> Dict[str, Any]:
        """
        Generate key insights about gas flow patterns from the data.
        
        Returns:
            Dict containing data-driven insights about gas flow patterns
        """
        try:
            if not self.initialized or self._df is None:
                return {"error": "Data not loaded"}
            
            # Quick analysis of gas flow patterns
            insights = {}
            
            # State-level analysis
            state_stats = (self._df
                          .groupby('state_abb')
                          .agg({
                              'scheduled_quantity': ['sum', 'count'],
                              'rec_del_sign': 'sum'  # Net flow calculation
                          }))
            
            state_stats.columns = ['total_volume', 'transaction_count', 'net_flow']
            
            # Top producing and consuming states
            top_producers = state_stats.filter(state_stats['net_flow'] > 0).sort('net_flow', descending=True).head(3)
            top_consumers = state_stats.filter(state_stats['net_flow'] < 0).sort('net_flow').head(3)
            
            insights['top_producers'] = top_producers.to_dicts() if len(top_producers) > 0 else []
            insights['top_consumers'] = top_consumers.to_dicts() if len(top_consumers) > 0 else []
            
            # Category analysis
            category_stats = (self._df
                            .groupby('category_short')
                            .agg({
                                'rec_del_sign': 'sum',
                                'scheduled_quantity': 'count'
                            }))
            
            category_stats.columns = ['net_flow', 'transaction_count']
            category_summary = category_stats.sort('net_flow', descending=True).head(5)
            
            insights['category_patterns'] = category_summary.to_dicts()
            
            # Overall statistics  
            total_records = len(self._df)
            total_states = self._df['state_abb'].n_unique()
            total_pipelines = self._df['pipeline_name'].n_unique()
            
            insights['overview'] = {
                'total_records': total_records,
                'total_states': total_states, 
                'total_pipelines': total_pipelines,
                'data_timespan': 'Daily pipeline operations data'
            }
            
            return insights
            
        except Exception as e:
            return {"error": f"Failed to generate insights: {str(e)}"}
    
    # ---- Helper Methods ----
    def get_dashboard_features(self) -> Dict[str, Any]:
        """Get dashboard feature descriptions."""
        return {
            "gas_flow_analysis": "Net flow analysis by category showing receipt vs delivery patterns",
            "geographic_visualization": "State flow balance distribution and regional patterns", 
            "interactive_analysis": "Dropdown selection between flow patterns and infrastructure analysis",
            "state_mapping": "Top states by net flow with interactive gas flow map visualization",
            "data_insights": "LLM-generated insights about gas flow patterns and key statistics"
        }
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Enhanced query method that provides contextual responses for gas flow dashboard.
        
        Args:
            question: Natural language question about gas flow analysis
            
        Returns:
            Dict containing response with dashboard-specific context
        """
        # Get base response from parent class
        base_result = super().query(question)
        
        # Enhance response if it's a gas flow dashboard query
        if base_result.get("status") == "success":
            tool_result = base_result.get("tool_result")
            tool_name = base_result.get("evidence", {}).get("tool_used", "unknown")
            
            if tool_name == "launch_gas_flow_dashboard":
                response = f"""🧘‍♀️ **Pipeline Gas Flow Visualization Dashboard**

Dashboard Status: {tool_result['message']}

**Access Information:**
- URL: {tool_result.get('access_url', 'N/A')}
- Visualizations: {tool_result.get('visualizations', 0)} interactive charts
- Process ID: {tool_result.get('dashboard_pid', 'N/A')}

**Key Insights from Gas Flow Data:**"""
                
                insights = tool_result.get('insights', {})
                
                # Add top producers
                if insights.get('top_producers'):
                    response += "\n\n**🏭 Top Gas Producing States:**"
                    for i, producer in enumerate(insights['top_producers'][:3], 1):
                        response += f"\n  {i}. {producer['state_abb']}: Net flow {producer['net_flow']:,.0f} (Export)"
                
                # Add top consumers  
                if insights.get('top_consumers'):
                    response += "\n\n**🏠 Top Gas Consuming States:**"
                    for i, consumer in enumerate(insights['top_consumers'][:3], 1):
                        response += f"\n  {i}. {consumer['state_abb']}: Net flow {consumer['net_flow']:,.0f} (Import)"
                
                # Add category patterns
                if insights.get('category_patterns'):
                    response += "\n\n**📊 Flow Patterns by Category:**"
                    for category in insights['category_patterns'][:3]:
                        flow_type = "Export" if category['net_flow'] > 0 else "Import" if category['net_flow'] < 0 else "Balanced"
                        response += f"\n  • {category['category_short']}: {category['net_flow']:,.0f} ({flow_type})"
                
                # Add overview stats
                if insights.get('overview'):
                    overview = insights['overview']
                    response += f"""

**📈 Dataset Overview:**
- Total Records: {overview['total_records']:,}
- States: {overview['total_states']}
- Pipelines: {overview['total_pipelines']}
"""
                
                response += f"""

**🎯 Dashboard Features:**
- Net Flow by Category Analysis (all categories)
- State Flow Balance Distribution  
- Interactive Pattern Analysis (Flow vs Infrastructure)
- Top States by Net Flow + Interactive Gas Flow Map

Visit the dashboard URL above to explore the interactive visualizations!"""
                
                return {
                    **base_result,
                    "response": response
                }
        
        return base_result


def main():
    """
    Main function for testing the Gas Flow Dashboard Agent.
    
    Tests both stub and LLM functionality with various gas flow queries.
    """
    print("🧪 Testing Gas Flow Dashboard Agent...")
    print("=" * 60)
    
    # Test queries for gas flow dashboard
    test_queries = [
        "show me the gas flow dashboard",
        "launch pipeline gas flow visualization", 
        "gas flow dash app",
        "I want to see pipeline flow patterns",
        "display gas flow analysis dashboard",
        "what are the weather patterns?",  # Non-matching query
    ]
    
    # Test 1: Stub Query Processor (keyword-based)
    print("\n🎯 Testing with Stub Query Processor (Keyword-based):")
    print("-" * 40)
    
    try:
        agent_stub = GasFlowDashboardAgent(use_llm=False)
        if not agent_stub.initialize():
            print("❌ Failed to initialize stub agent")
            return
        
        for query in test_queries:
            print(f"\n📝 Query: '{query}'")
            result = agent_stub.query(query)
            
            print(f"Status: {result['status']}")
            if result['status'] == 'success':
                print(f"Tool Used: {result.get('evidence', {}).get('tool_used', 'N/A')}")
                # Print first few lines of response for brevity
                response_lines = result['response'].split('\n')[:5]
                print(f"Response Preview: {response_lines[0]}...")
            else:
                print(f"Response: {result['response']}")
            
            print("-" * 20)
            
    except Exception as e:
        print(f"❌ Stub agent test failed: {e}")
    
    # Test 2: LLM Query Processor  
    print("\n🤖 Testing with LLM Query Processor (OpenAI-based):")
    print("-" * 40)
    
    try:
        agent_llm = GasFlowDashboardAgent(use_llm=True)
        if not agent_llm.initialize():
            print("❌ Failed to initialize LLM agent")
            return
            
        # Test just one query to avoid API costs
        test_query = "launch the gas flow dashboard"
        print(f"\n📝 Query: '{test_query}'")
        
        result = agent_llm.query(test_query)
        print(f"Status: {result['status']}")
        
        if result['status'] == 'success':
            print(f"Tool Used: {result.get('evidence', {}).get('tool_used', 'N/A')}")
            print(f"Confidence: {result.get('evidence', {}).get('confidence', 'N/A')}")
            # Print first few lines of response for brevity
            response_lines = result['response'].split('\n')[:8]
            for line in response_lines:
                print(f"Response: {line}")
        else:
            print(f"Response: {result['response']}")
            
    except Exception as e:
        print(f"⚠️ LLM agent test failed (this is expected if OpenAI API key not configured): {e}")
    
    print("\n✅ Gas Flow Dashboard Agent testing completed!")


if __name__ == "__main__":
    main()
