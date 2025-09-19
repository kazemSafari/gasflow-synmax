#!/usr/bin/env python3
"""
🧘‍♀️ Synmax Data Analysis Agent Hub
=====================================

Main entry point for interacting with all available data analysis agents.
Choose your agent and start exploring pipeline data with natural language queries.

Usage:
    python main.py                    # Interactive agent selection
    python main.py --agent basic      # Direct to basic exploration agent
    python main.py --agent anomaly    # Direct to anomaly detection agent
    python main.py --list-agents      # Show all available agents
    python main.py --help            # Show this help message
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

# Add src to path for imports
repo_root = Path(__file__).parent
sys.path.insert(0, str(repo_root / "src"))

# Import agents
try:
    from agent.basic_exploration_agent import BasicDataExplorationAgent
    from agent.anomaly_agent import AnomalyAgent
    from agent.trend_agent import TrendAgent
    from agent.news_agent import NewsAgent
    from agent.clustering_agent import ClusteringAgent
    from agent.gas_flow_dashboard_agent import GasFlowDashboardAgent
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Make sure you're running from the project root directory")
    sys.exit(1)


class AgentHub:
    """Central hub for managing and running different data analysis agents."""
    
    def __init__(self):
        """Initialize the agent hub with available agents."""
        self.agents = {
            'basic': {
                'name': 'Basic Data Exploration Agent',
                'description': 'Explore dataset schema, quality, statistics, entities, and basic aggregations',
                'class': BasicDataExplorationAgent,
                'data_source': 'Raw pipeline data (data/pipeline_data.parquet)',
                'example_queries': [
                    'What columns are in the dataset?',
                    'Check data quality',
                    'Show missing data patterns', 
                    'Count unique entities',
                    'Compute basic statistics',
                    'Aggregate data by state'
                ]
            },
            'anomaly': {
                'name': 'Anomaly Detection Agent',
                'description': 'Detect unusual patterns and outliers in pipeline operations',
                'class': AnomalyAgent,
                'data_source': 'Canonical dataset (data_transformed/canonical_dataset.parquet)',
                'example_queries': [
                    'Find anomalies in pipeline data',
                    'Detect unusual spikes or drops',
                    'Show outliers by company',
                    'Analyze yearly anomaly patterns'
                ]
            },
            'trend': {
                'name': 'Trend Analysis Agent',
                'description': 'Analyze temporal trends, seasonality, and pipeline flow patterns',
                'class': TrendAgent,
                'data_source': 'Canonical dataset (data_transformed/canonical_dataset.parquet)',
                'example_queries': [
                    'Show pipeline trends over time',
                    'Analyze seasonal patterns',
                    'Display moving averages',
                    'Launch trend dashboard',
                    'Analyze volatility patterns'
                ]
            },
            'news': {
                'name': 'News Research Agent', 
                'description': 'Search and analyze pipeline-related news and incident reports',
                'class': NewsAgent,
                'data_source': 'News database and incident reports (KEEP/news_search/)',
                'example_queries': [
                    'Search for pipeline incidents',
                    'Find news about specific companies',
                    'Launch news story dashboard',
                    'Show causal news analysis',
                    'Search incident reports'
                ]
            },
            'clustering': {
                'name': 'Behavioral Clustering Agent',
                'description': 'Group pipelines by operational behavior and characteristics',
                'class': ClusteringAgent,
                'data_source': 'Canonical dataset (data_transformed/canonical_dataset.parquet)',
                'example_queries': [
                    'Cluster pipelines by behavior',
                    'Show pipeline groupings',
                    'Launch clustering dashboard',
                    'Analyze pipeline profiles',
                    'Show behavioral patterns'
                ]
            },
            'gasflow': {
                'name': 'Gas Flow Dashboard Agent',
                'description': 'Interactive visualization of gas flow patterns and geographic data',
                'class': GasFlowDashboardAgent,
                'data_source': 'Canonical dataset (data_transformed/canonical_dataset.parquet)',
                'example_queries': [
                    'Launch gas flow dashboard',
                    'Show pipeline flow visualization',
                    'Display interactive gas flow charts',
                    'Visualize gas flow patterns',
                    'Show geographic gas flow data'
                ]
            }
        }
    
    def list_agents(self) -> None:
        """Display all available agents with descriptions."""
        print("🧘‍♀️ AVAILABLE DATA ANALYSIS AGENTS")
        print("=" * 50)
        
        for agent_id, agent_info in self.agents.items():
            print(f"\n🤖 {agent_id.upper()}: {agent_info['name']}")
            print(f"   📄 {agent_info['description']}")
            print(f"   📊 Data: {agent_info['data_source']}")
            print(f"   💡 Example queries:")
            for query in agent_info['example_queries']:
                print(f"      • {query}")
    
    def select_agent_interactive(self) -> Optional[str]:
        """Interactive agent selection."""
        print("🧘‍♀️ SYNMAX DATA ANALYSIS AGENT HUB")
        print("=" * 50)
        print("Choose an agent to start analyzing pipeline data:\n")
        
        # Display ALL agents with full descriptions and examples
        for agent_id, agent_info in self.agents.items():
            print(f"🤖 **{agent_id.upper()}**: {agent_info['name']}")
            print(f"   📄 {agent_info['description']}")
            print(f"   📊 Data Source: {agent_info['data_source']}")
            print(f"   💡 Example: \"{agent_info['example_queries'][0]}\"")
            print()
        
        print("💬 Each agent uses natural language - just ask questions in plain English!")
        print("🔧 All agents support both LLM (AI) and keyword processing modes.")
        print()
        
        while True:
            try:
                choice = input("👉 Enter agent name (basic/anomaly/trend/news/clustering/gasflow) or 'quit': ").strip().lower()
                
                if choice in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    return None
                
                if choice in self.agents:
                    return choice
                
                print(f"❌ Invalid choice. Available options: {', '.join(self.agents.keys())}")
                
            except EOFError:
                print("\n👋 Input ended. Goodbye!")
                return None
    
    def run_agent(self, agent_id: str, single_query: Optional[str] = None) -> None:
        """Run the specified agent in interactive or single-query mode."""
        if agent_id not in self.agents:
            print(f"❌ Unknown agent: {agent_id}")
            self.list_agents()
            return
        
        agent_info = self.agents[agent_id]
        print(f"\n🚀 Starting {agent_info['name']}")
        print("=" * 50)
        
        # Choose processing mode
        if single_query:
            use_llm = True  # Default to LLM for single queries
            print("🤖 Using LLM processing for single query mode")
        else:
            use_llm = input("🤖 Use LLM processing? (Y/n): ").strip().lower()
            use_llm = not use_llm.startswith('n')
        
        # Initialize agent
        print(f"\n📡 Initializing {agent_info['name']} (mode: {'LLM' if use_llm else 'keyword'})...")
        
        try:
            agent = agent_info['class'](use_llm=use_llm)
            success = agent.initialize()
            
            if not success:
                print("❌ Failed to initialize agent")
                return
            
            print(f"✅ Agent ready! Using {agent_info['data_source']}")
            
            if single_query:
                self._run_single_query(agent, single_query, agent_info)
            else:
                self._run_interactive_session(agent, agent_info)
                
        except Exception as e:
            print(f"💥 Error initializing agent: {e}")
            return
    
    def _run_single_query(self, agent: Any, query: str, agent_info: Dict[str, Any]) -> None:
        """Run a single query against the agent."""
        print(f"\n🤔 Query: {query}")
        print("-" * 30)
        
        try:
            result = agent.query(query)
            self._display_result(result)
        except Exception as e:
            print(f"💥 Error processing query: {e}")
    
    def _run_interactive_session(self, agent: Any, agent_info: Dict[str, Any]) -> None:
        """Run an interactive chat session with the agent."""
        print(f"\n💡 Example questions you can ask:")
        for query in agent_info['example_queries'][:3]:  # Show top 3
            print(f"   • {query}")
        
        print(f"\n💬 Type your questions or 'help' for more examples.")
        print("Type 'quit' or 'exit' to end the session.\n")
        
        while True:
            try:
                question = input("🤔 Your question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if question.lower() == 'help':
                    print(f"\n💡 Example questions for {agent_info['name']}:")
                    for query in agent_info['example_queries']:
                        print(f"   • {query}")
                    print()
                    continue
                
                if not question:
                    continue
                
                print()  # Add spacing
                result = agent.query(question)
                self._display_result(result)
                print()  # Add spacing
                
            except EOFError:
                print("\n👋 Input ended. Goodbye!")
                break
            except KeyboardInterrupt:
                print("\n👋 Session interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"💥 Error: {e}")
                # Continue the loop instead of breaking on general errors
    
    def _display_result(self, result: Dict[str, Any]) -> None:
        """Display query result in a user-friendly format."""
        status = result.get('status', 'unknown')
        
        if status == 'success':
            print("✅ SUCCESS")
            
            # Show summary if available
            if 'tool_result' in result and 'summary' in result['tool_result']:
                print(f"📋 {result['tool_result']['summary']}")
            
            # Show response
            if 'response' in result:
                print(f"💬 {result['response']}")
                
        elif status == 'info':
            print("ℹ️ INFO")
            if 'response' in result:
                print(f"💬 {result['response']}")
                
        else:
            print("❌ FAILED")
            if 'response' in result:
                print(f"💬 {result['response']}")


def main():
    """Main entry point for the agent hub."""
    parser = argparse.ArgumentParser(
        description="🧘‍♀️ Synmax Data Analysis Agent Hub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                           # Interactive agent selection
  python main.py --agent basic             # Basic data exploration
  python main.py --agent anomaly           # Anomaly detection 
  python main.py --agent trend             # Trend analysis
  python main.py --agent news              # News research
  python main.py --agent clustering        # Behavioral clustering
  python main.py --agent gasflow           # Gas flow visualization
  python main.py --list-agents             # Show all available agents
  python main.py --agent basic --query "Check data quality"  # Single query mode
        """
    )
    
    parser.add_argument(
        '--agent', '-a',
        choices=['basic', 'anomaly', 'trend', 'news', 'clustering', 'gasflow'],
        help='Agent to launch directly'
    )
    
    parser.add_argument(
        '--query', '-q',
        help='Single query to run (requires --agent)'
    )
    
    parser.add_argument(
        '--list-agents', '-l',
        action='store_true',
        help='List all available agents'
    )
    
    args = parser.parse_args()
    
    # Initialize hub
    hub = AgentHub()
    
    # Handle list agents
    if args.list_agents:
        hub.list_agents()
        return
    
    # Handle single query mode
    if args.query:
        if not args.agent:
            print("❌ --query requires --agent to be specified")
            parser.print_help()
            return
        hub.run_agent(args.agent, args.query)
        return
    
    # Handle direct agent launch
    if args.agent:
        hub.run_agent(args.agent)
        return
    
    # Interactive mode - select agent
    selected_agent = hub.select_agent_interactive()
    if selected_agent:
        hub.run_agent(selected_agent)


if __name__ == "__main__":
    main()
