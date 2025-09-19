#!/usr/bin/env python3
"""
Command-line Interface for Anomaly Detection Agent

Simple CLI runner that demonstrates the agent's capability to process
natural language queries and trigger anomaly detection.
"""

import sys
from pathlib import Path

# Add paths for imports
repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root / "src"))

from .anomaly_agent import AnomalyAgent


def run_interactive_session():
    """Run an interactive chat session with the anomaly agent."""
    print("🚀 Anomaly Detection Agent - Interactive Session")
    print("=" * 50)
    
    # Check for LLM mode
    use_llm = input("🤖 Use LLM processing? (y/N): ").lower().startswith('y')
    
    # Initialize agent
    agent = AnomalyAgent(use_llm=use_llm)
    print(f"\n📡 Initializing agent (mode: {'LLM' if use_llm else 'keyword'})...")
    success = agent.initialize()
    
    if not success:
        print("❌ Failed to initialize agent")
        return
    
    print("\n✅ Agent ready! Ask questions about anomalies in pipeline data.")
    print("Type 'quit' or 'exit' to end the session.\n")
    
    # Interactive loop
    while True:
        try:
            question = input("🤔 Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not question:
                continue
            
            print(f"\n🔄 Processing: {question}")
            result = agent.query(question)
            
            print(f"\n{result['response']}")
            
            if result.get('evidence') and result.get('evidence', {}).get('summary_stats'):
                stats = result['evidence']['summary_stats']
                print(f"\n📈 Quick Stats: {stats.get('total_anomalies', 0)} anomalies found")
            
            print("\n" + "-" * 50 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def run_demo_queries():
    """Run a set of demo queries to showcase agent capabilities."""
    print("🎯 Anomaly Detection Agent - Demo Mode")
    print("=" * 50)
    
    # Test both modes
    for use_llm in [False, True]:
        mode_name = "LLM" if use_llm else "Keyword"
        print(f"\n🔧 Testing {mode_name} Mode:")
        print("-" * 30)
        
        try:
            # Initialize agent
            agent = AnomalyAgent(use_llm=use_llm)
            print(f"\n📡 Initializing agent ({mode_name.lower()} mode)...")
            success = agent.initialize()
            
            if not success:
                print("❌ Failed to initialize agent")
                continue
            
            # Demo queries (shorter list for demo)
            demo_queries = [
                "Find anomalies in the pipeline data",
                "What is the weather today?",  # Non-anomaly query
            ]
            
            print("\n🎬 Running demo queries...")
            for i, question in enumerate(demo_queries, 1):
                print(f"\n📝 Demo Query {i}: '{question}'")
                print("-" * 40)
                
                result = agent.query(question)
                print(result['response'])
                
                if result.get('evidence'):
                    method = result['evidence'].get('method', 'unknown')
                    print(f"\n📊 Method: {method}")
                    if result['evidence'].get('summary_stats'):
                        stats = result['evidence']['summary_stats']
                        print(f"📈 Summary: {stats}")
                
                print("\n" + "-" * 40)
            
            print("\n" + "=" * 60)
            
        except Exception as e:
            print(f"\n❌ Error in {mode_name.lower()} mode: {e}")
            if use_llm:
                print("💡 LLM mode requires valid OpenAI API key in api_keys.env")
                print("💡 Check https://platform.openai.com/account/api-keys")
                print("🔥 NO FALLBACK - LLM mode fails hard as requested")


def main():
    """Main CLI entry point."""
    if len(sys.argv) > 1 and sys.argv[1] == 'demo':
        run_demo_queries()
    else:
        run_interactive_session()


if __name__ == "__main__":
    main()
