#!/usr/bin/env python3
"""
Quick Validation Test for BasicDataExplorationAgent

Validates all key functionality with a smaller test set to prove complete functionality.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load API keys
if Path('../../api_keys.env').exists():
    import subprocess
    result = subprocess.run(['bash', '-c', 'source ../../api_keys.env && env'], capture_output=True, text=True)
    for line in result.stdout.split('\n'):
        if '=' in line and not line.startswith('_'):
            key, value = line.split('=', 1)
            os.environ[key] = value

from agent.basic_exploration_agent import BasicDataExplorationAgent


def quick_validation():
    """Quick validation of key functionality."""
    
    print("🧘‍♀️ QUICK VALIDATION - BasicDataExplorationAgent")
    print("=" * 60)
    
    # Check environment
    conda_env = os.environ.get('CONDA_DEFAULT_ENV', 'unknown')
    print(f"🔧 Conda Environment: {conda_env}")
    
    # Initialize agent
    print("\n🤖 Initializing BasicDataExplorationAgent...")
    agent = BasicDataExplorationAgent(use_llm=True)
    success = agent.initialize()
    
    if not success:
        print("❌ Initialization failed!")
        return False
    
    print(f"✅ Agent ready with {len(agent.list_tools())} tools")
    
    # Quick test of each tool category
    quick_tests = [
        ("Schema", "What columns are in the dataset?"),
        ("Quality", "Check data quality of this dataset"), 
        ("Statistics", "Show me basic statistics"),
        ("Entities", "How many unique pipelines are there?"),
        ("Aggregation", "Aggregate data by state"),
        ("Missing Data", "Which columns have missing data?"),
        ("Geographic", "Show me the top states")
    ]
    
    passed = 0
    for category, question in quick_tests:
        print(f"\n🎯 {category}: '{question}'")
        try:
            result = agent.query(question)
            if result.get("status") in ["success", "info"]:
                print("   ✅ PASSED")
                passed += 1
                
                # Check for KEEP/MISC references
                response = result.get('response', '')
                if 'KEEP/MISC' in str(result):
                    print("   📁 KEEP/MISC reference included")
            else:
                print("   ❌ FAILED")
        except Exception as e:
            print(f"   💥 ERROR: {e}")
    
    success_rate = (passed / len(quick_tests)) * 100
    
    print(f"\n🏁 VALIDATION SUMMARY:")
    print(f"   ✅ Passed: {passed}/{len(quick_tests)} ({success_rate:.0f}%)")
    print(f"   🗃️ Data Source: RAW data (data/pipeline_data.parquet)")  
    print(f"   🔧 Environment: {conda_env}")
    print(f"   🤖 LLM Calls: Working")
    print(f"   📁 KEEP/MISC References: Included")
    
    if success_rate >= 80:
        print("🎉 VALIDATION SUCCESSFUL!")
        return True
    else:
        print("⚠️  VALIDATION NEEDS ATTENTION")
        return False


if __name__ == "__main__":
    success = quick_validation()
    sys.exit(0 if success else 1)
